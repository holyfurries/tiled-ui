use tiled_ui::{
    GlyphAtlas, GpuCommand, GpuFrameData, KIND_ROUNDED_RECT, TiledCanvas, TiledGpuRenderer,
    pack_cmd_flags,
};

/// Headless GPU integration test verifying `TiledGpuRenderer::prepare` and
/// `TiledGpuRenderer::encode_with_timestamps` execute end-to-end without wgpu validation errors.
///
/// Gracefully skips when no GPU or software adapter is available in the test environment.
#[test]
fn headless_wgpu_render_rounded_rect_with_sdf_clip() {
    let instance = wgpu::Instance::default();
    let adapter = pollster_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }));
    let Ok(adapter) = adapter else {
        return;
    };
    let Ok((device, queue)) =
        pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
    else {
        return;
    };

    let width = 64u32;
    let height = 64u32;
    let target_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tiled_ui_test_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut renderer = TiledGpuRenderer::new(&device);
    let mut canvas = TiledCanvas::default();
    let mut glyphs = GlyphAtlas::new();
    let mut frame = GpuFrameData::default();

    canvas.begin_frame();
    let clip_idx = canvas.push_clip([8.0, 8.0, 48.0, 48.0], 10.0);
    let xform_idx = canvas.push_xform([32.0, 32.0], 0.25);
    canvas.commands.push(GpuCommand {
        rect: [4.0, 4.0, 56.0, 56.0],
        fill: [0.2, 0.6, 0.9, 1.0],
        extra: [0.0; 4],
        p0: 6.0,
        p1: 2.0,
        flags: pack_cmd_flags(KIND_ROUNDED_RECT, clip_idx, xform_idx, 0),
        aux_rgba: 0,
    });

    let stats = canvas.commit_into(width, height, &mut glyphs, None, None, &mut frame);
    assert!(stats.dirty_tiles > 0);

    renderer.prepare(&device, &queue, &frame, target_format, None, 0);

    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tiled_ui_test_readback"),
        size: u64::from(bytes_per_row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tiled_ui_test_encoder"),
    });
    renderer.encode_with_timestamps(
        &mut encoder,
        wgpu::RenderPassColorAttachment {
            view: &target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        },
        stats.dirty_tiles,
        frame.visible,
        None,
        None,
    );
    encoder.copy_texture_to_buffer(
        target_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let mapped = slice.get_mapped_range().expect("mapped readback buffer");
    let pixel = |x: u32, y: u32| -> [u8; 4] {
        let off = (y * bytes_per_row + x * 4) as usize;
        [
            mapped[off],
            mapped[off + 1],
            mapped[off + 2],
            mapped[off + 3],
        ]
    };
    // Center pixel must be filled (blue-ish).
    let center = pixel(32, 32);
    assert!(center[2] > 100, "center pixel should be filled: {center:?}");
    // Outside clip AABB must stay black.
    assert_eq!(pixel(2, 2)[0..3], [0, 0, 0]);
    // Inside clip AABB [8..56, 8..56] but outside r=10 rounded corner must stay black.
    assert_eq!(pixel(9, 9)[0..3], [0, 0, 0]);
    drop(mapped);
    readback.unmap();
}

fn pollster_block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    let mut cx = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
            return output;
        }
        std::thread::yield_now();
    }
}
