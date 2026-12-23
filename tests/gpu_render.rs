#![cfg(any(feature = "wgpu-30", feature = "wgpu-31"))]

use tiled_ui::{Color, GlyphAtlas, GpuCommand, GpuFrameData, TiledCanvas, TiledGpuRenderer, wgpu};

/// Headless GPU integration test verifying `TiledGpuRenderer::prepare` and
/// `TiledGpuRenderer::encode_with_timestamps` execute end-to-end without wgpu validation errors.
///
/// Gracefully skips when no GPU or software adapter is available in the test environment.
#[test]
fn headless_wgpu_render_rounded_rect_with_sdf_clip() {
    #[cfg(feature = "wgpu-31")]
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    #[cfg(not(feature = "wgpu-31"))]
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
        #[cfg(feature = "wgpu-31")]
        texture_binding_view_dimension: None,
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut renderer = TiledGpuRenderer::new(&device);
    let mut canvas = TiledCanvas::default();
    let mut glyphs = GlyphAtlas::new();
    let mut frame = GpuFrameData::default();

    canvas.begin_frame();
    canvas.with_xform([32.0, 32.0], 0.25, |canvas, xform_idx| {
        canvas.with_clip([8.0, 8.0, 48.0, 48.0], 10.0, |canvas, clip_idx| {
            canvas.draw(
                GpuCommand::rounded_rect([4.0, 4.0, 56.0, 56.0], Color::from_hex(0x3B9AE6))
                    .with_radius(6.0)
                    .with_border(2.0, Color::TRANSPARENT)
                    .with_clip(clip_idx)
                    .with_xform(xform_idx),
            );
        });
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

/// Verifies perceptual scrim darkening over a white scene target and that the `>= 0.996` opaque
/// threshold snaps to full opacity (`255/255`) with zero background bleed on composite.
#[test]
fn headless_wgpu_perceptual_scrim_and_opaque_occlusion() {
    #[cfg(feature = "wgpu-31")]
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    #[cfg(not(feature = "wgpu-31"))]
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
    let height = 32u32;
    let target_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tiled_ui_scrim_target"),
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
        #[cfg(feature = "wgpu-31")]
        texture_binding_view_dimension: None,
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut renderer = TiledGpuRenderer::new(&device);
    let mut canvas = TiledCanvas::default();
    let mut glyphs = GlyphAtlas::new();
    let mut frame = GpuFrameData::default();

    canvas.begin_frame();
    // Left half: 75% perceptual opacity black scrim over white -> ~25% sRGB (~64/255).
    canvas.draw_rect(
        [0.0, 0.0, 32.0, 32.0],
        Color::BLACK.with_perceptual_alpha(0.75),
    );
    // Right half: 0.996 alpha black panel over white -> snapped to 1.0, 0 bleed.
    canvas.draw_rect([32.0, 0.0, 32.0, 32.0], Color::BLACK.with_alpha(0.996));

    let stats = canvas.commit_into(width, height, &mut glyphs, None, None, &mut frame);
    renderer.prepare(&device, &queue, &frame, target_format, None, 0);

    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tiled_ui_scrim_readback"),
        size: u64::from(bytes_per_row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tiled_ui_scrim_encoder"),
    });
    renderer.encode(
        &mut encoder,
        wgpu::RenderPassColorAttachment {
            view: &target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                store: wgpu::StoreOp::Store,
            },
        },
        stats.dirty_tiles,
        frame.visible,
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
    let scrim = pixel(16, 16);
    assert!(
        scrim[0].abs_diff(64) <= 3,
        "75% perceptual black scrim over white should leave ~64/255 sRGB, got {scrim:?}"
    );
    let opaque = pixel(48, 16);
    assert_eq!(
        opaque[0..3],
        [0, 0, 0],
        "0.996 opaque threshold should fully occlude white background, got {opaque:?}"
    );
    drop(mapped);
    readback.unmap();
}

/// Verifies `KIND_VIGNETTE` leaves the center untouched and smoothly tints corners.
#[test]
fn headless_wgpu_radial_vignette_keeps_center_clear_and_tints_corners() {
    #[cfg(feature = "wgpu-31")]
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    #[cfg(not(feature = "wgpu-31"))]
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
        label: Some("tiled_ui_vignette_target"),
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
        #[cfg(feature = "wgpu-31")]
        texture_binding_view_dimension: None,
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut renderer = TiledGpuRenderer::new(&device);
    let mut canvas = TiledCanvas::default();
    let mut glyphs = GlyphAtlas::new();
    let mut frame = GpuFrameData::default();

    canvas.begin_frame();
    canvas.draw_vignette(
        [0.0, 0.0, width as f32, height as f32],
        Color::from_srgb(1.0, 0.0, 0.0, 0.8),
        0.4,
        0.95,
    );

    let stats = canvas.commit_into(width, height, &mut glyphs, None, None, &mut frame);
    renderer.prepare(&device, &queue, &frame, target_format, None, 0);

    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tiled_ui_vignette_readback"),
        size: u64::from(bytes_per_row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tiled_ui_vignette_encoder"),
    });
    renderer.encode(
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
    assert_eq!(pixel(32, 32)[0..3], [0, 0, 0], "center must stay clear");
    let corner = pixel(1, 1);
    let edge = pixel(1, 32);
    assert!(
        corner[0] > 180 && corner[1] == 0,
        "corner should be bright red: {corner:?}"
    );
    assert!(
        edge[0] > 20 && edge[0] < corner[0],
        "mid-edge should be between clear center and full corner: edge={edge:?}, corner={corner:?}"
    );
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
