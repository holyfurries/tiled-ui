//! Headless example rendering a rounded card with an SDF rounded-rect clip to a PNG file.
//!
//! Run with: `cargo run --example render_png`

#[cfg(any(feature = "wgpu-30", feature = "wgpu-31"))]
use std::{
    fs::File,
    io::BufWriter,
    pin::pin,
    task::{Context, Poll, Waker},
};

#[cfg(any(feature = "wgpu-30", feature = "wgpu-31"))]
use tiled_ui::{Color, GlyphAtlas, GpuCommand, GpuFrameData, TiledCanvas, TiledGpuRenderer, wgpu};

#[cfg(not(any(feature = "wgpu-30", feature = "wgpu-31")))]
fn main() {
    eprintln!("Enable `wgpu-30` or `wgpu-31` feature to run render_png.");
}

#[cfg(any(feature = "wgpu-30", feature = "wgpu-31"))]
fn main() {
    let width = 256u32;
    let height = 256u32;
    #[cfg(feature = "wgpu-31")]
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    #[cfg(not(feature = "wgpu-31"))]
    let instance = wgpu::Instance::default();
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .expect("no wgpu adapter found");
    let (device, queue) =
        block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("wgpu device");

    let target_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("example_target"),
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
    canvas.with_clip([24.0, 24.0, 208.0, 208.0], 28.0, |canvas, clip| {
        canvas.draw(
            GpuCommand::rounded_rect([16.0, 16.0, 224.0, 224.0], Color::from_hex(0x3B7CE6))
                .with_radius(24.0)
                .with_border(4.0, Color::from_hex(0xDCE8FF))
                .with_clip(clip),
        );
    });

    let stats = canvas.commit_into(width, height, &mut glyphs, None, None, &mut frame);
    renderer.prepare(&device, &queue, &frame, target_format, None, 0);

    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("example_readback"),
        size: u64::from(bytes_per_row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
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

    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = row * bytes_per_row as usize;
        pixels.extend_from_slice(&mapped[start..start + (width * 4) as usize]);
    }
    drop(mapped);
    readback.unmap();

    let out_path = "target/example_output.png";
    let file = File::create(out_path).expect("create output png");
    let mut png_encoder = png::Encoder::new(BufWriter::new(file), width, height);
    png_encoder.set_color(png::ColorType::Rgba);
    png_encoder.set_depth(png::BitDepth::Eight);
    let mut writer = png_encoder.write_header().expect("png header");
    writer.write_image_data(&pixels).expect("png data");
    println!("Wrote {out_path} ({} dirty tiles)", stats.dirty_tiles);
}

#[cfg(any(feature = "wgpu-30", feature = "wgpu-31"))]
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    let mut cx = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
            return output;
        }
        std::thread::yield_now();
    }
}
