use crate::atlas::{AtlasLayerUpload, AtlasUpload, GpuGlyphCurve};
use crate::tiler::{GpuCommand, GpuTile};

pub const TILE_PAINT_WGSL: &str = include_str!("shaders/tile_paint.wgsl");
pub const COMPOSITE_WGSL: &str = include_str!("shaders/composite.wgsl");

/// Snapshot of a tiled UI draw pass ready for GPU upload and compositing.
#[derive(Clone, Default)]
pub struct GpuFrameData {
    pub width_px: u32,
    pub height_px: u32,
    pub visible: bool,
    pub commands: Vec<GpuCommand>,
    pub clip_rects: Vec<[f32; 4]>,
    pub clip_radii: Vec<f32>,
    pub xforms: Vec<[f32; 4]>,
    pub dirty_tiles: Vec<GpuTile>,
    pub tile_cmd_indices: Vec<u32>,
    pub glyph_curves_version: u64,
    pub glyph_curves: Option<Vec<GpuGlyphCurve>>,
    pub icon_atlas: Option<AtlasUpload>,
    pub image_atlas: Option<AtlasUpload>,
    pub image_atlas_layers: Vec<AtlasLayerUpload>,
}

#[cfg(any(feature = "wgpu-30", feature = "wgpu-31"))]
mod backend {
    use bytemuck::{Pod, Zeroable};

    use super::{COMPOSITE_WGSL, GpuFrameData, TILE_PAINT_WGSL};
    use crate::atlas::{AtlasUpload, GpuGlyphCurve};
    use crate::tiler::{GpuCommand, GpuTile};
    use crate::wgpu;

    const CACHE_BUCKET_PX: u32 = 512;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct ScreenParams {
        width: u32,
        height: u32,
        icon_atlas_w: u32,
        icon_atlas_h: u32,
        debug_flags: u32,
        clip_count: u32,
        xform_count: u32,
        _pad: u32,
    }

    const _: () = assert!(std::mem::size_of::<ScreenParams>() == 32);

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GpuClipRect {
        rect: [f32; 4],
        radius_pad: [f32; 4],
    }

    const _: () = assert!(std::mem::size_of::<GpuClipRect>() == 32);

    /// Options for [`TiledGpuRenderer::encode_with_options`], supporting damage-scissored
    /// compositing and optional GPU timestamp queries.
    pub struct EncodeOptions<'a> {
        pub dirty_tile_count: u32,
        pub visible: bool,
        pub damage_rect_px: Option<[u32; 4]>,
        pub compute_timestamps: Option<wgpu::ComputePassTimestampWrites<'a>>,
        pub composite_timestamps: Option<wgpu::RenderPassTimestampWrites<'a>>,
    }

    /// Self-contained `wgpu` compute-tiled SDF + GPU Bezier UI renderer.
    pub struct TiledGpuRenderer {
        compute_pipeline: wgpu::ComputePipeline,
        compute_bgl: wgpu::BindGroupLayout,
        composite_bgl: wgpu::BindGroupLayout,
        composite_shader: wgpu::ShaderModule,
        composite_pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,

        screen_buf: wgpu::Buffer,
        cmd_buf: wgpu::Buffer,
        cmd_cap: usize,
        tile_buf: wgpu::Buffer,
        tile_cap: usize,
        index_buf: wgpu::Buffer,
        index_cap: usize,
        clip_buf: wgpu::Buffer,
        clip_cap: usize,
        clip_scratch: Vec<GpuClipRect>,
        xform_buf: wgpu::Buffer,
        xform_cap: usize,

        glyph_curve_buf: wgpu::Buffer,
        glyph_curve_cap: usize,
        uploaded_glyph_version: u64,

        _fallback_icon_tex: wgpu::Texture,
        fallback_icon_view: wgpu::TextureView,
        icon_tex: Option<wgpu::Texture>,
        icon_view: Option<wgpu::TextureView>,
        icon_dims: (u32, u32),

        _fallback_image_tex: wgpu::Texture,
        fallback_image_view: wgpu::TextureView,
        image_tex: Option<wgpu::Texture>,
        image_view: Option<wgpu::TextureView>,
        image_dims: (u32, u32),
        image_layers: u32,
        image_sampler: wgpu::Sampler,
        bound_image_atlas_key: Option<u64>,

        /// High-water-mark bucketed backing capacity for `cache_tex` (avoids resize reallocations).
        cache_cap_w: u32,
        cache_cap_h: u32,
        cache_tex: wgpu::Texture,
        cache_view: wgpu::TextureView,
        cache_srgb_view: wgpu::TextureView,

        compute_bg: wgpu::BindGroup,
        composite_bg: wgpu::BindGroup,
    }

    impl TiledGpuRenderer {
        pub fn new(device: &wgpu::Device) -> Self {
            let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tiled_ui_tile_paint"),
                source: wgpu::ShaderSource::Wgsl(TILE_PAINT_WGSL.into()),
            });
            let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tiled_ui_composite"),
                source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
            });

            let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tiled_ui_compute_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage_read_entry(1),
                    storage_read_entry(2),
                    storage_read_entry(3),
                    storage_read_entry(4),
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    storage_read_entry(9),
                    storage_read_entry(10),
                ],
            });

            let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tiled_ui_compute_layout"),
                bind_group_layouts: &[Some(&compute_bgl)],
                immediate_size: 0,
            });
            let compute_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("tiled_ui_compute_pipeline"),
                    layout: Some(&compute_layout),
                    module: &compute_shader,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });

            let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tiled_ui_composite_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });

            let screen_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tiled_ui_screen_params"),
                size: std::mem::size_of::<ScreenParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let cmd_cap = 1024;
            let tile_cap = 4096;
            let index_cap = 16384;
            let clip_cap = 32;
            let xform_cap = 32;
            let glyph_curve_cap = 8192;
            let cmd_buf = create_storage_buf(
                device,
                "tiled_ui_cmds",
                cmd_cap * std::mem::size_of::<GpuCommand>(),
            );
            let tile_buf = create_storage_buf(
                device,
                "tiled_ui_tiles",
                tile_cap * std::mem::size_of::<GpuTile>(),
            );
            let index_buf = create_storage_buf(
                device,
                "tiled_ui_indices",
                index_cap * std::mem::size_of::<u32>(),
            );
            let clip_buf = create_storage_buf(
                device,
                "tiled_ui_clips",
                clip_cap * std::mem::size_of::<GpuClipRect>(),
            );
            let xform_buf = create_storage_buf(
                device,
                "tiled_ui_xforms",
                xform_cap * std::mem::size_of::<[f32; 4]>(),
            );
            let glyph_curve_buf = create_storage_buf(
                device,
                "tiled_ui_glyph_curves",
                glyph_curve_cap * std::mem::size_of::<GpuGlyphCurve>(),
            );

            let (fallback_icon_tex, fallback_icon_view) =
                create_srgb_atlas_texture(device, "tiled_ui_fallback_icon_atlas", 1, 1);
            let (fallback_image_tex, fallback_image_view) =
                create_srgb_atlas_array_texture(device, "tiled_ui_fallback_image_atlas", 1, 1, 1);

            let image_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("tiled_ui_image_sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            });

            let (cache_tex, cache_view, cache_srgb_view) = create_cache_texture(device, 16, 16);
            let compute_bg = create_compute_bg(
                device,
                &compute_bgl,
                ComputeBindings {
                    screen_buf: &screen_buf,
                    cmd_buf: &cmd_buf,
                    tile_buf: &tile_buf,
                    index_buf: &index_buf,
                    glyph_curve_buf: &glyph_curve_buf,
                    icon_view: &fallback_icon_view,
                    cache_view: &cache_view,
                    image_view: &fallback_image_view,
                    image_sampler: &image_sampler,
                    clip_buf: &clip_buf,
                    xform_buf: &xform_buf,
                },
            );
            let composite_bg = create_composite_bg(device, &composite_bgl, &cache_srgb_view);

            Self {
                compute_pipeline,
                compute_bgl,
                composite_bgl,
                composite_shader,
                composite_pipeline: None,
                screen_buf,
                cmd_buf,
                cmd_cap,
                tile_buf,
                tile_cap,
                index_buf,
                index_cap,
                clip_buf,
                clip_cap,
                clip_scratch: Vec::with_capacity(clip_cap),
                xform_buf,
                xform_cap,
                glyph_curve_buf,
                glyph_curve_cap,
                uploaded_glyph_version: 0,
                _fallback_icon_tex: fallback_icon_tex,
                fallback_icon_view,
                icon_tex: None,
                icon_view: None,
                icon_dims: (1, 1),
                _fallback_image_tex: fallback_image_tex,
                fallback_image_view,
                image_tex: None,
                image_view: None,
                image_dims: (1, 1),
                image_layers: 1,
                image_sampler,
                bound_image_atlas_key: None,
                cache_cap_w: 16,
                cache_cap_h: 16,
                cache_tex,
                cache_view,
                cache_srgb_view,
                compute_bg,
                composite_bg,
            }
        }

        pub fn cache_capacity(&self) -> (u32, u32) {
            (self.cache_cap_w, self.cache_cap_h)
        }

        pub fn prepare(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            frame: &GpuFrameData,
            target_format: wgpu::TextureFormat,
            aux_tex: Option<(u64, &wgpu::TextureView)>,
            debug_flags: u32,
        ) {
            self.ensure_composite_pipeline(device, target_format);
            if !frame.visible || frame.width_px == 0 || frame.height_px == 0 {
                return;
            }

            let mut rebuild_bg = self.upload_shared_atlases(device, queue, frame);
            let image_key = match aux_tex {
                Some((k, _)) => Some(k),
                None => self.image_view.as_ref().map(|_| u64::MAX),
            };
            if image_key != self.bound_image_atlas_key {
                self.bound_image_atlas_key = image_key;
                rebuild_bg = true;
            }

            // Grow-only 512px-bucketed cache texture: zero reallocations or bind-group churn while
            // dragging the window edge inside the current high-water capacity.
            let max_dim = device.limits().max_texture_dimension_2d;
            let req_w = bucket_dim(frame.width_px, max_dim);
            let req_h = bucket_dim(frame.height_px, max_dim);
            if req_w > self.cache_cap_w || req_h > self.cache_cap_h {
                self.cache_cap_w = self.cache_cap_w.max(req_w);
                self.cache_cap_h = self.cache_cap_h.max(req_h);
                let (tex, view, srgb_view) =
                    create_cache_texture(device, self.cache_cap_w, self.cache_cap_h);
                self.cache_tex = tex;
                self.cache_view = view;
                self.cache_srgb_view = srgb_view;
                self.composite_bg =
                    create_composite_bg(device, &self.composite_bgl, &self.cache_srgb_view);
                rebuild_bg = true;
            }

            let aux_view = aux_tex.map(|(_, v)| v);

            if frame.dirty_tiles.is_empty() {
                if rebuild_bg {
                    self.rebuild_compute_bg(device, aux_view);
                }
                return;
            }

            if frame.commands.len() > self.cmd_cap {
                self.cmd_cap = frame.commands.len().next_power_of_two();
                self.cmd_buf = create_storage_buf(
                    device,
                    "tiled_ui_cmds",
                    self.cmd_cap * std::mem::size_of::<GpuCommand>(),
                );
                rebuild_bg = true;
            }
            if frame.dirty_tiles.len() > self.tile_cap {
                self.tile_cap = frame.dirty_tiles.len().next_power_of_two();
                self.tile_buf = create_storage_buf(
                    device,
                    "tiled_ui_tiles",
                    self.tile_cap * std::mem::size_of::<GpuTile>(),
                );
                rebuild_bg = true;
            }
            if frame.tile_cmd_indices.len() > self.index_cap {
                self.index_cap = frame.tile_cmd_indices.len().next_power_of_two();
                self.index_buf = create_storage_buf(
                    device,
                    "tiled_ui_indices",
                    self.index_cap * std::mem::size_of::<u32>(),
                );
                rebuild_bg = true;
            }
            if frame.clip_rects.len() > self.clip_cap {
                self.clip_cap = frame.clip_rects.len().next_power_of_two();
                self.clip_buf = create_storage_buf(
                    device,
                    "tiled_ui_clips",
                    self.clip_cap * std::mem::size_of::<GpuClipRect>(),
                );
                rebuild_bg = true;
            }
            if frame.xforms.len() > self.xform_cap {
                self.xform_cap = frame.xforms.len().next_power_of_two();
                self.xform_buf = create_storage_buf(
                    device,
                    "tiled_ui_xforms",
                    self.xform_cap * std::mem::size_of::<[f32; 4]>(),
                );
                rebuild_bg = true;
            }
            if rebuild_bg {
                self.rebuild_compute_bg(device, aux_view);
            }

            let params = ScreenParams {
                width: frame.width_px,
                height: frame.height_px,
                icon_atlas_w: self.icon_dims.0,
                icon_atlas_h: self.icon_dims.1,
                debug_flags,
                clip_count: frame.clip_rects.len() as u32,
                xform_count: frame.xforms.len() as u32,
                _pad: 0,
            };
            queue.write_buffer(&self.screen_buf, 0, bytemuck::bytes_of(&params));
            if !frame.commands.is_empty() {
                queue.write_buffer(&self.cmd_buf, 0, bytemuck::cast_slice(&frame.commands));
            }
            queue.write_buffer(&self.tile_buf, 0, bytemuck::cast_slice(&frame.dirty_tiles));
            if !frame.tile_cmd_indices.is_empty() {
                queue.write_buffer(
                    &self.index_buf,
                    0,
                    bytemuck::cast_slice(&frame.tile_cmd_indices),
                );
            }
            if !frame.clip_rects.is_empty() {
                self.clip_scratch.clear();
                for (index, &rect) in frame.clip_rects.iter().enumerate() {
                    let radius = frame.clip_radii.get(index).copied().unwrap_or(0.0);
                    self.clip_scratch.push(GpuClipRect {
                        rect,
                        radius_pad: [radius, 0.0, 0.0, 0.0],
                    });
                }
                queue.write_buffer(&self.clip_buf, 0, bytemuck::cast_slice(&self.clip_scratch));
            }
            if !frame.xforms.is_empty() {
                queue.write_buffer(&self.xform_buf, 0, bytemuck::cast_slice(&frame.xforms));
            }
        }

        fn upload_shared_atlases(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            frame: &GpuFrameData,
        ) -> bool {
            let mut grew = false;
            if let Some(ref curves) = frame.glyph_curves
                && frame.glyph_curves_version != self.uploaded_glyph_version
                && !curves.is_empty()
            {
                if curves.len() > self.glyph_curve_cap {
                    self.glyph_curve_cap = curves.len().next_power_of_two();
                    self.glyph_curve_buf = create_storage_buf(
                        device,
                        "tiled_ui_glyph_curves",
                        self.glyph_curve_cap * std::mem::size_of::<GpuGlyphCurve>(),
                    );
                    grew = true;
                }
                queue.write_buffer(&self.glyph_curve_buf, 0, bytemuck::cast_slice(curves));
                self.uploaded_glyph_version = frame.glyph_curves_version;
            }
            if let Some(ref upload) = frame.icon_atlas
                && upload.width > 0
                && upload.height > 0
            {
                if self.icon_view.is_none() || self.icon_dims != (upload.width, upload.height) {
                    let (tex, view) = create_srgb_atlas_texture(
                        device,
                        "tiled_ui_icon_atlas",
                        upload.width,
                        upload.height,
                    );
                    self.icon_dims = (upload.width, upload.height);
                    self.icon_tex = Some(tex);
                    self.icon_view = Some(view);
                    grew = true;
                }
                if let Some(ref tex) = self.icon_tex {
                    upload_rgba_texture(queue, tex, upload);
                }
            }
            if let Some(ref upload) = frame.image_atlas
                && upload.width > 0
                && upload.height > 0
            {
                if self.image_view.is_none() || self.image_dims != (upload.width, upload.height) {
                    let (tex, view) = create_srgb_atlas_array_texture(
                        device,
                        "tiled_ui_image_atlas",
                        upload.width,
                        upload.height,
                        1,
                    );
                    self.image_dims = (upload.width, upload.height);
                    self.image_layers = 1;
                    self.image_tex = Some(tex);
                    self.image_view = Some(view);
                    grew = true;
                }
                if let Some(ref tex) = self.image_tex {
                    upload_rgba_texture_layer(
                        queue,
                        tex,
                        0,
                        upload.width,
                        upload.height,
                        &upload.pixels,
                    );
                }
            }
            for upload in &frame.image_atlas_layers {
                if upload.width == 0 || upload.height == 0 {
                    continue;
                }
                let req_layers = upload.total_layers.max(upload.layer + 1).max(1);
                if self.image_view.is_none()
                    || self.image_dims != (upload.width, upload.height)
                    || req_layers > self.image_layers
                {
                    let new_layers = self.image_layers.max(req_layers);
                    let (tex, view) = create_srgb_atlas_array_texture(
                        device,
                        "tiled_ui_image_atlas",
                        upload.width,
                        upload.height,
                        new_layers,
                    );
                    self.image_dims = (upload.width, upload.height);
                    self.image_layers = new_layers;
                    self.image_tex = Some(tex);
                    self.image_view = Some(view);
                    grew = true;
                }
                if let Some(ref tex) = self.image_tex {
                    upload_rgba_texture_layer(
                        queue,
                        tex,
                        upload.layer,
                        upload.width,
                        upload.height,
                        &upload.pixels,
                    );
                }
            }
            grew
        }

        fn rebuild_compute_bg(
            &mut self,
            device: &wgpu::Device,
            aux_view: Option<&wgpu::TextureView>,
        ) {
            let icon_view = self.icon_view.as_ref().unwrap_or(&self.fallback_icon_view);
            let image_view = aux_view
                .or(self.image_view.as_ref())
                .unwrap_or(&self.fallback_image_view);
            self.compute_bg = create_compute_bg(
                device,
                &self.compute_bgl,
                ComputeBindings {
                    screen_buf: &self.screen_buf,
                    cmd_buf: &self.cmd_buf,
                    tile_buf: &self.tile_buf,
                    index_buf: &self.index_buf,
                    glyph_curve_buf: &self.glyph_curve_buf,
                    icon_view,
                    cache_view: &self.cache_view,
                    image_view,
                    image_sampler: &self.image_sampler,
                    clip_buf: &self.clip_buf,
                    xform_buf: &self.xform_buf,
                },
            );
        }

        pub fn encode<'a>(
            &'a self,
            encoder: &mut wgpu::CommandEncoder,
            color_attachment: wgpu::RenderPassColorAttachment<'a>,
            dirty_tile_count: u32,
            visible: bool,
        ) {
            self.encode_with_timestamps(
                encoder,
                color_attachment,
                dirty_tile_count,
                visible,
                None,
                None,
            );
        }

        pub fn encode_with_timestamps<'a>(
            &'a self,
            encoder: &mut wgpu::CommandEncoder,
            color_attachment: wgpu::RenderPassColorAttachment<'a>,
            dirty_tile_count: u32,
            visible: bool,
            compute_timestamps: Option<wgpu::ComputePassTimestampWrites<'a>>,
            composite_timestamps: Option<wgpu::RenderPassTimestampWrites<'a>>,
        ) {
            self.encode_with_options(
                encoder,
                color_attachment,
                EncodeOptions {
                    dirty_tile_count,
                    visible,
                    damage_rect_px: None,
                    compute_timestamps,
                    composite_timestamps,
                },
            );
        }

        /// Encodes the compute tile-paint pass and a damage-scissored composite pass.
        ///
        /// When `damage_rect_px` is `Some([x, y, width, height])` with non-zero area, the composite
        /// render pass sets a hardware scissor rect so only the damaged region is shaded.
        pub fn encode_damaged<'a>(
            &'a self,
            encoder: &mut wgpu::CommandEncoder,
            color_attachment: wgpu::RenderPassColorAttachment<'a>,
            dirty_tile_count: u32,
            visible: bool,
            damage_rect_px: Option<[u32; 4]>,
        ) {
            self.encode_with_options(
                encoder,
                color_attachment,
                EncodeOptions {
                    dirty_tile_count,
                    visible,
                    damage_rect_px,
                    compute_timestamps: None,
                    composite_timestamps: None,
                },
            );
        }

        pub fn encode_with_options<'a>(
            &'a self,
            encoder: &mut wgpu::CommandEncoder,
            color_attachment: wgpu::RenderPassColorAttachment<'a>,
            options: EncodeOptions<'a>,
        ) {
            if options.dirty_tile_count > 0 {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tiled_ui_tile_paint"),
                    timestamp_writes: options.compute_timestamps,
                });
                cpass.set_pipeline(&self.compute_pipeline);
                cpass.set_bind_group(0, &self.compute_bg, &[]);
                cpass.dispatch_workgroups(options.dirty_tile_count, 1, 1);
            }

            if options.visible
                && let Some((_, ref pipeline)) = self.composite_pipeline
            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("tiled_ui_composite"),
                    color_attachments: &[Some(color_attachment)],
                    depth_stencil_attachment: None,
                    timestamp_writes: options.composite_timestamps,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(pipeline);
                rpass.set_bind_group(0, &self.composite_bg, &[]);
                if let Some([x, y, w, h]) = options.damage_rect_px
                    && w > 0
                    && h > 0
                {
                    rpass.set_scissor_rect(x, y, w, h);
                }
                rpass.draw(0..3, 0..1);
            }
        }

        fn ensure_composite_pipeline(
            &mut self,
            device: &wgpu::Device,
            target_format: wgpu::TextureFormat,
        ) {
            if let Some((fmt, _)) = self.composite_pipeline
                && fmt == target_format
            {
                return;
            }
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tiled_ui_composite_layout"),
                bind_group_layouts: &[Some(&self.composite_bgl)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("tiled_ui_composite_pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.composite_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.composite_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
            self.composite_pipeline = Some((target_format, pipeline));
        }
    }

    fn bucket_dim(px: u32, max_dim: u32) -> u32 {
        let rounded = px.max(1).div_ceil(CACHE_BUCKET_PX) * CACHE_BUCKET_PX;
        rounded.min(max_dim)
    }

    fn storage_read_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn create_storage_buf(device: &wgpu::Device, label: &str, bytes: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_srgb_atlas_texture(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            #[cfg(feature = "wgpu-31")]
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn create_srgb_atlas_array_texture(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        layers: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: layers.max(1),
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            #[cfg(feature = "wgpu-31")]
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        (tex, view)
    }

    fn upload_rgba_texture(queue: &wgpu::Queue, tex: &wgpu::Texture, upload: &AtlasUpload) {
        upload_rgba_texture_layer(queue, tex, 0, upload.width, upload.height, &upload.pixels);
    }

    fn upload_rgba_texture_layer(
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        layer: u32,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    fn create_cache_texture(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tiled_ui_cache"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
            #[cfg(feature = "wgpu-31")]
            texture_binding_view_dimension: None,
        });
        let storage_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let srgb_view = tex.create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        });
        (tex, storage_view, srgb_view)
    }

    struct ComputeBindings<'a> {
        screen_buf: &'a wgpu::Buffer,
        cmd_buf: &'a wgpu::Buffer,
        tile_buf: &'a wgpu::Buffer,
        index_buf: &'a wgpu::Buffer,
        glyph_curve_buf: &'a wgpu::Buffer,
        icon_view: &'a wgpu::TextureView,
        cache_view: &'a wgpu::TextureView,
        image_view: &'a wgpu::TextureView,
        image_sampler: &'a wgpu::Sampler,
        clip_buf: &'a wgpu::Buffer,
        xform_buf: &'a wgpu::Buffer,
    }

    fn create_compute_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        b: ComputeBindings<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tiled_ui_compute_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: b.screen_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b.cmd_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b.tile_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b.index_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b.glyph_curve_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(b.icon_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(b.cache_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(b.image_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(b.image_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: b.clip_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: b.xform_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn create_composite_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        cache_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tiled_ui_composite_bg"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(cache_view),
            }],
        })
    }
}

#[cfg(any(feature = "wgpu-30", feature = "wgpu-31"))]
pub use backend::{EncodeOptions, TiledGpuRenderer};
