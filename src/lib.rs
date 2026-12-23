//! Engine-independent 16×16 compute-tiled SDF, Slug-banded GPU Bezier text, and immediate-mode
//! Taffy UI renderer over `wgpu`.
//!
//! # Core Pipeline
//! 1. Build UI layout and emit [`GpuCommand`]s into a [`TiledCanvas`] (either via [`UiEngine`] or
//!    directly).
//! 2. Bin commands into 16×16 tiles with [`TiledCanvas::commit_into`] into a caller-reused
//!    [`GpuFrameData`].
//! 3. Upload and dispatch dirty tiles on the GPU with [`TiledGpuRenderer::prepare`] and
//!    [`TiledGpuRenderer::encode`] (or [`TiledGpuRenderer::encode_with_timestamps`]).

pub mod atlas;
pub mod canvas;
pub mod color;
pub mod gpu;
pub mod layout;
pub mod tiler;

pub use taffy;

#[cfg(all(feature = "wgpu-30", not(feature = "wgpu-31")))]
pub use wgpu30 as wgpu;
#[cfg(feature = "wgpu-31")]
pub use wgpu31 as wgpu;

pub use atlas::{
    AtlasLayerUpload, AtlasUpload, DEFAULT_ICON_ATLAS_H, DEFAULT_ICON_ATLAS_W,
    DEFAULT_THUMBNAIL_MAX_PX, FontId, GlyphAtlas, GpuGlyphCurve, IconAtlas, IconAtlasSpec,
    IconRect, ImageAtlas, ImageAtlasSpec, TextAlign, TextEmitOptions, TextLayoutCache, TextShadow,
    WrappedLine, decode_png_rgba, decode_rgba, downsample_rgba,
};
pub use canvas::{CommandStampCache, StampPlacement, TiledCanvas};
pub use color::{
    Color, WHITE, linear_to_srgb_u8, pack_linear_as_srgb_rgba8, perceptual_alpha, srgb_const,
    srgb_u8_to_linear, with_alpha,
};
pub use gpu::{COMPOSITE_WGSL, GpuFrameData, TILE_PAINT_WGSL};
#[cfg(any(feature = "wgpu-30", feature = "wgpu-31"))]
pub use gpu::{EncodeOptions, TiledGpuRenderer};
#[cfg(feature = "game-primitives")]
pub use layout::BadgeShape;
pub use layout::{
    BoxProps, BoxShadow, CursorIcon, CustomWidget, DragState, FocusState, FrameInput, HoverMotion,
    HoveredTarget, LayoutPass, LogicalRect, MotionStore, NodeState, ScrollbarTheme,
    SoftShadowOptions, TextProps, Ui, UiEngine, Widget, emit_soft_shadow, gap_xy, margin_top,
    pad_all, pad_xy, rotated_aabb, size_full, size_px,
};
#[cfg(feature = "game-primitives")]
pub use tiler::{FLAG_SURFACE_SHADE, KIND_BADGE_SHAPE, KIND_CHEVRON};
pub use tiler::{
    GpuCommand, GpuTile, KIND_CIRCLE, KIND_GLYPH, KIND_ICON, KIND_IMAGE, KIND_ROTATED_RECT,
    KIND_ROUNDED_RECT, KIND_SOFT_SHADOW, KIND_VIGNETTE, MAX_CLIP_RECTS, MAX_XFORMS, TILE_SIZE,
    TileGrid, TileStats, pack_cmd_flags, unpack_cmd_flags,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Static shader validation via `naga` (compile-time/type-level check for WGSL).
    #[test]
    fn wgsl_shaders_validate_with_naga() {
        for (name, src) in [
            ("tile_paint.wgsl", TILE_PAINT_WGSL),
            ("composite.wgsl", COMPOSITE_WGSL),
        ] {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|err| {
                panic!("failed to parse {name}: {}", err.emit_to_string(src))
            });
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|err| panic!("failed to validate {name}: {err:#?}"));
        }
    }

    #[test]
    #[ignore]
    fn bench_tile_grid_bin() {
        use std::time::Instant;

        let mut grid = TileGrid::default();
        let mut cmds = Vec::with_capacity(512);
        cmds.push(GpuCommand {
            rect: [0.0, 0.0, 1920.0, 1080.0],
            fill: [0.1, 0.1, 0.12, 1.0],
            extra: [0.0; 4],
            p0: 0.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_ROUNDED_RECT, 0, 0, 0),
            aux_rgba: 0,
        });
        for i in 0..500u32 {
            let x = ((i * 73) % 1800) as f32;
            let y = ((i * 41) % 1000) as f32;
            cmds.push(GpuCommand {
                rect: [x, y, 96.0, 48.0],
                fill: [0.3, 0.4, 0.6, 0.9],
                extra: [0.0; 4],
                p0: 6.0,
                p1: 1.0,
                flags: pack_cmd_flags(KIND_ROUNDED_RECT, 0, 0, 0),
                aux_rgba: 0,
            });
        }

        let _ = grid.bin(1920, 1080, &cmds, &[], &[]);

        let iters = 200u32;
        let t_idle = Instant::now();
        for _ in 0..iters {
            let _ = grid.bin(1920, 1080, &cmds, &[], &[]);
        }
        let idle_us = t_idle.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        let t_dirty = Instant::now();
        for i in 0..iters {
            cmds[500].rect[0] = (i % 1000) as f32;
            let _ = grid.bin(1920, 1080, &cmds, &[], &[]);
        }
        let partial_us = t_dirty.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        let t_full = Instant::now();
        for _ in 0..iters {
            grid.invalidate();
            let _ = grid.bin(1920, 1080, &cmds, &[], &[]);
        }
        let full_us = t_full.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        eprintln!(
            "TileGrid::bin (1920x1080, 501 cmds): idle={idle_us:.1}us, partial={partial_us:.1}us, full={full_us:.1}us"
        );
    }
}
