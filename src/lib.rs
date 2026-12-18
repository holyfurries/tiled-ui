pub mod atlas;
pub mod canvas;
pub mod color;
pub mod gpu;
pub mod layout;
pub mod tiler;

pub use taffy;

pub use atlas::{
    AtlasUpload, DEFAULT_ICON_ATLAS_H, DEFAULT_ICON_ATLAS_W, DEFAULT_THUMBNAIL_MAX_PX, FontId,
    GlyphAtlas, GpuGlyphCurve, IconAtlas, IconAtlasSpec, IconRect, ImageAtlas, ImageAtlasSpec,
    TextLayoutCache, TextShadow, WrappedLine, decode_png_rgba, decode_rgba, downsample_rgba,
};
pub use canvas::{CommandStampCache, TiledCanvas};
pub use color::{
    WHITE, linear_to_srgb_u8, pack_linear_as_srgb_rgba8, srgb_const, srgb_u8_to_linear, with_alpha,
};
pub use gpu::{COMPOSITE_WGSL, GpuFrameData, MAX_CLIP_RECTS, TILE_PAINT_WGSL, TiledGpuRenderer};
pub use layout::{
    BadgeShape, BoxProps, BoxShadow, CursorIcon, CustomWidget, DragState, FocusState, FrameInput,
    HoverMotion, HoveredTarget, LayoutPass, LogicalRect, MotionStore, NodeState, ScrollbarTheme,
    TextProps, Ui, UiEngine, Widget, emit_soft_shadow, gap_xy, margin_top, pad_all, pad_xy,
    rotated_aabb, size_full, size_px,
};
pub use tiler::{
    FLAG_SURFACE_SHADE, GpuCommand, GpuTile, KIND_BADGE_SHAPE, KIND_CHEVRON, KIND_CIRCLE,
    KIND_GLYPH, KIND_ICON, KIND_IMAGE, KIND_ROTATED_RECT, KIND_ROUNDED_RECT, KIND_SOFT_SHADOW,
    MAX_XFORMS, TILE_SIZE, TileGrid, TileStats, pack_cmd_flags, unpack_cmd_flags,
};

#[cfg(test)]
mod tests {
    use super::*;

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
    fn pack_flags_and_srgb_rgba8_round_trip() {
        let flags = pack_cmd_flags(KIND_ROTATED_RECT, 7, 15, FLAG_SURFACE_SHADE);
        assert_eq!(
            unpack_cmd_flags(flags),
            (KIND_ROTATED_RECT, 7, 15, FLAG_SURFACE_SHADE)
        );
        let lin = srgb_const(0.45, 0.12, 0.08, 0.90);
        let packed = pack_linear_as_srgb_rgba8(lin);
        let r = srgb_u8_to_linear((packed & 0xFF) as u8);
        let g = srgb_u8_to_linear(((packed >> 8) & 0xFF) as u8);
        let b = srgb_u8_to_linear(((packed >> 16) & 0xFF) as u8);
        let a = f32::from(((packed >> 24) & 0xFF) as u8) / 255.0;
        assert!((r - lin[0]).abs() < 0.01);
        assert!((g - lin[1]).abs() < 0.01);
        assert!((b - lin[2]).abs() < 0.01);
        assert!((a - lin[3]).abs() < 0.01);
    }

    #[test]
    fn tile_grid_skips_unchanged_tiles_and_culls_occluded_commands() {
        let mut grid = TileGrid::default();
        let bg = GpuCommand {
            rect: [0.0, 0.0, 256.0, 256.0],
            fill: [0.1, 0.1, 0.1, 1.0],
            extra: [0.0; 4],
            p0: 0.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_ROUNDED_RECT, 0, 0, 0),
            aux_rgba: 0,
        };
        let fg_cover = GpuCommand {
            rect: [0.0, 0.0, 128.0, 128.0],
            fill: [0.8, 0.2, 0.2, 1.0],
            extra: [0.0; 4],
            p0: 0.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_ROUNDED_RECT, 0, 0, 0),
            aux_rgba: 0,
        };
        let cmds = vec![bg, fg_cover];

        let s1 = grid.bin(256, 256, &cmds, &[], &[]);
        assert_eq!(s1.total_tiles, 256);
        assert_eq!(s1.dirty_tiles, 256);

        let interior = grid
            .dirty_tiles()
            .iter()
            .find(|t| t.tile_x == 3 && t.tile_y == 3)
            .expect("interior tile must exist");
        assert_eq!(interior.cmd_count, 1);

        let s2 = grid.bin(256, 256, &cmds, &[], &[]);
        assert_eq!(s2.dirty_tiles, 0);

        let mut cmds3 = cmds;
        cmds3.push(GpuCommand {
            rect: [200.0, 200.0, 24.0, 24.0],
            fill: [0.2, 0.8, 0.2, 1.0],
            extra: [0.0; 4],
            p0: 4.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_ROUNDED_RECT, 0, 0, 0),
            aux_rgba: 0,
        });
        let s3 = grid.bin(256, 256, &cmds3, &[], &[]);
        assert!(s3.dirty_tiles > 0 && s3.dirty_tiles <= 16);
    }

    #[test]
    fn motion_store_eases_and_settles_cleanly() {
        let mut store = MotionStore::<u32>::default();
        store.begin_pass();
        let (s0, l0) = store.resolve(1, 1.1, -6.0, Some(1.0 / 60.0));
        store.end_pass();
        assert!(s0 > 1.0 && s0 < 1.1);
        assert!(l0 < 0.0 && l0 > -6.0);
        assert!(store.is_animating());

        for _ in 0..90 {
            store.begin_pass();
            let _ = store.resolve(1, 1.1, -6.0, Some(1.0 / 60.0));
            store.end_pass();
        }
        assert!(!store.is_animating());
        assert!(store.is_elevated(1));
    }

    #[test]
    fn focus_ring_cycles_tab_shift_tab_and_clears_on_pointer_or_missing_node() {
        let mut focus = FocusState::<u32>::default();
        // Frame 1: register 3 focusable nodes.
        focus.begin_pass(false, false, false);
        focus.register(10);
        focus.register(20);
        focus.register(30);
        focus.end_pass();
        assert_eq!(focus.focused(), None);

        // Tab -> first node (10), Tab -> 20, Shift+Tab -> 10, Shift+Tab -> wraps to 30.
        focus.begin_pass(true, false, false);
        assert_eq!(focus.focused(), Some(10));
        focus.register(10);
        focus.register(20);
        focus.register(30);
        focus.end_pass();

        focus.begin_pass(true, false, false);
        assert_eq!(focus.focused(), Some(20));
        focus.register(10);
        focus.register(20);
        focus.register(30);
        focus.end_pass();

        focus.begin_pass(false, true, false);
        assert_eq!(focus.focused(), Some(10));
        focus.register(10);
        focus.register(20);
        focus.register(30);
        focus.end_pass();

        focus.begin_pass(false, true, false);
        assert_eq!(focus.focused(), Some(30));
        focus.register(10);
        focus.register(20);
        focus.register(30);
        focus.end_pass();

        // Screen change drops node 30 -> focus clears cleanly.
        focus.begin_pass(false, false, false);
        focus.register(10);
        focus.end_pass();
        assert_eq!(focus.focused(), None);

        // Pointer click clears keyboard focus.
        focus.begin_pass(true, false, false);
        assert_eq!(focus.focused(), Some(10));
        focus.register(10);
        focus.end_pass();
        focus.begin_pass(false, false, true);
        assert_eq!(focus.focused(), None);
    }

    #[test]
    fn canvas_diffs_cursor_changes_and_drag_state_normalizes() {
        let mut canvas = TiledCanvas::default();
        assert_eq!(canvas.diff_cursor(CursorIcon::Default), None);
        assert_eq!(
            canvas.diff_cursor(CursorIcon::Pointer),
            Some(CursorIcon::Pointer)
        );
        assert_eq!(canvas.diff_cursor(CursorIcon::Pointer), None);
        assert_eq!(
            canvas.diff_cursor(CursorIcon::Grabbing),
            Some(CursorIcon::Grabbing)
        );

        let drag = DragState {
            key: 1u32,
            rect_px: [100.0, 20.0, 220.0, 24.0],
            start_px: [110.0, 32.0],
            current_px: [210.0, 32.0],
        };
        assert!((drag.normalized_x(10.0) - 0.5).abs() < 1e-4);
        assert_eq!(drag.delta_px(), [100.0, 0.0]);
    }

    #[test]
    fn command_stamp_cache_replays_translated_clips_and_evicts_untouched() {
        let mut cache: CommandStampCache<u32> = CommandStampCache::default();
        let mut out = Vec::new();
        let mut build_calls = 0u32;

        // Frame 1: build keys 1 and 2, replay key 1 at a different offset/clip/xform.
        cache.begin_frame();
        cache.stamp_or_build(1, &mut out, [10.0, 20.0], 2, 3, |buf| {
            build_calls += 1;
            buf.push(GpuCommand {
                rect: [4.0, 6.0, 40.0, 20.0],
                fill: [1.0; 4],
                extra: [0.0; 4],
                p0: 4.0,
                p1: 1.0,
                flags: pack_cmd_flags(KIND_ROUNDED_RECT, 0, 0, FLAG_SURFACE_SHADE),
                aux_rgba: 0,
            });
        });
        cache.stamp_or_build(1, &mut out, [100.0, 50.0], 5, 1, |_| {
            build_calls += 1;
        });
        cache.stamp_or_build(2, &mut out, [0.0, 0.0], 0, 0, |buf| {
            build_calls += 1;
            buf.push(GpuCommand {
                rect: [1.0, 2.0, 10.0, 10.0],
                fill: [0.5; 4],
                extra: [0.0; 4],
                p0: 0.0,
                p1: 0.0,
                flags: pack_cmd_flags(KIND_CIRCLE, 0, 0, 0),
                aux_rgba: 0,
            });
        });
        cache.end_frame();

        assert_eq!(build_calls, 2);
        assert_eq!(cache.stats(), (1, 2, 2));
        assert_eq!(out[0].rect, [14.0, 26.0, 40.0, 20.0]);
        assert_eq!(out[0].clip_index(), 2);
        assert_eq!(out[0].xform_index(), 3);
        assert_eq!(out[0].extra_flags(), FLAG_SURFACE_SHADE);
        assert_eq!(out[1].rect, [104.0, 56.0, 40.0, 20.0]);
        assert_eq!(out[1].clip_index(), 5);
        assert_eq!(out[1].xform_index(), 1);

        // Frame 2: only touch key 2 -> key 1 must be evicted and pool compacted.
        out.clear();
        cache.begin_frame();
        cache.stamp_or_build(2, &mut out, [5.0, 5.0], 1, 0, |_| {
            build_calls += 1;
        });
        cache.end_frame();
        assert_eq!(build_calls, 2);
        assert_eq!(cache.stats(), (2, 2, 1));
        assert_eq!(out[0].rect, [6.0, 7.0, 10.0, 10.0]);
        assert_eq!(out[0].clip_index(), 1);
    }

    #[test]
    fn commit_into_reuses_frame_buffers_and_preserves_clip_radii() {
        let mut canvas = TiledCanvas::default();
        let mut glyphs = GlyphAtlas::new();
        let mut frame = GpuFrameData::default();

        canvas.begin_frame();
        canvas.clip_rects[0] = [10.0, 10.0, 200.0, 100.0];
        canvas.clip_radii[0] = 12.0;
        canvas.clip_count = 1;
        canvas.commands.push(GpuCommand {
            rect: [0.0, 0.0, 256.0, 256.0],
            fill: [0.2, 0.3, 0.4, 1.0],
            extra: [0.0; 4],
            p0: 8.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_ROUNDED_RECT, 1, 0, 0),
            aux_rgba: 0,
        });
        let s1 = canvas.commit_into(256, 256, &mut glyphs, None, None, &mut frame);
        assert!(s1.dirty_tiles > 0);
        assert_eq!(frame.clip_radii[0], 12.0);
        let cmd_ptr = frame.commands.as_ptr();

        // Second identical frame: 0 dirty tiles, buffer capacity preserved.
        let s2 = canvas.commit_into(256, 256, &mut glyphs, None, None, &mut frame);
        assert_eq!(s2.dirty_tiles, 0);
        assert!(frame.commands.is_empty());
        assert_eq!(frame.commands.as_ptr(), cmd_ptr);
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

        // Warmup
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
