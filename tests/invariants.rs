use std::collections::HashSet;

use proptest::prelude::*;
use tiled_ui::{
    Color, CommandStampCache, CursorIcon, FocusState, GlyphAtlas, GpuCommand, GpuFrameData,
    KIND_CIRCLE, KIND_GLYPH, KIND_ICON, KIND_IMAGE, KIND_ROTATED_RECT, KIND_ROUNDED_RECT,
    KIND_SOFT_SHADOW, KIND_VIGNETTE, MAX_CLIP_RECTS, MAX_XFORMS, MotionStore, TILE_SIZE, TileGrid,
    TiledCanvas, decode_png_rgba, linear_to_srgb_u8, pack_cmd_flags, pack_linear_as_srgb_rgba8,
    perceptual_alpha, srgb_u8_to_linear, unpack_cmd_flags,
};

fn arb_kind() -> impl Strategy<Value = u8> {
    prop_oneof![
        Just(KIND_ROUNDED_RECT),
        Just(KIND_GLYPH),
        Just(KIND_ICON),
        Just(KIND_CIRCLE),
        Just(KIND_SOFT_SHADOW),
        Just(KIND_IMAGE),
        Just(KIND_ROTATED_RECT),
        Just(KIND_VIGNETTE),
    ]
}

fn arb_command(max_clip: u16, max_xform: u16) -> impl Strategy<Value = GpuCommand> {
    (
        (
            -32.0f32..512.0,
            -32.0f32..512.0,
            0.0f32..256.0,
            0.0f32..256.0,
        ),
        (0.0f32..=1.0, 0.0f32..=1.0, 0.0f32..=1.0, 0.0f32..=1.0),
        0.0f32..24.0,
        0.0f32..8.0,
        arb_kind(),
        0u16..=max_clip,
        0u16..=max_xform,
    )
        .prop_map(
            |((x, y, w, h), (r, g, b, a), p0, p1, kind, clip, xform)| GpuCommand {
                rect: [x, y, w, h],
                fill: [r, g, b, a],
                extra: [0.0, 0.0, 0.0, 1.0],
                p0,
                p1,
                flags: pack_cmd_flags(kind, clip, xform, 0),
                aux_rgba: 0,
            },
        )
}

#[derive(Clone, Debug)]
enum TileOp {
    Resize(u32, u32),
    Invalidate,
    Bin(Vec<GpuCommand>),
    RepeatSame,
}

fn arb_tile_op() -> impl Strategy<Value = TileOp> {
    prop_oneof![
        3 => (16u32..512, 16u32..512).prop_map(|(w, h)| TileOp::Resize(w, h)),
        2 => Just(TileOp::Invalidate),
        6 => prop::collection::vec(arb_command(4, 4), 0..40).prop_map(TileOp::Bin),
        4 => Just(TileOp::RepeatSame),
    ]
}

#[derive(Clone, Debug)]
enum StampOp {
    Stamp {
        key: u8,
        offset: [f32; 2],
        clip: u16,
        xform: u16,
        count: u8,
    },
    NextFrame,
    Clear,
}

fn arb_stamp_op() -> impl Strategy<Value = StampOp> {
    prop_oneof![
        8 => (0u8..16, -200.0f32..200.0, -200.0f32..200.0, 0u16..=1023, 0u16..=1023, 1u8..4).prop_map(
            |(key, dx, dy, clip, xform, count)| StampOp::Stamp {
                key,
                offset: [dx, dy],
                clip,
                xform,
                count,
            },
        ),
        3 => Just(StampOp::NextFrame),
        1 => Just(StampOp::Clear),
    ]
}

#[derive(Clone, Debug)]
enum FocusOp {
    Pass {
        tab: bool,
        shift_tab: bool,
        pointer_click: bool,
        nodes: Vec<u8>,
    },
}

fn arb_focus_op() -> impl Strategy<Value = FocusOp> {
    (
        any::<bool>(),
        any::<bool>(),
        any::<bool>(),
        prop::collection::vec(0u8..12, 0..8),
    )
        .prop_map(|(tab, shift_tab, pointer_click, nodes)| FocusOp::Pass {
            tab,
            shift_tab,
            pointer_click,
            nodes,
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn pbt_pack_cmd_flags_round_trip(
        kind in 0u8..16,
        clip in 0u16..=1023,
        xform in 0u16..=1023,
        extra_high in any::<u32>(),
    ) {
        let extra = extra_high & !0x00FF_FFFF;
        let packed = pack_cmd_flags(kind, clip, xform, extra);
        prop_assert_eq!(unpack_cmd_flags(packed), (kind, usize::from(clip), usize::from(xform), extra));
    }

    #[test]
    fn pbt_perceptual_alpha_matches_srgb_transmittance(p1 in 0.0f32..=1.0, p2 in 0.0f32..=1.0) {
        prop_assert_eq!(perceptual_alpha(0.0), 0.0);
        prop_assert_eq!(perceptual_alpha(1.0), 1.0);
        let (lo, hi) = if p1 <= p2 { (p1, p2) } else { (p2, p1) };
        let a_lo = perceptual_alpha(lo);
        let a_hi = perceptual_alpha(hi);
        prop_assert!((0.0..=1.0).contains(&a_lo));
        prop_assert!(a_lo <= a_hi, "must be monotonic: {lo} -> {a_lo}, {hi} -> {a_hi}");
        let expected_srgb = ((1.0 - lo) * 255.0 + 0.5) as u8;
        let actual_srgb = linear_to_srgb_u8(1.0 - a_lo);
        prop_assert!(
            actual_srgb.abs_diff(expected_srgb) <= 1,
            "opacity {lo}: expected remaining sRGB {expected_srgb}, got {actual_srgb} (linear a={a_lo})"
        );
    }

    #[test]
    fn pbt_srgb_rgba8_pack_round_trip(
        r in 0.0f32..=1.0,
        g in 0.0f32..=1.0,
        b in 0.0f32..=1.0,
        a in 0.0f32..=1.0,
    ) {
        let packed = pack_linear_as_srgb_rgba8([r, g, b, a]);
        let dr = srgb_u8_to_linear((packed & 0xFF) as u8);
        let dg = srgb_u8_to_linear(((packed >> 8) & 0xFF) as u8);
        let db = srgb_u8_to_linear(((packed >> 16) & 0xFF) as u8);
        let da = f32::from(((packed >> 24) & 0xFF) as u8) / 255.0;
        prop_assert!((dr - r).abs() <= 0.015, "r: {r} -> {dr}");
        prop_assert!((dg - g).abs() <= 0.015, "g: {g} -> {dg}");
        prop_assert!((db - b).abs() <= 0.015, "b: {b} -> {db}");
        prop_assert!((da - a).abs() <= 0.005, "a: {a} -> {da}");
    }

    #[test]
    fn swarm_tile_grid_stateful_invariants(ops in prop::collection::vec(arb_tile_op(), 1..24)) {
        let mut grid = TileGrid::default();
        let mut w = 256u32;
        let mut h = 256u32;
        let mut last_cmds: Vec<GpuCommand> = Vec::new();
        let clips = [
            [0.0, 0.0, 200.0, 200.0],
            [32.0, 32.0, 128.0, 128.0],
            [64.0, 0.0, 256.0, 256.0],
            [10.0, 10.0, 60.0, 60.0],
        ];
        let xforms = [
            [128.0, 128.0, 1.0, 0.0],
            [128.0, 128.0, 0.0, 1.0],
            [64.0, 64.0, 0.70710677, 0.70710677],
            [200.0, 100.0, -1.0, 0.0],
        ];
        let mut has_binned = false;

        for op in ops {
            match op {
                TileOp::Resize(nw, nh) => {
                    if nw != w || nh != h {
                        w = nw;
                        h = nh;
                        has_binned = false;
                    }
                }
                TileOp::Invalidate => {
                    grid.invalidate();
                    prop_assert!(grid.is_invalidated());
                }
                TileOp::Bin(cmds) => {
                    last_cmds = cmds;
                    let stats = grid.bin(w, h, &last_cmds, &clips, &xforms);
                    has_binned = true;
                    let expected_tiles = w.div_ceil(TILE_SIZE) * h.div_ceil(TILE_SIZE);
                    prop_assert_eq!(stats.total_tiles, expected_tiles);
                    prop_assert_eq!(stats.dirty_tiles as usize, grid.dirty_tiles().len());
                    prop_assert!(stats.dirty_tiles <= stats.total_tiles);
                    prop_assert_eq!(stats.dirty_bounds_px.is_some(), !grid.dirty_tiles().is_empty());
                    if let Some([dx, dy, dw, dh]) = stats.dirty_bounds_px {
                        prop_assert!(dx + dw <= w && dy + dh <= h);
                    }
                    let indices = grid.tile_cmd_indices();
                    for tile in grid.dirty_tiles() {
                        let start = tile.cmd_offset as usize;
                        let end = start + tile.cmd_count as usize;
                        prop_assert!(end <= indices.len());
                        // Commands in each tile must be strictly descending (front-to-back).
                        for pair in indices[start..end].windows(2) {
                            prop_assert!(pair[0] > pair[1]);
                        }
                        for &idx in &indices[start..end] {
                            prop_assert!((idx as usize) < last_cmds.len());
                        }
                    }
                }
                TileOp::RepeatSame => {
                    if has_binned && !grid.is_invalidated() {
                        let stats = grid.bin(w, h, &last_cmds, &clips, &xforms);
                        prop_assert_eq!(stats.dirty_tiles, 0);
                        prop_assert!(grid.dirty_tiles().is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn swarm_command_stamp_cache_invariants(ops in prop::collection::vec(arb_stamp_op(), 1..40)) {
        let mut cache: CommandStampCache<u8> = CommandStampCache::default();
        let mut out = Vec::new();
        let mut active_keys: HashSet<u8> = HashSet::new();
        let mut prev_frame_keys: HashSet<u8> = HashSet::new();
        let mut in_frame = false;

        for op in ops {
            match op {
                StampOp::Stamp { key, offset, clip, xform, count } => {
                    if !in_frame {
                        cache.begin_frame();
                        in_frame = true;
                    }
                    let before = out.len();
                    let was_cached = active_keys.contains(&key) || prev_frame_keys.contains(&key);
                    let mut built = false;
                    cache.stamp_or_build(key, &mut out, offset, clip, xform, |buf| {
                        built = true;
                        for i in 0..count {
                            buf.push(GpuCommand {
                                rect: [f32::from(i), f32::from(i), 16.0, 16.0],
                                fill: [1.0; 4],
                                extra: [0.0; 4],
                                p0: 2.0,
                                p1: 1.0,
                                flags: pack_cmd_flags(KIND_ROUNDED_RECT, 0, 0, 0),
                                aux_rgba: 0,
                            });
                        }
                    });
                    if was_cached {
                        prop_assert!(!built, "cached key {key} should not rebuild");
                    }
                    active_keys.insert(key);
                    for cmd in &out[before..] {
                        prop_assert_eq!(cmd.clip_index(), usize::from(clip & 0x3FF));
                        prop_assert_eq!(cmd.xform_index(), usize::from(xform & 0x3FF));
                    }
                }
                StampOp::NextFrame => {
                    if in_frame {
                        cache.end_frame();
                        let (_, _, cached) = cache.stats();
                        prop_assert_eq!(cached, active_keys.len());
                        prev_frame_keys = std::mem::take(&mut active_keys);
                        in_frame = false;
                    }
                }
                StampOp::Clear => {
                    cache.clear();
                    active_keys.clear();
                    prev_frame_keys.clear();
                    in_frame = false;
                }
            }
        }
    }

    #[test]
    fn swarm_focus_and_motion_invariants(
        ops in prop::collection::vec(arb_focus_op(), 1..25),
        target_scale in 0.8f32..1.5,
        target_lift in -24.0f32..24.0,
        dt in 0.001f32..0.05,
    ) {
        let mut focus = FocusState::<u8>::default();
        for FocusOp::Pass { tab, shift_tab, pointer_click, nodes } in ops {
            focus.begin_pass(tab, shift_tab, pointer_click);
            if pointer_click && !tab && !shift_tab {
                prop_assert_eq!(focus.focused(), None);
            }
            for &n in &nodes {
                focus.register(n);
            }
            focus.end_pass();
            if let Some(f) = focus.focused() {
                prop_assert!(nodes.contains(&f), "focused node {f} must be in registered set");
            }
        }

        let mut motion = MotionStore::<u8>::default();
        for _ in 0..120 {
            motion.begin_pass();
            let (s, l) = motion.resolve(1, target_scale, target_lift, Some(dt));
            motion.end_pass();
            prop_assert!(s.is_finite() && l.is_finite());
        }
    }

    #[test]
    fn pbt_canvas_commit_into_reuses_buffers(
        w in 32u32..320,
        h in 32u32..320,
        clip_r in 0.0f32..32.0,
        cmds in prop::collection::vec(arb_command(1, 0), 1..16),
    ) {
        let mut canvas = TiledCanvas::default();
        let mut glyphs = GlyphAtlas::new();
        let mut frame = GpuFrameData::default();

        canvas.begin_frame();
        let clip_idx = canvas.push_clip([0.0, 0.0, w as f32, h as f32], clip_r);
        prop_assert_eq!(clip_idx, 1);
        canvas.commands.extend_from_slice(&cmds);

        let s1 = canvas.commit_into(w, h, &mut glyphs, None, None, &mut frame);
        prop_assert!(s1.dirty_tiles > 0);
        prop_assert_eq!(frame.clip_radii[0], clip_r);
        prop_assert!(MAX_CLIP_RECTS >= 1023);
        prop_assert!(MAX_XFORMS >= 1023);

        let ptr = frame.commands.as_ptr();
        let tile_ptr = frame.dirty_tiles.as_ptr();
        let s2 = canvas.commit_into(w, h, &mut glyphs, None, None, &mut frame);
        prop_assert_eq!(s2.dirty_tiles, 0);
        prop_assert_eq!(frame.commands.as_ptr(), ptr);

        let s3 = canvas.commit_unchanged_into(w, h, &mut frame);
        prop_assert!(frame.visible);
        prop_assert_eq!(s3.dirty_tiles, 0);
        prop_assert_eq!(frame.commands.as_ptr(), ptr);
        prop_assert_eq!(frame.dirty_tiles.as_ptr(), tile_ptr);

        let s4 = canvas.commit_hidden_into(w, h, &mut frame);
        prop_assert!(!frame.visible);
        prop_assert_eq!(s4.dirty_tiles, 0);
        prop_assert!(canvas.is_invalidated());
        prop_assert_eq!(frame.commands.as_ptr(), ptr);
        prop_assert_eq!(frame.dirty_tiles.as_ptr(), tile_ptr);

        // Cursor diff is idempotent on repeated calls.
        let _ = canvas.diff_cursor(CursorIcon::Pointer);
        prop_assert_eq!(canvas.diff_cursor(CursorIcon::Pointer), None);
    }

    #[test]
    fn chaos_decoders_never_panic_on_arbitrary_bytes(bytes in prop::collection::vec(any::<u8>(), 0..512)) {
        let _ = decode_png_rgba(&bytes);
        let mut atlas = GlyphAtlas::new();
        let _ = atlas.add_font(&bytes);
    }

    #[test]
    fn pbt_color_mix_and_command_builders(
        a in [0.0f32..=1.0, 0.0f32..=1.0, 0.0f32..=1.0, 0.0f32..=1.0],
        b in [0.0f32..=1.0, 0.0f32..=1.0, 0.0f32..=1.0, 0.0f32..=1.0],
        t in 0.0f32..=1.0,
        hw in 4.0f32..200.0,
        hh in 4.0f32..200.0,
        radius in 0.0f32..24.0,
        angle in -std::f32::consts::PI..std::f32::consts::PI,
        border in 0.5f32..8.0,
        blur in 1.0f32..24.0,
        clip in 0u16..1024,
    ) {
        let ca = Color::from_linear(a[0], a[1], a[2], a[3]);
        let cb = Color::from_linear(b[0], b[1], b[2], b[3]);
        prop_assert_eq!(ca.mix(cb, 0.0), ca);
        let mixed = ca.mix(cb, t).to_linear();
        for ch in 0..4 {
            let lo = a[ch].min(b[ch]) - 1e-6;
            let hi = a[ch].max(b[ch]) + 1e-6;
            prop_assert!(mixed[ch] >= lo && mixed[ch] <= hi);
        }

        let rot = GpuCommand::rotated_rect([100.0, 100.0], [hw, hh], radius, angle, ca)
            .with_border(border, cb)
            .with_clip(clip);
        prop_assert_eq!(rot.kind(), KIND_ROTATED_RECT);
        prop_assert_eq!(rot.extra, [hw, hh, radius, angle]);
        prop_assert_eq!(rot.p1, border);
        prop_assert_eq!(rot.aux_rgba, pack_linear_as_srgb_rgba8(cb.to_linear()));
        prop_assert_eq!(rot.clip_index(), usize::from(clip));

        let sh = GpuCommand::soft_shadow([100.0, 100.0], [hw, hh], radius, angle, blur, ca)
            .with_clip(clip);
        prop_assert_eq!(sh.kind(), KIND_SOFT_SHADOW);
        prop_assert_eq!(sh.extra, [hw, hh, radius, angle]);
        prop_assert_eq!(sh.p0, blur);
        prop_assert_eq!(sh.clip_index(), usize::from(clip));
    }
}
