struct ScreenParams {
    width: u32,
    height: u32,
    icon_atlas_w: u32,
    icon_atlas_h: u32,
    // bit 0: dirty-tile heatmap overlay enabled; bits 1..2: frame parity (0..3)
    debug_flags: u32,
    clip_count: u32,
    xform_count: u32,
    _pad: u32,
}

struct ClipRect {
    rect: vec4<f32>,
    radius_pad: vec4<f32>,
}

struct Command {
    // (x, y, width, height) in physical pixels
    rect: vec4<f32>,
    // Linear RGBA fill / tint color
    fill: vec4<f32>,
    // Shapes: border linear RGBA. Glyphs: (curve_offset, curve_count, inner_w_px, inner_h_px).
    // Icons: atlas pixel rect (x, y, w, h). Images: atlas UV rect (u0, v0, du, dv).
    // Rotated primitives: (half_w_px, half_h_px, radius_or_stroke_px, angle_rad).
    extra: vec4<f32>,
    // Scalar param 0: corner_radius_px (rect), filter_mode (icon), blur_px (soft shadow), body_ratio (badge)
    p0: f32,
    // Scalar param 1: border_px
    p1: f32,
    // Packed bits: 0..3 = kind, 4..7 = clip_idx (1..=8), 8..12 = xform_idx (1..=16), 13 = surface shade
    // kind: 0 = rounded rect (negative p0 = bottom-only corners), 1 = GPU Bezier glyph,
    //       2 = icon (RGBA), 3 = circle, 4 = soft shadow/glow, 5 = textured image quad,
    //       6 = badge shape (p0 > 0: pennant body ratio; p0 <= 0: heater shield),
    //       7 = rotated stroked rounded rect, 8 = stroked symmetric chevron
    flags: u32,
    // Packed sRGB RGBA8 secondary color for rotated primitive borders (unpack4x8unorm)
    aux_rgba: u32,
}

struct TileRecord {
    tile_x: u32,
    tile_y: u32,
    cmd_offset: u32,
    cmd_count: u32,
}

struct GlyphCurve {
    p01: vec4<f32>,
    p2_pad: vec4<f32>,
}

@group(0) @binding(0) var<uniform> screen: ScreenParams;
@group(0) @binding(1) var<storage, read> commands: array<Command>;
@group(0) @binding(2) var<storage, read> dirty_tiles: array<TileRecord>;
@group(0) @binding(3) var<storage, read> tile_cmd_indices: array<u32>;
@group(0) @binding(4) var<storage, read> glyph_curves: array<GlyphCurve>;
@group(0) @binding(5) var icon_atlas: texture_2d<f32>;
@group(0) @binding(6) var out_cache: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7) var image_atlas: texture_2d_array<f32>;
@group(0) @binding(8) var image_sampler: sampler;
@group(0) @binding(9) var<storage, read> clip_rects: array<ClipRect>;
@group(0) @binding(10) var<storage, read> xforms: array<vec4<f32>>;

fn srgb_to_linear_ch(c: f32) -> f32 {
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

fn unpack_srgb_rgba8(packed: u32) -> vec4<f32> {
    let c = unpack4x8unorm(packed);
    return vec4<f32>(
        srgb_to_linear_ch(c.r),
        srgb_to_linear_ch(c.g),
        srgb_to_linear_ch(c.b),
        c.a,
    );
}

fn sd_rounded_box(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r_raw = abs(radius);
    let r_corner = select(r_raw, 0.0, radius < 0.0 && p.y < 0.0);
    let r = min(r_corner, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn half_plane(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let e = b - a;
    let n = normalize(vec2<f32>(e.y, -e.x));
    return dot(p - a, n);
}

// Slug-style exact quadratic Bezier root eligibility bitmask (Eric Lengyel, JCGT 2017).
fn calc_root_code(y0: f32, y1: f32, y2: f32) -> u32 {
    let idx = select(0u, 1u, y0 > 0.0) | select(0u, 2u, y1 > 0.0) | select(0u, 4u, y2 > 0.0);
    return (0x2E74u >> (idx * 2u)) & 3u;
}

fn eval_bezier_glyph(q: vec2<f32>, px_scale: vec2<f32>, offset: u32, _count: u32) -> f32 {
    let header = glyph_curves[offset];
    let h_band = u32(clamp(floor(q.y * 4.0), 0.0, 3.0));
    let v_band = u32(clamp(floor(q.x * 4.0), 0.0, 3.0));
    let h_packed = bitcast<u32>(header.p01[h_band]);
    let v_packed = bitcast<u32>(header.p2_pad[v_band]);
    let h_start = offset + (h_packed & 0xFFFFu);
    let h_count = h_packed >> 16u;
    let v_start = offset + (v_packed & 0xFFFFu);
    let v_count = v_packed >> 16u;

    var h_cov = 0.0;
    var h_w = 0.0;
    for (var i = 0u; i < h_count; i = i + 1u) {
        let curve = glyph_curves[h_start + i];
        // Curves in each H-band are sorted by descending max_x (p2_pad.z); early-exit once left of q.
        if ((curve.p2_pad.z - q.x) * px_scale.x <= -0.5) {
            break;
        }
        let a = curve.p01.xy - q;
        let b = curve.p01.zw - q;
        let c = curve.p2_pad.xy - q;

        let h_code = calc_root_code(a.y, b.y, c.y);
        if (h_code != 0u) {
            let disc = b.y * b.y - a.y * c.y;
            if (disc >= 0.0) {
                let ay = a.y - 2.0 * b.y + c.y;
                let by = a.y - b.y;
                var t1: f32;
                var t2: f32;
                if (abs(ay) < 1e-5) {
                    let t = a.y / (2.0 * by);
                    t1 = t;
                    t2 = t;
                } else {
                    let s = sqrt(disc);
                    t1 = (by - s) / ay;
                    t2 = (by + s) / ay;
                }
                let ax = a.x - 2.0 * b.x + c.x;
                let bx = a.x - b.x;
                if ((h_code & 1u) != 0u) {
                    let x_px = ((ax * t1 - 2.0 * bx) * t1 + a.x) * px_scale.x;
                    h_cov = h_cov + clamp(x_px + 0.5, 0.0, 1.0);
                    h_w = max(h_w, clamp(1.0 - abs(x_px) * 2.0, 0.0, 1.0));
                }
                if ((h_code & 2u) != 0u) {
                    let x_px = ((ax * t2 - 2.0 * bx) * t2 + a.x) * px_scale.x;
                    h_cov = h_cov - clamp(x_px + 0.5, 0.0, 1.0);
                    h_w = max(h_w, clamp(1.0 - abs(x_px) * 2.0, 0.0, 1.0));
                }
            }
        }
    }

    var v_cov = 0.0;
    var v_w = 0.0;
    for (var i = 0u; i < v_count; i = i + 1u) {
        let curve = glyph_curves[v_start + i];
        // Curves in each V-band are sorted by descending max_y (p2_pad.w); early-exit once below q.
        if ((curve.p2_pad.w - q.y) * px_scale.y <= -0.5) {
            break;
        }
        let a = curve.p01.xy - q;
        let b = curve.p01.zw - q;
        let c = curve.p2_pad.xy - q;

        let v_code = calc_root_code(a.x, b.x, c.x);
        if (v_code != 0u) {
            let disc = b.x * b.x - a.x * c.x;
            if (disc >= 0.0) {
                let ax = a.x - 2.0 * b.x + c.x;
                let bx = a.x - b.x;
                var t1: f32;
                var t2: f32;
                if (abs(ax) < 1e-5) {
                    let t = a.x / (2.0 * bx);
                    t1 = t;
                    t2 = t;
                } else {
                    let s = sqrt(disc);
                    t1 = (bx - s) / ax;
                    t2 = (bx + s) / ax;
                }
                let ay = a.y - 2.0 * b.y + c.y;
                let by = a.y - b.y;
                if ((v_code & 1u) != 0u) {
                    let y_px = ((ay * t1 - 2.0 * by) * t1 + a.y) * px_scale.y;
                    v_cov = v_cov - clamp(y_px + 0.5, 0.0, 1.0);
                    v_w = max(v_w, clamp(1.0 - abs(y_px) * 2.0, 0.0, 1.0));
                }
                if ((v_code & 2u) != 0u) {
                    let y_px = ((ay * t2 - 2.0 * by) * t2 + a.y) * px_scale.y;
                    v_cov = v_cov + clamp(y_px + 0.5, 0.0, 1.0);
                    v_w = max(v_w, clamp(1.0 - abs(y_px) * 2.0, 0.0, 1.0));
                }
            }
        }
    }

    let w_sum = h_w + v_w;
    let signed_cov = select(
        0.5 * (h_cov + v_cov),
        (h_cov * h_w + v_cov * v_w) / max(w_sum, 1e-4),
        w_sum > 1e-4,
    );
    return clamp(abs(signed_cov), 0.0, 1.0);
}

const CMD_BATCH: u32 = 16u;
var<workgroup> wg_cmds: array<Command, 16>;
var<workgroup> wg_rot_cs: array<vec2<f32>, 16>;
var<workgroup> wg_cmd_count: u32;
var<workgroup> wg_cmd_offset: u32;
var<workgroup> wg_any_active: atomic<u32>;
var<workgroup> wg_keep_going: u32;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let tile = dirty_tiles[wg_id.x];
    if (local_idx == 0u) {
        wg_cmd_count = tile.cmd_count;
        wg_cmd_offset = tile.cmd_offset;
    }
    let cmd_count = workgroupUniformLoad(&wg_cmd_count);
    let cmd_offset = workgroupUniformLoad(&wg_cmd_offset);

    let px = tile.tile_x * 16u + local_id.x;
    let py = tile.tile_y * 16u + local_id.y;
    let in_bounds = px < screen.width && py < screen.height;

    let p = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    // Front-to-back premultiplied linear RGBA accumulation with early opaque exit.
    var acc = vec4<f32>(0.0);

    for (var base = 0u; base < cmd_count; base = base + CMD_BATCH) {
        let batch_len = min(CMD_BATCH, cmd_count - base);
        if (local_idx == 0u) {
            atomicStore(&wg_any_active, 0u);
        }
        if (local_idx < batch_len) {
            let loaded = commands[tile_cmd_indices[cmd_offset + base + local_idx]];
            wg_cmds[local_idx] = loaded;
            let k = loaded.flags & 15u;
            if (k == 4u || k == 7u || k == 8u) {
                wg_rot_cs[local_idx] = vec2<f32>(cos(loaded.extra.w), sin(loaded.extra.w));
            }
        }
        workgroupBarrier();

        if (in_bounds && acc.a < 0.996) {
            for (var j = 0u; j < batch_len; j = j + 1u) {
                let cmd = wg_cmds[j];
                let flags = cmd.flags;
                let clip_idx = (flags >> 4u) & 0x3FFu;
                var clip_cov = 1.0;
                if (clip_idx > 0u && clip_idx <= screen.clip_count) {
                    let clip = clip_rects[clip_idx - 1u];
                    let cr = clip.rect;
                    if (p.x < cr.x || p.y < cr.y || p.x > cr.x + cr.z || p.y > cr.y + cr.w) {
                        continue;
                    }
                    let clip_r = clip.radius_pad.x;
                    if (clip_r > 0.0) {
                        let chalf = cr.zw * 0.5;
                        let cd = sd_rounded_box(p - (cr.xy + chalf), chalf, clip_r);
                        clip_cov = clamp(0.5 - cd, 0.0, 1.0);
                        if (clip_cov <= 0.0) {
                            continue;
                        }
                    }
                }
                let xform_idx = (flags >> 14u) & 0x3FFu;
                var q_px = p;
                if (xform_idx > 0u && xform_idx <= screen.xform_count) {
                    let xf = xforms[xform_idx - 1u];
                    let rel = p - xf.xy;
                    q_px = xf.xy + vec2<f32>(
                        rel.x * xf.z + rel.y * xf.w,
                        -rel.x * xf.w + rel.y * xf.z,
                    );
                }
                // Cheap per-pixel AABB reject (1 px AA pad matching tiler.rs tile_bounds).
                if (q_px.x < cmd.rect.x - 1.0 || q_px.y < cmd.rect.y - 1.0
                    || q_px.x > cmd.rect.x + cmd.rect.z + 1.0
                    || q_px.y > cmd.rect.y + cmd.rect.w + 1.0)
                {
                    continue;
                }
                let kind = flags & 15u;
                var src = vec4<f32>(0.0);

                if (kind == 0u) {
                    let half_size = cmd.rect.zw * 0.5;
                    let center = cmd.rect.xy + half_size;
                    let rel = q_px - center;
                    let d = sd_rounded_box(rel, half_size, cmd.p0);
                    let alpha = clamp(0.5 - d, 0.0, 1.0);
                    if (alpha > 0.0) {
                        let border_px = cmd.p1;
                        var fill_col = cmd.fill;
                        if ((flags & 0x01000000u) != 0u) {
                            // Subtle vertical surface gradient, gentle side vignette, and neutral top bevel.
                            let uv = clamp((rel + half_size) / max(cmd.rect.zw, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
                            let v_grad = mix(1.045, 0.925, uv.y);
                            let edge_x = abs(uv.x - 0.5) * 2.0;
                            let vignette = 1.0 - 0.045 * edge_x * edge_x;
                            fill_col = vec4<f32>(fill_col.rgb * (v_grad * vignette), fill_col.a);
                        }
                        let fill_pm = vec4<f32>(fill_col.rgb * fill_col.a, fill_col.a);
                        var pm = fill_pm;
                        if (border_px > 0.0) {
                            let interior = clamp(-d - border_px + 0.5, 0.0, 1.0);
                            let edge_pm = vec4<f32>(cmd.extra.rgb * cmd.extra.a, cmd.extra.a);
                            pm = mix(edge_pm, fill_pm, interior);
                            if ((flags & 0x01000000u) != 0u) {
                                let top_glint = (1.0 - smoothstep(border_px, border_px + 1.6, rel.y + half_size.y)) * interior;
                                pm = vec4<f32>(pm.rgb + vec3<f32>(0.055) * top_glint * pm.a, pm.a);
                            }
                        }
                        src = pm * alpha;
                    }
                } else if (kind == 1u) {
                    let local = q_px - cmd.rect.xy;
                    if (local.x >= 0.0 && local.y >= 0.0 && local.x < cmd.rect.z && local.y < cmd.rect.w) {
                        let inner_size = max(cmd.extra.zw, vec2<f32>(1e-3));
                        let q = (local - vec2<f32>(1.0)) / inner_size;
                        let cov = eval_bezier_glyph(
                            q,
                            inner_size,
                            u32(cmd.extra.x + 0.5),
                            u32(cmd.extra.y + 0.5),
                        );
                        // Perceptual stem darkening for dark ink on bright surfaces (matches FreeType/CoreText).
                        let ink_luma = dot(cmd.fill.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                        let dark_weight = 1.0 - smoothstep(0.05, 0.35, ink_luma);
                        let adjusted = mix(cov, pow(max(cov, 0.0), 0.76), dark_weight);
                        let a = cmd.fill.a * adjusted;
                        src = vec4<f32>(cmd.fill.rgb * a, a);
                    }
                } else if (kind == 2u) {
                    let local = q_px - cmd.rect.xy;
                    if (local.x > -0.5 && local.y > -0.5 && local.x < cmd.rect.z + 0.5 && local.y < cmd.rect.w + 0.5) {
                        let screen_size = max(cmd.rect.zw, vec2<f32>(1.0));
                        let uv = clamp(local / screen_size, vec2<f32>(0.0), vec2<f32>(1.0));
                        let edge_cov = clamp(min(local.x, cmd.rect.z - local.x) + 0.5, 0.0, 1.0)
                            * clamp(min(local.y, cmd.rect.w - local.y) + 0.5, 0.0, 1.0);
                        let tex_size = cmd.extra.zw;
                        let p_tex = uv * tex_size - vec2<f32>(0.5);
                        let max_x = i32(tex_size.x) - 1;
                        let max_y = i32(tex_size.y) - 1;
                        var x0: i32;
                        var y0: i32;
                        var x1: i32;
                        var y1: i32;
                        var tx_f: f32;
                        var ty_f: f32;
                        if (cmd.p0 > 0.5) {
                            let fx = clamp(p_tex.x, 0.0, max(tex_size.x - 1.0, 0.0));
                            let fy = clamp(p_tex.y, 0.0, max(tex_size.y - 1.0, 0.0));
                            x0 = i32(floor(fx));
                            y0 = i32(floor(fy));
                            x1 = min(x0 + 1, max_x);
                            y1 = min(y0 + 1, max_y);
                            tx_f = fx - f32(x0);
                            ty_f = fy - f32(y0);
                        } else {
                            // Sharp-bilinear pixel-art filtering: keeps texel interiors crisp while
                            // anti-aliasing the 1-screen-pixel band straddling texel edges so pixel
                            // icons glide smoothly during hover scaling, lift, and hand-fan tilt.
                            let texel_per_px = max(tex_size / screen_size, vec2<f32>(1e-4));
                            let i0 = floor(p_tex);
                            let frac = p_tex - i0;
                            let blend = clamp(
                                (frac - vec2<f32>(0.5)) / texel_per_px + vec2<f32>(0.5),
                                vec2<f32>(0.0),
                                vec2<f32>(1.0),
                            );
                            x0 = clamp(i32(i0.x), 0, max_x);
                            y0 = clamp(i32(i0.y), 0, max_y);
                            x1 = clamp(i32(i0.x) + 1, 0, max_x);
                            y1 = clamp(i32(i0.y) + 1, 0, max_y);
                            tx_f = blend.x;
                            ty_f = blend.y;
                        }
                        let ox = i32(cmd.extra.x);
                        let oy = i32(cmd.extra.y);
                        let c00 = textureLoad(icon_atlas, vec2<i32>(ox + x0, oy + y0), 0);
                        let c10 = textureLoad(icon_atlas, vec2<i32>(ox + x1, oy + y0), 0);
                        let c01 = textureLoad(icon_atlas, vec2<i32>(ox + x0, oy + y1), 0);
                        let c11 = textureLoad(icon_atlas, vec2<i32>(ox + x1, oy + y1), 0);
                        let p00 = vec4<f32>(c00.rgb * c00.a, c00.a);
                        let p10 = vec4<f32>(c10.rgb * c10.a, c10.a);
                        let p01 = vec4<f32>(c01.rgb * c01.a, c01.a);
                        let p11 = vec4<f32>(c11.rgb * c11.a, c11.a);
                        let premul = mix(mix(p00, p10, tx_f), mix(p01, p11, tx_f), ty_f);
                        let cov = cmd.fill.a * edge_cov;
                        src = vec4<f32>(premul.rgb * cmd.fill.rgb * cov, premul.a * cov);
                    }
                } else if (kind == 3u) {
                    let half_size = cmd.rect.zw * 0.5;
                    let center = cmd.rect.xy + half_size;
                    let d = length(q_px - center) - min(half_size.x, half_size.y);
                    let alpha = clamp(0.5 - d, 0.0, 1.0);
                    if (alpha > 0.0) {
                        let border_px = cmd.p1;
                        var col = cmd.fill;
                        if (border_px > 0.0) {
                            let interior = clamp(-d - border_px + 0.5, 0.0, 1.0);
                            col = mix(cmd.extra, cmd.fill, interior);
                        }
                        let a = col.a * alpha;
                        src = vec4<f32>(col.rgb * a, a);
                    }
                } else if (kind == 4u) {
                    // Analytical soft rounded-box shadow or glow (upright or rotated).
                    // rect = tight AABB, extra = (half_w_px, half_h_px, radius_px, angle_rad), p0 = blur_px.
                    let center = cmd.rect.xy + cmd.rect.zw * 0.5;
                    let rel = q_px - center;
                    let cs = wg_rot_cs[j];
                    let local = vec2<f32>(rel.x * cs.x + rel.y * cs.y, -rel.x * cs.y + rel.y * cs.x);
                    let d = sd_rounded_box(local, cmd.extra.xy, cmd.extra.z);
                    let blur = max(cmd.p0, 1.0);
                    let alpha = 1.0 - smoothstep(-blur * 0.35, blur, d);
                    let a = cmd.fill.a * alpha;
                    src = vec4<f32>(cmd.fill.rgb * a, a);
                } else if (kind == 5u) {
                    let local = q_px - cmd.rect.xy;
                    if (local.x >= 0.0 && local.y >= 0.0 && local.x < cmd.rect.z && local.y < cmd.rect.w) {
                        let dst_size = max(cmd.rect.zw, vec2<f32>(1.0));
                        let in_uv = clamp(local / dst_size, vec2<f32>(0.0), vec2<f32>(1.0));
                        let atlas_dims = vec2<f32>(textureDimensions(image_atlas));
                        let texel = 0.5 / atlas_dims;
                        let lo = cmd.extra.xy + texel;
                        let hi = cmd.extra.xy + cmd.extra.zw - texel;
                        let uv = clamp(cmd.extra.xy + in_uv * cmd.extra.zw, lo, hi);
                        let texels_per_px = (cmd.extra.zw * atlas_dims) / dst_size;
                        let downscale = max(texels_per_px.x, texels_per_px.y);
                        let img_layer = i32(cmd.p0 + 0.5);
                        if (downscale > 2.2) {
                            // 3x3 bilinear tent-weighted filter (covers up to 6x6 source texels cleanly).
                            let step_uv = cmd.extra.zw / dst_size;
                            var pm = vec4<f32>(0.0);
                            var w_sum = 0.0;
                            for (var iy = -1; iy <= 1; iy = iy + 1) {
                                let wy = select(1.0, 1.5, iy == 0);
                                let oy = f32(iy) * 0.33 * step_uv.y;
                                for (var ix = -1; ix <= 1; ix = ix + 1) {
                                    let w = wy * select(1.0, 1.5, ix == 0);
                                    let ox = f32(ix) * 0.33 * step_uv.x;
                                    let s = textureSampleLevel(
                                        image_atlas,
                                        image_sampler,
                                        clamp(uv + vec2<f32>(ox, oy), lo, hi),
                                        img_layer,
                                        0.0,
                                    );
                                    pm += vec4<f32>(s.rgb * s.a, s.a) * w;
                                    w_sum += w;
                                }
                            }
                            pm = pm / w_sum;
                            src = vec4<f32>(pm.rgb * cmd.fill.rgb * cmd.fill.a, pm.a * cmd.fill.a);
                        } else if (downscale > 1.35) {
                            // 2x2 rotated-grid supersample for crisp downscaling of atlas art.
                            let step_uv = cmd.extra.zw / dst_size;
                            let s0 = textureSampleLevel(image_atlas, image_sampler, clamp(uv + vec2<f32>(-0.25, -0.15) * step_uv, lo, hi), img_layer, 0.0);
                            let s1 = textureSampleLevel(image_atlas, image_sampler, clamp(uv + vec2<f32>( 0.15, -0.25) * step_uv, lo, hi), img_layer, 0.0);
                            let s2 = textureSampleLevel(image_atlas, image_sampler, clamp(uv + vec2<f32>( 0.25,  0.15) * step_uv, lo, hi), img_layer, 0.0);
                            let s3 = textureSampleLevel(image_atlas, image_sampler, clamp(uv + vec2<f32>(-0.15,  0.25) * step_uv, lo, hi), img_layer, 0.0);
                            let pm = (vec4<f32>(s0.rgb * s0.a, s0.a)
                                + vec4<f32>(s1.rgb * s1.a, s1.a)
                                + vec4<f32>(s2.rgb * s2.a, s2.a)
                                + vec4<f32>(s3.rgb * s3.a, s3.a)) * 0.25;
                            src = vec4<f32>(pm.rgb * cmd.fill.rgb * cmd.fill.a, pm.a * cmd.fill.a);
                        } else {
                            let tex = textureSampleLevel(image_atlas, image_sampler, uv, img_layer, 0.0) * cmd.fill;
                            src = vec4<f32>(tex.rgb * tex.a, tex.a);
                        }
                    }
                } else if (kind == 6u) {
                    // Analytical pennant (p0 > 0: rect body ratio) or heater shield (p0 <= 0).
                    let w = cmd.rect.z;
                    let h = cmd.rect.w;
                    let hw = w * 0.5;
                    let local = q_px - cmd.rect.xy;
                    let q = vec2<f32>(abs(local.x - hw), local.y);
                    var d: f32;
                    var border_d: f32;
                    if (cmd.p0 > 0.0) {
                        let rect_h = h * cmd.p0;
                        let v0 = vec2<f32>(0.0, 0.0);
                        let v1 = vec2<f32>(hw, 0.0);
                        let v2 = vec2<f32>(hw, rect_h);
                        let v3 = vec2<f32>(0.0, h);
                        let outside = max(
                            half_plane(q, v0, v1),
                            max(half_plane(q, v1, v2), half_plane(q, v2, v3)),
                        );
                        let s_top = sd_segment(q, v0, v1);
                        let s_side = sd_segment(q, v1, v2);
                        let s_slant = sd_segment(q, v2, v3);
                        let dist = min(s_top, min(s_side, s_slant));
                        d = select(-dist, dist, outside > 0.0);
                        border_d = min(s_side, s_slant);
                    } else {
                        let v0 = vec2<f32>(0.0, 0.0);
                        let v1 = vec2<f32>(hw, 0.0);
                        let v2 = vec2<f32>(hw, 0.45 * h);
                        let v3 = vec2<f32>(0.68 * hw, 0.76 * h);
                        let v4 = vec2<f32>(0.0, h);
                        let outside = max(
                            max(half_plane(q, v0, v1), half_plane(q, v1, v2)),
                            max(half_plane(q, v2, v3), half_plane(q, v3, v4)),
                        );
                        let dist = min(
                            min(sd_segment(q, v0, v1), sd_segment(q, v1, v2)),
                            min(sd_segment(q, v2, v3), sd_segment(q, v3, v4)),
                        );
                        d = select(-dist, dist, outside > 0.0);
                        border_d = -d;
                    }
                    let alpha = clamp(0.5 - d, 0.0, 1.0);
                    if (alpha > 0.0) {
                        let border_px = cmd.p1;
                        let interior = clamp(border_d - border_px + 0.5, 0.0, 1.0);
                        let col = mix(cmd.extra, cmd.fill, interior);
                        let a = col.a * alpha;
                        src = vec4<f32>(col.rgb * a, a);
                    }
                } else if (kind == 7u) {
                    // Rotated stroked rounded rectangle.
                    // rect = tight AABB, extra = (half_w_px, half_h_px, radius_px, angle_rad),
                    // p1 = border_px, aux_rgba = packed sRGB RGBA8 border color.
                    let center = cmd.rect.xy + cmd.rect.zw * 0.5;
                    let rel = q_px - center;
                    let cs = wg_rot_cs[j];
                    let local = vec2<f32>(rel.x * cs.x + rel.y * cs.y, -rel.x * cs.y + rel.y * cs.x);
                    let d = sd_rounded_box(local, cmd.extra.xy, cmd.extra.z);
                    let alpha = clamp(0.5 - d, 0.0, 1.0);
                    if (alpha > 0.0) {
                        let border_px = cmd.p1;
                        let fill_pm = vec4<f32>(cmd.fill.rgb * cmd.fill.a, cmd.fill.a);
                        var pm = fill_pm;
                        if (border_px > 0.0) {
                            let interior = clamp(-d - border_px + 0.5, 0.0, 1.0);
                            let edge_col = unpack_srgb_rgba8(cmd.aux_rgba);
                            let edge_pm = vec4<f32>(edge_col.rgb * edge_col.a, edge_col.a);
                            pm = mix(edge_pm, fill_pm, interior);
                        }
                        src = pm * alpha;
                    }
                } else if (kind == 8u) {
                    // Analytical stroked symmetric chevron arrowhead SDF.
                    // rect = tight AABB, extra = (half_w_px, half_h_px, stroke_px, angle_rad),
                    // aux_rgba = packed sRGB RGBA8 border color.
                    let center = cmd.rect.xy + cmd.rect.zw * 0.5;
                    let rel = q_px - center;
                    let cs = wg_rot_cs[j];
                    let local = vec2<f32>(rel.x * cs.x + rel.y * cs.y, -rel.x * cs.y + rel.y * cs.x);
                    let q = vec2<f32>(local.x, abs(local.y));
                    let hw = cmd.extra.x;
                    let hh = cmd.extra.y;
                    let v_tip = vec2<f32>(hw * 0.92, 0.0);
                    let v_wing = vec2<f32>(-hw * 0.92, hh * 0.92);
                    let v_notch = vec2<f32>(-hw * 0.28, 0.0);
                    let ab = v_wing - v_tip;
                    let bc = v_notch - v_wing;
                    let qa = q - v_tip;
                    let qb = q - v_wing;
                    let inside = (ab.x * qa.y - ab.y * qa.x >= 0.0) && (bc.x * qb.y - bc.y * qb.x >= 0.0);
                    let dist = min(sd_segment(q, v_tip, v_wing), sd_segment(q, v_wing, v_notch));
                    let d = select(dist, -dist, inside);
                    let alpha = clamp(0.5 - d, 0.0, 1.0);
                    if (alpha > 0.0) {
                        let stroke_px = cmd.extra.z;
                        let fill_pm = vec4<f32>(cmd.fill.rgb * cmd.fill.a, cmd.fill.a);
                        var pm = fill_pm;
                        if (stroke_px > 0.0) {
                            let interior = clamp(-d - stroke_px + 0.5, 0.0, 1.0);
                            let edge_col = unpack_srgb_rgba8(cmd.aux_rgba);
                            let edge_pm = vec4<f32>(edge_col.rgb * edge_col.a, edge_col.a);
                            pm = mix(edge_pm, fill_pm, interior);
                        }
                        src = pm * alpha;
                    }
                } else if (kind == 9u) {
                    // Radial edge vignette over `cmd.rect`: clear inside `p0`, full `cmd.fill` at `p1`.
                    let size = max(cmd.rect.zw, vec2<f32>(1.0));
                    let uv = (q_px - cmd.rect.xy) / size * 2.0 - vec2<f32>(1.0);
                    let d = length(uv) * 0.70710678;
                    let span = max(cmd.p1 - cmd.p0, 1e-4);
                    let t = clamp((d - cmd.p0) / span, 0.0, 1.0);
                    let falloff = t * t * (3.0 - 2.0 * t);
                    let a = cmd.fill.a * falloff;
                    if (a > 0.0) {
                        src = vec4<f32>(cmd.fill.rgb * a, a);
                    }
                }

                src = src * clip_cov;
                acc = acc + (1.0 - acc.a) * src;
                if (acc.a >= 0.996) {
                    break;
                }
            }
        }
        if (in_bounds && acc.a < 0.996) {
            atomicStore(&wg_any_active, 1u);
        }
        workgroupBarrier();
        if (local_idx == 0u) {
            wg_keep_going = atomicLoad(&wg_any_active);
        }
        if (workgroupUniformLoad(&wg_keep_going) == 0u) {
            break;
        }
    }

    if (in_bounds) {
        if ((screen.debug_flags & 1u) != 0u) {
            let border = local_id.x == 0u || local_id.y == 0u;
            if (cmd_count > 0u || border) {
                let heat = clamp(f32(cmd_count) / 20.0, 0.0, 1.0);
                let parity = (screen.debug_flags >> 1u) & 3u;
                let base_col = mix(vec3<f32>(0.08, 0.72, 0.22), vec3<f32>(0.92, 0.18, 0.06), heat);
                let tint_col = select(base_col, vec3<f32>(0.22, 0.62, 0.95), parity == 1u && border);
                let overlay_a = select(select(0.14, 0.55, border), 0.18, cmd_count == 0u);
                acc = vec4<f32>(
                    tint_col * overlay_a + acc.rgb * (1.0 - overlay_a),
                    overlay_a + acc.a * (1.0 - overlay_a),
                );
            }
        }
        let straight = select(vec3<f32>(0.0), acc.rgb / max(acc.a, 1e-5), acc.a > 1e-5);
        let c = clamp(straight, vec3<f32>(0.0), vec3<f32>(1.0));
        let srgb = vec3<f32>(
            select(1.055 * pow(c.r, 1.0 / 2.4) - 0.055, c.r * 12.92, c.r <= 0.0031308),
            select(1.055 * pow(c.g, 1.0 / 2.4) - 0.055, c.g * 12.92, c.g <= 0.0031308),
            select(1.055 * pow(c.b, 1.0 / 2.4) - 0.055, c.b * 12.92, c.b <= 0.0031308),
        );
        // Match the >= 0.996 opaque early-exit and CPU occlusion threshold so opaque UI never
        // quantizes to 254/255 and leaks ~5% sRGB brightness from the scene behind it.
        let out_a = select(clamp(acc.a, 0.0, 1.0), 1.0, acc.a >= 0.996);
        textureStore(out_cache, vec2<i32>(i32(px), i32(py)), vec4<f32>(srgb, out_a));
    }
}
