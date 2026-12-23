use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

use ab_glyph::{Font, FontArc, GlyphId, OutlineCurve, Point, PxScale, ScaleFont};
use bytemuck::{Pod, Zeroable};

use crate::color::{Color, linear_to_srgb_u8, srgb_u8_to_linear};
use crate::tiler::{GpuCommand, KIND_GLYPH, pack_cmd_flags};

pub const DEFAULT_ICON_ATLAS_W: u32 = 256;
pub const DEFAULT_ICON_ATLAS_H: u32 = 128;
pub const DEFAULT_THUMBNAIL_MAX_PX: u32 = 24;

const MAX_MISSING_GLYPH_DIAGNOSTICS: usize = 256;
const MAX_TEXT_CACHE_ENTRIES: usize = 2048;

/// Handle to a font face registered in [`GlyphAtlas`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FontId(pub u16);

/// Configurable drop shadow emitted behind text glyphs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextShadow {
    /// Logical `(dx, dy)` offset before multiplying by the active pixel scale.
    pub offset_px: [f32; 2],
    /// Linear RGBA shadow color. Alpha is multiplied by the foreground text's alpha.
    pub color: Color,
}

impl TextShadow {
    pub const fn new(dx: f32, dy: f32, color: Color) -> Self {
        Self {
            offset_px: [dx, dy],
            color,
        }
    }

    pub const fn scaled(self, scale: f32) -> Self {
        Self {
            offset_px: [self.offset_px[0] * scale, self.offset_px[1] * scale],
            color: self.color,
        }
    }
}

/// Horizontal alignment for [`GlyphAtlas::emit_text`] relative to `origin_x_px`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

/// Options for emitting a single line of GPU Bezier text via [`GlyphAtlas::emit_text`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextEmitOptions {
    pub font_id: FontId,
    pub origin_x_px: f32,
    pub origin_y_px: f32,
    pub size_px: f32,
    pub color: Color,
    pub align: TextAlign,
    pub clip_index: u16,
    pub shadow: Option<TextShadow>,
}

impl TextEmitOptions {
    #[inline]
    pub fn new(
        font_id: FontId,
        origin_px: [f32; 2],
        size_px: f32,
        color: impl Into<Color>,
    ) -> Self {
        Self {
            font_id,
            origin_x_px: origin_px[0],
            origin_y_px: origin_px[1],
            size_px,
            color: color.into(),
            align: TextAlign::Left,
            clip_index: 0,
            shadow: None,
        }
    }

    #[inline]
    pub const fn with_align(mut self, align: TextAlign) -> Self {
        self.align = align;
        self
    }

    #[inline]
    pub const fn with_clip(mut self, clip_index: u16) -> Self {
        self.clip_index = clip_index;
        self
    }

    #[inline]
    pub const fn with_shadow(mut self, shadow: TextShadow) -> Self {
        self.shadow = Some(shadow);
        self
    }
}

/// One quadratic Bezier curve in normalized Y-down `[0, 1] x [0, 1]` glyph-box coordinates.
/// Packed as 32 bytes (`p01 = (p0.x, p0.y, p1.x, p1.y)`, `p2 = (p2.x, p2.y, 0, 0)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuGlyphCurve {
    pub p01: [f32; 4],
    pub p2_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuGlyphCurve>() == 32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GlyphKey {
    font: FontId,
    glyph: GlyphId,
}

#[derive(Clone, Copy, Debug)]
pub struct WrappedLine {
    pub start: usize,
    pub end: usize,
    pub width_px: f32,
}

#[derive(Clone, Copy, Debug)]
struct CurveGlyph {
    curve_offset: u32,
    curve_count: u32,
    /// Unscaled font-unit bounding box (`x_min`, `y_min`, `x_max`, `y_max`, with +Y up).
    x_min: f32,
    y_max: f32,
    width: f32,
    height: f32,
}

#[derive(Clone, Copy, Debug)]
struct FontMetrics {
    /// Multiplier converting CSS/optical `size_px` to `ab_glyph::PxScale` (which scales
    /// `hhea.ascent - hhea.descent` rather than `units_per_em`).
    px_scale_mult: f32,
    /// Cap height (`'H'`) as a fraction of requested `size_px`, for optical vertical centering.
    cap_ratio: f32,
}

impl FontMetrics {
    fn from_font(font: &FontArc) -> Self {
        const REF_SPAN_PER_EM: f32 = 1.12;
        let upm = font.units_per_em().unwrap_or(1000.0).max(1.0);
        let span = font.height_unscaled().max(1.0);
        let px_scale_mult = (span / upm) / REF_SPAN_PER_EM;
        let cap_units = font
            .outline(font.glyph_id('H'))
            .map(|o| (o.bounds.min.y - o.bounds.max.y).abs())
            .filter(|&h| h > 1.0)
            .unwrap_or(0.68 * upm);
        let cap_ratio = (cap_units / upm) / REF_SPAN_PER_EM;
        Self {
            px_scale_mult,
            cap_ratio,
        }
    }
}

/// Resolution-independent GPU vector font store (Slug-style quadratic Bezier outlines) with
/// per-face fallback chains and missing-glyph diagnostics.
///
/// Pre-extracts printable ASCII outlines when each font is registered, eliminating runtime CPU
/// glyph rasterization and resize texture uploads completely.
pub struct GlyphAtlas {
    fonts: Vec<FontArc>,
    metrics: Vec<FontMetrics>,
    fallbacks: Vec<Vec<FontId>>,
    curves: Vec<GpuGlyphCurve>,
    cache: HashMap<GlyphKey, CurveGlyph>,
    missing_glyphs: Vec<(FontId, char)>,
    version: u64,
    uploaded_version: u64,
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphAtlas {
    pub fn new() -> Self {
        Self {
            fonts: Vec::new(),
            metrics: Vec::new(),
            fallbacks: Vec::new(),
            curves: Vec::with_capacity(6144),
            cache: HashMap::with_capacity(384),
            missing_glyphs: Vec::new(),
            version: 0,
            uploaded_version: 0,
        }
    }

    /// Registers a TTF/OTF font face, pre-extracts printable ASCII outlines, and returns its ID.
    pub fn add_font(&mut self, ttf_bytes: &[u8]) -> Result<FontId, String> {
        let font =
            FontArc::try_from_vec(ttf_bytes.to_vec()).map_err(|e| format!("bad font data: {e}"))?;
        let metrics = FontMetrics::from_font(&font);
        let id =
            FontId(u16::try_from(self.fonts.len()).map_err(|_| "font registry exceeded u16::MAX")?);
        self.fonts.push(font);
        self.metrics.push(metrics);
        self.fallbacks.push(Vec::new());
        for code in 0x21u8..=0x7Eu8 {
            let glyph = self.fonts[usize::from(id.0)].glyph_id(code as char);
            if glyph != GlyphId(0) {
                self.ensure_glyph(id, glyph);
            }
        }
        Ok(id)
    }

    /// Appends `fallback` to the glyph fallback chain for `primary`.
    pub fn add_fallback(&mut self, primary: FontId, fallback: FontId) {
        let p = usize::from(primary.0);
        let f = usize::from(fallback.0);
        if primary == fallback || p >= self.fonts.len() || f >= self.fonts.len() {
            return;
        }
        let chain = &mut self.fallbacks[p];
        if !chain.contains(&fallback) {
            chain.push(fallback);
        }
    }

    pub fn font_count(&self) -> usize {
        self.fonts.len()
    }

    /// Deduplicated `(requested_font, char)` pairs that had no glyph in the primary face or any
    /// configured fallback face during emission.
    pub fn missing_glyphs(&self) -> &[(FontId, char)] {
        &self.missing_glyphs
    }

    pub fn clear_missing_glyphs(&mut self) {
        self.missing_glyphs.clear();
    }

    #[inline]
    fn px_scale(&self, font: FontId, size_px: f32) -> PxScale {
        PxScale::from(size_px * self.metrics[usize::from(font.0)].px_scale_mult)
    }

    #[inline]
    fn resolve_glyph(&self, primary: FontId, ch: char) -> Option<(FontId, GlyphId)> {
        let p_idx = usize::from(primary.0);
        let id = self.fonts[p_idx].glyph_id(ch);
        if id != GlyphId(0) {
            return Some((primary, id));
        }
        for &fb in &self.fallbacks[p_idx] {
            let fb_id = self.fonts[usize::from(fb.0)].glyph_id(ch);
            if fb_id != GlyphId(0) {
                return Some((fb, fb_id));
            }
        }
        None
    }

    fn record_missing(&mut self, font: FontId, ch: char) {
        if self.missing_glyphs.len() < MAX_MISSING_GLYPH_DIAGNOSTICS
            && !self.missing_glyphs.contains(&(font, ch))
        {
            self.missing_glyphs.push((font, ch));
        }
    }

    pub fn has_pending_upload(&self) -> bool {
        self.version != self.uploaded_version
    }

    pub fn take_curve_upload(&mut self) -> Option<(u64, Vec<GpuGlyphCurve>)> {
        if self.version == self.uploaded_version {
            return None;
        }
        self.uploaded_version = self.version;
        Some((self.version, self.curves.clone()))
    }

    pub fn curve_count(&self) -> usize {
        self.curves.len()
    }

    pub fn line_height(&self, _font: FontId, size_px: f32) -> f32 {
        (size_px * 1.08).max(4.0)
    }

    #[inline]
    fn advance_char(
        &self,
        primary: FontId,
        ch: char,
        size_px: f32,
        prev: &mut Option<(FontId, GlyphId)>,
    ) -> f32 {
        let (font_id, id) = self
            .resolve_glyph(primary, ch)
            .unwrap_or((primary, GlyphId(0)));
        let f = &self.fonts[usize::from(font_id.0)];
        let scaled = f.as_scaled(self.px_scale(font_id, size_px));
        let mut w = 0.0f32;
        if let Some((pf, pid)) = *prev
            && pf == font_id
        {
            w += scaled.kern(pid, id);
        }
        w += scaled.h_advance(id);
        *prev = Some((font_id, id));
        w
    }

    pub fn measure_width(&self, font: FontId, text: &str, size_px: f32) -> f32 {
        let mut x = 0.0f32;
        let mut prev: Option<(FontId, GlyphId)> = None;
        for ch in text.chars() {
            x += self.advance_char(font, ch, size_px, &mut prev);
        }
        x
    }

    /// Wraps `text` into byte-range lines inside `out` with zero heap allocations.
    ///
    /// Returns the maximum line width in pixels across all wrapped lines.
    pub fn wrap_line_ranges(
        &self,
        font: FontId,
        text: &str,
        size_px: f32,
        max_width_px: Option<f32>,
        out: &mut Vec<WrappedLine>,
    ) -> f32 {
        out.clear();
        let measure_span = |slice: &str, prev: &mut Option<(FontId, GlyphId)>| -> f32 {
            let mut w = 0.0f32;
            for ch in slice.chars() {
                w += self.advance_char(font, ch, size_px, prev);
            }
            w
        };

        let mut max_w = 0.0f32;
        let bytes = text.as_bytes();
        let mut para_start = 0usize;
        loop {
            let para_end = bytes[para_start..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(bytes.len(), |rel| para_start + rel);
            let para = &text[para_start..para_end];

            match max_width_px {
                None => {
                    let mut prev = None;
                    let w = measure_span(para, &mut prev);
                    max_w = max_w.max(w);
                    out.push(WrappedLine {
                        start: para_start,
                        end: para_end,
                        width_px: w,
                    });
                }
                Some(limit) => {
                    if para.is_empty() {
                        out.push(WrappedLine {
                            start: para_start,
                            end: para_start,
                            width_px: 0.0,
                        });
                    } else {
                        let mut line_start = 0usize;
                        let mut line_end = 0usize;
                        let mut line_w = 0.0f32;
                        let mut line_last: Option<(FontId, GlyphId)> = None;
                        let mut has_line = false;

                        let mut idx = para_start;
                        while idx < para_end {
                            while idx < para_end {
                                let ch = text[idx..para_end].chars().next().unwrap();
                                if ch.is_whitespace() {
                                    idx += ch.len_utf8();
                                } else {
                                    break;
                                }
                            }
                            if idx >= para_end {
                                break;
                            }
                            let word_start = idx;
                            while idx < para_end {
                                let ch = text[idx..para_end].chars().next().unwrap();
                                if ch.is_whitespace() {
                                    break;
                                }
                                idx += ch.len_utf8();
                            }
                            let word_end = idx;

                            if !has_line {
                                let mut prev = None;
                                let w = measure_span(&text[word_start..word_end], &mut prev);
                                line_start = word_start;
                                line_end = word_end;
                                line_w = w;
                                line_last = prev;
                                has_line = true;
                            } else {
                                let mut trial_prev = line_last;
                                let add_w =
                                    measure_span(&text[line_end..word_end], &mut trial_prev);
                                if line_w + add_w > limit {
                                    max_w = max_w.max(line_w);
                                    out.push(WrappedLine {
                                        start: line_start,
                                        end: line_end,
                                        width_px: line_w,
                                    });
                                    let mut fresh_prev = None;
                                    let w =
                                        measure_span(&text[word_start..word_end], &mut fresh_prev);
                                    line_start = word_start;
                                    line_end = word_end;
                                    line_w = w;
                                    line_last = fresh_prev;
                                } else {
                                    line_end = word_end;
                                    line_w += add_w;
                                    line_last = trial_prev;
                                }
                            }
                        }

                        if has_line {
                            max_w = max_w.max(line_w);
                            out.push(WrappedLine {
                                start: line_start,
                                end: line_end,
                                width_px: line_w,
                            });
                        } else {
                            out.push(WrappedLine {
                                start: para_start,
                                end: para_start,
                                width_px: 0.0,
                            });
                        }
                    }
                }
            }

            if para_end == bytes.len() {
                break;
            }
            para_start = para_end + 1;
        }
        max_w
    }

    pub fn emit_text(
        &mut self,
        commands: &mut Vec<GpuCommand>,
        text: &str,
        options: TextEmitOptions,
    ) -> f32 {
        let size_px = options.size_px.max(4.0);
        let line_height_px = self.line_height(options.font_id, size_px);
        let primary_metrics = self.metrics[usize::from(options.font_id.0)];
        let baseline_y_px =
            options.origin_y_px + (line_height_px + size_px * primary_metrics.cap_ratio) * 0.5;
        let align_dx = match options.align {
            TextAlign::Left => 0.0,
            TextAlign::Center => -self.measure_width(options.font_id, text, size_px) * 0.5,
            TextAlign::Right => -self.measure_width(options.font_id, text, size_px),
        };
        let start_x_px = options.origin_x_px + align_dx;
        let mut pen_x_px = start_x_px;
        let mut prev_glyph: Option<(FontId, GlyphId)> = None;
        let flags = pack_cmd_flags(KIND_GLYPH, options.clip_index, 0, 0);
        let text_color = options.color.to_linear();
        let shadow_spec = options.shadow.and_then(|shadow| {
            let shadow_alpha = (options.color.alpha() * shadow.color.alpha()).clamp(0.0, 1.0);
            (shadow_alpha > 0.004).then_some((
                shadow.offset_px[0],
                shadow.offset_px[1],
                shadow.color.with_alpha(shadow_alpha).to_linear(),
            ))
        });

        for ch in text.chars() {
            let resolved = self.resolve_glyph(options.font_id, ch);
            let (resolved_font, glyph_id) = match resolved {
                Some(pair) => pair,
                None => {
                    if !ch.is_whitespace() {
                        self.record_missing(options.font_id, ch);
                    }
                    (options.font_id, GlyphId(0))
                }
            };
            let font_index = usize::from(resolved_font.0);
            let resolved_metrics = self.metrics[font_index];
            let scaled = self.fonts[font_index]
                .as_scaled(PxScale::from(size_px * resolved_metrics.px_scale_mult));
            if let Some((prev_font, prev_id)) = prev_glyph
                && prev_font == resolved_font
            {
                pen_x_px += scaled.kern(prev_id, glyph_id);
            }
            let advance_px = scaled.h_advance(glyph_id);
            let scale_x = scaled.h_scale_factor();
            let scale_y = scaled.v_scale_factor();
            if !ch.is_whitespace() && resolved.is_some() {
                let glyph = self.ensure_glyph(resolved_font, glyph_id);
                if glyph.curve_count > 0 {
                    let glyph_x_px = pen_x_px + glyph.x_min * scale_x;
                    let glyph_y_px = baseline_y_px - glyph.y_max * scale_y;
                    let glyph_w_px = glyph.width * scale_x;
                    let glyph_h_px = glyph.height * scale_y;
                    let extra = [
                        glyph.curve_offset as f32,
                        glyph.curve_count as f32,
                        glyph_w_px,
                        glyph_h_px,
                    ];
                    if let Some((shadow_dx_px, shadow_dy_px, shadow_color)) = shadow_spec {
                        commands.push(GpuCommand {
                            rect: [
                                glyph_x_px - 1.0 + shadow_dx_px,
                                glyph_y_px - 1.0 + shadow_dy_px,
                                glyph_w_px + 2.0,
                                glyph_h_px + 2.0,
                            ],
                            fill: shadow_color,
                            extra,
                            p0: 0.0,
                            p1: 0.0,
                            flags,
                            aux_rgba: 0,
                        });
                    }
                    // 1 px margin on all sides so anti-aliased edge pixels are never clipped.
                    commands.push(GpuCommand {
                        rect: [
                            glyph_x_px - 1.0,
                            glyph_y_px - 1.0,
                            glyph_w_px + 2.0,
                            glyph_h_px + 2.0,
                        ],
                        fill: text_color,
                        extra,
                        p0: 0.0,
                        p1: 0.0,
                        flags,
                        aux_rgba: 0,
                    });
                }
            }
            pen_x_px += advance_px;
            prev_glyph = Some((resolved_font, glyph_id));
        }
        pen_x_px - start_x_px
    }

    fn ensure_glyph(&mut self, font_id: FontId, glyph: GlyphId) -> CurveGlyph {
        let key = GlyphKey {
            font: font_id,
            glyph,
        };
        if let Some(&hit) = self.cache.get(&key) {
            return hit;
        }
        let empty = CurveGlyph {
            curve_offset: 0,
            curve_count: 0,
            x_min: 0.0,
            y_max: 0.0,
            width: 0.0,
            height: 0.0,
        };
        let Some(outline) = self.fonts[usize::from(font_id.0)].outline(glyph) else {
            self.cache.insert(key, empty);
            return empty;
        };
        // In ab_glyph::Outline, bounds.min = (x_min, y_max) and bounds.max = (x_max, y_min).
        let x_min = outline.bounds.min.x;
        let x_max = outline.bounds.max.x;
        let y_max = outline.bounds.min.y;
        let y_min = outline.bounds.max.y;
        let width = x_max - x_min;
        let height = y_max - y_min;
        if width <= 1e-4 || height <= 1e-4 || outline.curves.is_empty() {
            self.cache.insert(key, empty);
            return empty;
        }

        let raw_curves = glyph_extract_curves(&outline.curves, x_min, y_max, width, height);
        let offset = self.curves.len() as u32;
        self.curves.push(GpuGlyphCurve::zeroed());

        let horizontal_meta = glyph_pack_bands(&raw_curves, offset, true, &mut self.curves);
        let vertical_meta = glyph_pack_bands(&raw_curves, offset, false, &mut self.curves);

        self.curves[offset as usize] = GpuGlyphCurve {
            p01: horizontal_meta,
            p2_pad: vertical_meta,
        };
        let count = raw_curves.len() as u32;
        let entry = CurveGlyph {
            curve_offset: offset,
            curve_count: count,
            x_min,
            y_max,
            width,
            height,
        };
        self.cache.insert(key, entry);
        self.version += 1;
        entry
    }
}

fn glyph_make_quad(start: [f32; 2], control: [f32; 2], end: [f32; 2]) -> GpuGlyphCurve {
    let max_x = start[0].max(control[0]).max(end[0]);
    let max_y = start[1].max(control[1]).max(end[1]);
    GpuGlyphCurve {
        p01: [start[0], start[1], control[0], control[1]],
        p2_pad: [end[0], end[1], max_x, max_y],
    }
}

fn glyph_extract_curves(
    outline_curves: &[OutlineCurve],
    x_min: f32,
    y_max: f32,
    width: f32,
    height: f32,
) -> Vec<GpuGlyphCurve> {
    let normalize =
        |point: Point| -> [f32; 2] { [(point.x - x_min) / width, (y_max - point.y) / height] };
    let midpoint =
        |left: [f32; 2], right: [f32; 2]| [0.5 * (left[0] + right[0]), 0.5 * (left[1] + right[1])];
    let mut curves = Vec::with_capacity(outline_curves.len());
    for outline_curve in outline_curves {
        match *outline_curve {
            OutlineCurve::Line(p0, p1) => {
                let start = normalize(p0);
                let end = normalize(p1);
                curves.push(glyph_make_quad(start, midpoint(start, end), end));
            }
            OutlineCurve::Quad(p0, p1, p2) => {
                curves.push(glyph_make_quad(normalize(p0), normalize(p1), normalize(p2)));
            }
            OutlineCurve::Cubic(p0, p1, p2, p3) => {
                let p0_norm = normalize(p0);
                let p1_norm = normalize(p1);
                let p2_norm = normalize(p2);
                let p3_norm = normalize(p3);
                let mid_01 = midpoint(p0_norm, p1_norm);
                let mid_12 = midpoint(p1_norm, p2_norm);
                let mid_23 = midpoint(p2_norm, p3_norm);
                let mid_012 = midpoint(mid_01, mid_12);
                let mid_123 = midpoint(mid_12, mid_23);
                let split_point = midpoint(mid_012, mid_123);
                let ctrl_first = [
                    0.75 * (mid_01[0] + mid_012[0]) - 0.25 * (p0_norm[0] + split_point[0]),
                    0.75 * (mid_01[1] + mid_012[1]) - 0.25 * (p0_norm[1] + split_point[1]),
                ];
                let ctrl_second = [
                    0.75 * (mid_123[0] + mid_23[0]) - 0.25 * (split_point[0] + p3_norm[0]),
                    0.75 * (mid_123[1] + mid_23[1]) - 0.25 * (split_point[1] + p3_norm[1]),
                ];
                curves.push(glyph_make_quad(p0_norm, ctrl_first, split_point));
                curves.push(glyph_make_quad(split_point, ctrl_second, p3_norm));
            }
        }
    }
    curves
}

fn glyph_pack_bands(
    raw_curves: &[GpuGlyphCurve],
    header_offset: u32,
    horizontal: bool,
    out_curves: &mut Vec<GpuGlyphCurve>,
) -> [f32; 4] {
    let mut band_meta = [0.0f32; 4];
    let mut band_scratch: Vec<GpuGlyphCurve> = Vec::with_capacity(raw_curves.len());
    for (band_index, meta_slot) in band_meta.iter_mut().enumerate() {
        let band_lo = band_index as f32 * 0.25;
        let band_hi = (band_index + 1) as f32 * 0.25;
        band_scratch.clear();
        for &curve in raw_curves {
            let (axis_min, axis_max) = if horizontal {
                (
                    curve.p01[1].min(curve.p01[3]).min(curve.p2_pad[1]),
                    curve.p2_pad[3],
                )
            } else {
                (
                    curve.p01[0].min(curve.p01[2]).min(curve.p2_pad[0]),
                    curve.p2_pad[2],
                )
            };
            if axis_max > axis_min && axis_max >= band_lo && axis_min <= band_hi {
                band_scratch.push(curve);
            }
        }
        let sort_axis = if horizontal { 2 } else { 3 };
        band_scratch
            .sort_by(|left, right| right.p2_pad[sort_axis].total_cmp(&left.p2_pad[sort_axis]));
        let rel_offset = (out_curves.len() as u32 - header_offset) & 0xFFFF;
        let curve_count = (band_scratch.len() as u32).min(0x7F00);
        *meta_slot = f32::from_bits(rel_offset | (curve_count << 16));
        out_curves.extend_from_slice(&band_scratch[..curve_count as usize]);
    }
    band_meta
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TextWrapKey {
    font: FontId,
    size_px_q: u32,
    max_w_px_q: u32,
    len: u32,
    hash_lo: u64,
    hash_hi: u64,
}

#[derive(Clone, Copy, Debug)]
struct CachedWrapEntry {
    start: u32,
    count: u32,
    max_w_px: f32,
    last_gen: u64,
}

/// Single-frame touch-retained wrapped-text layout cache backed by a flat `WrappedLine` pool.
///
/// Entries touched during a frame stay alive with zero heap allocations on hit; untouched entries
/// are pruned and compacted at [`Self::end_frame`] without LRU bookkeeping overhead.
pub struct TextLayoutCache {
    entries: HashMap<TextWrapKey, CachedWrapEntry>,
    lines_pool: Vec<WrappedLine>,
    compact_scratch: Vec<WrappedLine>,
    frame_gen: u64,
    hits: u64,
    misses: u64,
}

impl Default for TextLayoutCache {
    fn default() -> Self {
        Self {
            entries: HashMap::with_capacity(128),
            lines_pool: Vec::with_capacity(256),
            compact_scratch: Vec::with_capacity(32),
            frame_gen: 0,
            hits: 0,
            misses: 0,
        }
    }
}

impl TextLayoutCache {
    pub fn begin_frame(&mut self) {
        self.frame_gen = self.frame_gen.wrapping_add(1);
    }

    pub fn end_frame(&mut self) {
        let frame_gen = self.frame_gen;
        let stale = self.entries.values().any(|e| e.last_gen != frame_gen);
        if !stale {
            return;
        }
        self.entries.retain(|_, e| e.last_gen == frame_gen);
        if self.entries.is_empty() {
            self.lines_pool.clear();
            return;
        }
        self.compact_scratch.clear();
        for entry in self.entries.values_mut() {
            let old_start = entry.start as usize;
            let old_end = old_start + entry.count as usize;
            let new_start = self.compact_scratch.len() as u32;
            self.compact_scratch
                .extend_from_slice(&self.lines_pool[old_start..old_end]);
            entry.start = new_start;
        }
        std::mem::swap(&mut self.lines_pool, &mut self.compact_scratch);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lines_pool.clear();
    }

    /// Returns `(hits, misses, cached_entry_count)`.
    pub fn stats(&self) -> (u64, u64, usize) {
        (self.hits, self.misses, self.entries.len())
    }

    pub fn wrap_cached<'a>(
        &'a mut self,
        glyphs: &GlyphAtlas,
        font: FontId,
        text: &str,
        size_px: f32,
        max_width_px: Option<f32>,
    ) -> (&'a [WrappedLine], f32) {
        let key = make_wrap_key(font, text, size_px, max_width_px);
        if let Some(entry) = self.entries.get_mut(&key) {
            let start = entry.start as usize;
            let end = start + entry.count as usize;
            if end <= self.lines_pool.len()
                && self.lines_pool[start..end].iter().all(|l| {
                    l.start <= l.end
                        && l.end <= text.len()
                        && text.is_char_boundary(l.start)
                        && text.is_char_boundary(l.end)
                })
            {
                entry.last_gen = self.frame_gen;
                self.hits += 1;
                return (&self.lines_pool[start..end], entry.max_w_px);
            }
        }

        if self.entries.len() >= MAX_TEXT_CACHE_ENTRIES {
            self.entries.clear();
            self.lines_pool.clear();
        }
        self.misses += 1;
        let max_w_px =
            glyphs.wrap_line_ranges(font, text, size_px, max_width_px, &mut self.compact_scratch);
        let start = self.lines_pool.len() as u32;
        let count = self.compact_scratch.len() as u32;
        self.lines_pool.extend_from_slice(&self.compact_scratch);
        self.entries.insert(
            key,
            CachedWrapEntry {
                start,
                count,
                max_w_px,
                last_gen: self.frame_gen,
            },
        );
        let s = start as usize;
        (&self.lines_pool[s..s + count as usize], max_w_px)
    }
}

fn make_wrap_key(font: FontId, text: &str, size_px: f32, max_width_px: Option<f32>) -> TextWrapKey {
    let size_px_q = (size_px.max(0.0) * 16.0).round() as u32;
    let max_w_px_q = match max_width_px {
        None => 0,
        Some(w) => ((w.max(0.0) * 16.0).round() as u32).max(1),
    };
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in text.as_bytes() {
        h0 ^= u64::from(b);
        h0 = h0.wrapping_mul(0x0100_0000_01b3);
        h1 = h1.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
    }
    TextWrapKey {
        font,
        size_px_q,
        max_w_px_q,
        len: text.len() as u32,
        hash_lo: h0,
        hash_hi: h1,
    }
}

/// Decoded RGBA8 sRGB texture payload ready for a one-time GPU upload.
#[derive(Clone, Debug)]
pub struct AtlasUpload {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Upload payload targeting a specific layer of the layered (`texture_2d_array`) image atlas.
#[derive(Clone, Debug)]
pub struct AtlasLayerUpload {
    pub layer: u32,
    pub total_layers: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Decodes a PNG byte slice into tightly packed 8-bit RGBA pixels `(width, height, rgba)`.
pub fn decode_png_rgba(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("decode png header: {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("decode png frame: {e}"))?;
    let rgba = decode_rgba(&buf[..info.buffer_size()], &info)?;
    Ok((info.width, info.height, rgba))
}

pub fn decode_rgba(buf: &[u8], info: &png::OutputInfo) -> Result<Vec<u8>, String> {
    let count = (info.width * info.height) as usize;
    let mut out = vec![0u8; count * 4];
    for i in 0..count {
        let dst = i * 4;
        match info.color_type {
            png::ColorType::Rgba => out[dst..dst + 4].copy_from_slice(&buf[dst..dst + 4]),
            png::ColorType::Rgb => {
                let src = i * 3;
                out[dst..dst + 3].copy_from_slice(&buf[src..src + 3]);
                out[dst + 3] = 255;
            }
            png::ColorType::GrayscaleAlpha => {
                let src = i * 2;
                let v = buf[src];
                out[dst] = v;
                out[dst + 1] = v;
                out[dst + 2] = v;
                out[dst + 3] = buf[src + 1];
            }
            png::ColorType::Grayscale => {
                let v = buf[i];
                out[dst] = v;
                out[dst + 1] = v;
                out[dst + 2] = v;
                out[dst + 3] = 255;
            }
            other => return Err(format!("unsupported png color type: {other:?}")),
        }
    }
    Ok(out)
}

/// Premultiplied linear-light box filter downsample for crisp sRGB RGBA thumbnails.
pub fn downsample_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (dst_w * dst_h * 4) as usize];
    for dy in 0..dst_h {
        let y0 = (dy * src_h) / dst_h;
        let y1 = (((dy + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
        for dx in 0..dst_w {
            let x0 = (dx * src_w) / dst_w;
            let x1 = (((dx + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);
            let mut r = 0.0_f32;
            let mut g = 0.0_f32;
            let mut b = 0.0_f32;
            let mut a = 0.0_f32;
            let mut n = 0.0_f32;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let i = ((sy * src_w + sx) * 4) as usize;
                    let sa = f32::from(src[i + 3]) / 255.0;
                    r += srgb_u8_to_linear(src[i]) * sa;
                    g += srgb_u8_to_linear(src[i + 1]) * sa;
                    b += srgb_u8_to_linear(src[i + 2]) * sa;
                    a += sa;
                    n += 1.0;
                }
            }
            let dst = ((dy * dst_w + dx) * 4) as usize;
            if a > 1e-5 && n > 0.0 {
                let avg_a = a / n;
                out[dst] = linear_to_srgb_u8(r / a);
                out[dst + 1] = linear_to_srgb_u8(g / a);
                out[dst + 2] = linear_to_srgb_u8(b / a);
                out[dst + 3] = (avg_a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IconRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct IconAtlasSpec {
    pub width: u32,
    pub height: u32,
    pub thumbnail_max_px: u32,
}

impl Default for IconAtlasSpec {
    fn default() -> Self {
        Self {
            width: DEFAULT_ICON_ATLAS_W,
            height: DEFAULT_ICON_ATLAS_H,
            thumbnail_max_px: DEFAULT_THUMBNAIL_MAX_PX,
        }
    }
}

/// Shelf-packed RGBA8 icon atlas supporting pixel-art nearest and smooth bilinear sampling.
pub struct IconAtlas<Id> {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    rects: HashMap<Id, IconRect>,
}

impl<Id: Copy + Eq + Hash + Debug> IconAtlas<Id> {
    pub fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            pixels: Vec::new(),
            rects: HashMap::new(),
        }
    }

    pub fn from_pngs(entries: &[(Id, &[u8])]) -> Result<Self, String> {
        Self::from_pngs_with_spec(entries, IconAtlasSpec::default())
    }

    pub fn from_pngs_with_spec(
        entries: &[(Id, &[u8])],
        spec: IconAtlasSpec,
    ) -> Result<Self, String> {
        let mut pixels = vec![0u8; (spec.width * spec.height * 4) as usize];
        let mut rects = HashMap::with_capacity(entries.len());
        let mut cx = 1u32;
        let mut cy = 1u32;
        let mut shelf_h = 0u32;

        for &(id, png_bytes) in entries {
            let (src_w, src_h, rgba) =
                decode_png_rgba(png_bytes).map_err(|e| format!("icon {id:?}: {e}"))?;
            let max_px = spec.thumbnail_max_px;
            let (rgba, w, h) = if src_w > max_px || src_h > max_px {
                let scale = (max_px as f32 / src_w as f32).min(max_px as f32 / src_h as f32);
                let tw = ((src_w as f32 * scale).round() as u32).clamp(1, max_px);
                let th = ((src_h as f32 * scale).round() as u32).clamp(1, max_px);
                (downsample_rgba(&rgba, src_w, src_h, tw, th), tw, th)
            } else {
                (rgba, src_w, src_h)
            };
            if cx + w + 1 >= spec.width {
                cx = 1;
                cy += shelf_h + 1;
                shelf_h = 0;
            }
            if cy + h + 1 >= spec.height {
                return Err(format!("icon atlas overflow packing {id:?}"));
            }
            for y in 0..h {
                for x in 0..w {
                    let src = ((y * w + x) * 4) as usize;
                    let dst = (((cy + y) * spec.width + (cx + x)) * 4) as usize;
                    pixels[dst..dst + 4].copy_from_slice(&rgba[src..src + 4]);
                }
            }
            rects.insert(id, IconRect { x: cx, y: cy, w, h });
            cx += w + 1;
            shelf_h = shelf_h.max(h);
        }

        Ok(Self {
            width: spec.width,
            height: spec.height,
            pixels,
            rects,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    pub fn take_upload(&mut self) -> Option<AtlasUpload> {
        if self.pixels.is_empty() || self.width == 0 || self.height == 0 {
            None
        } else {
            Some(AtlasUpload {
                width: self.width,
                height: self.height,
                pixels: std::mem::take(&mut self.pixels),
            })
        }
    }

    pub fn rect(&self, id: Id) -> Option<IconRect> {
        self.rects.get(&id).copied()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageAtlasSpec {
    pub cell_px: u32,
    pub pad_px: u32,
    pub cols: u32,
    pub rows: u32,
}

impl ImageAtlasSpec {
    pub const fn atlas_width(self) -> u32 {
        self.cell_px * self.cols
    }

    pub const fn atlas_height(self) -> u32 {
        self.cell_px * self.rows
    }
}

/// Grid-packed filtered RGBA8 image atlas (suitable for illustrations, portraits, or card art).
pub struct ImageAtlas<Id> {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    uvs: HashMap<Id, [f32; 4]>,
}

impl<Id: Copy + Eq + Hash + Debug> ImageAtlas<Id> {
    pub fn from_pngs(entries: &[(Id, &[u8])], spec: ImageAtlasSpec) -> Result<Self, String> {
        let max_slots = (spec.cols * spec.rows) as usize;
        if entries.len() > max_slots {
            return Err(format!(
                "image atlas overflow: {} entries > {max_slots} slots",
                entries.len()
            ));
        }
        let width = spec.atlas_width();
        let height = spec.atlas_height();
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        let mut uvs = HashMap::with_capacity(entries.len());
        let inner_max = spec.cell_px - spec.pad_px * 2;

        for (slot, &(id, png_bytes)) in entries.iter().enumerate() {
            let (src_w, src_h, rgba) =
                decode_png_rgba(png_bytes).map_err(|e| format!("image {id:?}: {e}"))?;
            let scale = (inner_max as f32 / src_w as f32)
                .min(inner_max as f32 / src_h as f32)
                .min(1.0);
            let tw = ((src_w as f32 * scale).round() as u32).clamp(1, inner_max);
            let th = ((src_h as f32 * scale).round() as u32).clamp(1, inner_max);
            let resized = if tw == src_w && th == src_h {
                rgba
            } else {
                downsample_rgba(&rgba, src_w, src_h, tw, th)
            };

            let col = (slot as u32) % spec.cols;
            let row = (slot as u32) / spec.cols;
            let ox = col * spec.cell_px + (spec.cell_px - tw) / 2;
            let oy = row * spec.cell_px + (spec.cell_px - th) / 2;
            for y in 0..th {
                for x in 0..tw {
                    let src = ((y * tw + x) * 4) as usize;
                    let dst = (((oy + y) * width + (ox + x)) * 4) as usize;
                    pixels[dst..dst + 4].copy_from_slice(&resized[src..src + 4]);
                }
            }
            uvs.insert(
                id,
                [
                    ox as f32 / width as f32,
                    oy as f32 / height as f32,
                    tw as f32 / width as f32,
                    th as f32 / height as f32,
                ],
            );
        }

        Ok(Self {
            width,
            height,
            pixels,
            uvs,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    pub fn take_upload(&mut self) -> Option<AtlasUpload> {
        if self.pixels.is_empty() || self.width == 0 || self.height == 0 {
            None
        } else {
            Some(AtlasUpload {
                width: self.width,
                height: self.height,
                pixels: std::mem::take(&mut self.pixels),
            })
        }
    }

    pub fn uv(&self, id: Id) -> Option<[f32; 4]> {
        self.uvs.get(&id).copied()
    }
}
