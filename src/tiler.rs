use bytemuck::{Pod, Zeroable};

use crate::atlas::IconRect;
use crate::color::{Color, pack_linear_as_srgb_rgba8};
use crate::layout::rotated_aabb;

pub const TILE_SIZE: u32 = 16;
pub const MAX_CLIP_RECTS: usize = 1023;
pub const MAX_XFORMS: usize = 1023;

pub const KIND_ROUNDED_RECT: u8 = 0;
pub const KIND_GLYPH: u8 = 1;
pub const KIND_ICON: u8 = 2;
pub const KIND_CIRCLE: u8 = 3;
pub const KIND_SOFT_SHADOW: u8 = 4;
pub const KIND_IMAGE: u8 = 5;
#[cfg(feature = "game-primitives")]
pub const KIND_BADGE_SHAPE: u8 = 6;
pub const KIND_ROTATED_RECT: u8 = 7;
#[cfg(feature = "game-primitives")]
pub const KIND_CHEVRON: u8 = 8;
pub const KIND_VIGNETTE: u8 = 9;

/// Enables subtle vertical surface shading, gentle side vignette, and top bevel on rounded rects.
#[cfg(feature = "game-primitives")]
pub const FLAG_SURFACE_SHADE: u32 = 1 << 24;

#[inline]
pub const fn pack_cmd_flags(kind: u8, clip_index: u16, xform_index: u16, extra_bits: u32) -> u32 {
    (kind as u32 & 0x0F)
        | ((clip_index as u32 & 0x3FF) << 4)
        | ((xform_index as u32 & 0x3FF) << 14)
        | (extra_bits & !0x00FF_FFFF)
}

#[inline]
pub const fn unpack_cmd_flags(flags: u32) -> (u8, usize, usize, u32) {
    let kind = (flags & 0x0F) as u8;
    let clip = ((flags >> 4) & 0x3FF) as usize;
    let xform = ((flags >> 14) & 0x3FF) as usize;
    let extra = flags & !0x00FF_FFFF;
    (kind, clip, xform, extra)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCommand {
    /// `(x, y, width, height)` in physical pixels.
    pub rect: [f32; 4],
    /// Linear RGBA fill / tint color.
    pub fill: [f32; 4],
    /// Border linear RGBA (shapes), glyph curve slice, icon atlas pixel rect, image UV rect, or
    /// rotated shape geometry `(half_w_px, half_h_px, radius_or_stroke_px, angle_rad)`.
    pub extra: [f32; 4],
    /// Scalar parameter 0 (`corner_radius_px`, `filter_mode`, `blur_px`, or `badge_ratio`).
    pub p0: f32,
    /// Scalar parameter 1 (`border_px`).
    pub p1: f32,
    /// Packed `u32`: `kind` (bits 0..4), `clip_index` (bits 4..14), `xform_index` (bits 14..24),
    /// and extra flags (`FLAG_*`, bits 24..32).
    pub flags: u32,
    /// Packed sRGB RGBA8 secondary color (`pack_linear_as_srgb_rgba8`) for rotated primitive borders.
    pub aux_rgba: u32,
}

const _: () = assert!(std::mem::size_of::<GpuCommand>() == 64);

impl GpuCommand {
    /// Creates an axis-aligned rounded rectangle command with zero radius and no border.
    #[inline]
    pub fn rounded_rect(rect_px: [f32; 4], fill: impl Into<Color>) -> Self {
        Self {
            rect: rect_px,
            fill: fill.into().to_linear(),
            extra: [0.0; 4],
            p0: 0.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_ROUNDED_RECT, 0, 0, 0),
            aux_rgba: 0,
        }
    }

    /// Creates a circle command inscribed in `rect_px`.
    #[inline]
    pub fn circle(rect_px: [f32; 4], fill: impl Into<Color>) -> Self {
        Self {
            rect: rect_px,
            fill: fill.into().to_linear(),
            extra: [0.0; 4],
            p0: 0.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_CIRCLE, 0, 0, 0),
            aux_rgba: 0,
        }
    }

    /// Creates a radial edge vignette over `rect_px` that stays clear inside `inner_radius`
    /// (`0.0..=1.0` from center to corner) and reaches full `color` at `outer_radius`.
    #[inline]
    pub fn vignette(
        rect_px: [f32; 4],
        color: impl Into<Color>,
        inner_radius: f32,
        outer_radius: f32,
    ) -> Self {
        Self {
            rect: rect_px,
            fill: color.into().to_linear(),
            extra: [0.0; 4],
            p0: inner_radius,
            p1: outer_radius,
            flags: pack_cmd_flags(KIND_VIGNETTE, 0, 0, 0),
            aux_rgba: 0,
        }
    }

    /// Creates an icon atlas quad command inside `rect_px`.
    #[inline]
    pub fn icon(
        rect_px: [f32; 4],
        atlas_rect: IconRect,
        tint: impl Into<Color>,
        pixel_art: bool,
    ) -> Self {
        Self {
            rect: rect_px,
            fill: tint.into().to_linear(),
            extra: [
                atlas_rect.x as f32,
                atlas_rect.y as f32,
                atlas_rect.w as f32,
                atlas_rect.h as f32,
            ],
            p0: if pixel_art { 0.0 } else { 1.0 },
            p1: 0.0,
            flags: pack_cmd_flags(KIND_ICON, 0, 0, 0),
            aux_rgba: 0,
        }
    }

    /// Creates a rotated rounded rectangle centered at `center_px` with half-extents
    /// `half_extents_px`, corner radius `radius_px`, and rotation `angle_rad`.
    #[inline]
    pub fn rotated_rect(
        center_px: [f32; 2],
        half_extents_px: [f32; 2],
        radius_px: f32,
        angle_rad: f32,
        fill: impl Into<Color>,
    ) -> Self {
        let [hw, hh] = half_extents_px;
        Self {
            rect: rotated_aabb(center_px, hw, hh, angle_rad, 2.0),
            fill: fill.into().to_linear(),
            extra: [hw, hh, radius_px, angle_rad],
            p0: 0.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_ROTATED_RECT, 0, 0, 0),
            aux_rgba: 0,
        }
    }

    /// Creates an analytical soft rounded-box shadow centered at `center_px`.
    #[inline]
    pub fn soft_shadow(
        center_px: [f32; 2],
        half_extents_px: [f32; 2],
        radius_px: f32,
        angle_rad: f32,
        blur_px: f32,
        color: impl Into<Color>,
    ) -> Self {
        let [hw, hh] = half_extents_px;
        Self {
            rect: rotated_aabb(center_px, hw, hh, angle_rad, blur_px + 2.0),
            fill: color.into().to_linear(),
            extra: [hw, hh, radius_px, angle_rad],
            p0: blur_px,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_SOFT_SHADOW, 0, 0, 0),
            aux_rgba: 0,
        }
    }

    /// Creates a rotated chevron arrowhead centered at `center_px`.
    #[cfg(feature = "game-primitives")]
    #[inline]
    pub fn chevron(
        center_px: [f32; 2],
        half_extents_px: [f32; 2],
        stroke_px: f32,
        angle_rad: f32,
        fill: impl Into<Color>,
    ) -> Self {
        let [hw, hh] = half_extents_px;
        Self {
            rect: rotated_aabb(center_px, hw, hh, angle_rad, 2.0),
            fill: fill.into().to_linear(),
            extra: [hw, hh, stroke_px, angle_rad],
            p0: 0.0,
            p1: 0.0,
            flags: pack_cmd_flags(KIND_CHEVRON, 0, 0, 0),
            aux_rgba: 0,
        }
    }

    /// Sets the corner radius in physical pixels (for [`KIND_ROUNDED_RECT`]).
    #[inline]
    pub const fn with_radius(mut self, radius_px: f32) -> Self {
        self.p0 = radius_px;
        self
    }

    /// Sets the border width in physical pixels and border color.
    ///
    /// For [`KIND_ROTATED_RECT`], packs the border color into `aux_rgba` so `extra` keeps the
    /// rotated box geometry intact.
    #[inline]
    pub fn with_border(mut self, border_px: f32, border_color: impl Into<Color>) -> Self {
        let color = border_color.into().to_linear();
        self.p1 = border_px;
        if self.kind() == KIND_ROTATED_RECT {
            self.aux_rgba = pack_linear_as_srgb_rgba8(color);
        } else {
            self.extra = color;
        }
        self
    }

    /// Packs a secondary outline/border color into `aux_rgba` (used by rotated primitives).
    #[inline]
    pub fn with_outline(mut self, color: impl Into<Color>) -> Self {
        self.aux_rgba = pack_linear_as_srgb_rgba8(color.into().to_linear());
        self
    }

    #[inline]
    pub const fn kind(&self) -> u8 {
        (self.flags & 0x0F) as u8
    }

    #[inline]
    pub const fn clip_index(&self) -> usize {
        ((self.flags >> 4) & 0x3FF) as usize
    }

    #[inline]
    pub const fn xform_index(&self) -> usize {
        ((self.flags >> 14) & 0x3FF) as usize
    }

    #[inline]
    pub const fn extra_flags(&self) -> u32 {
        self.flags & !0x00FF_FFFF
    }

    #[inline]
    pub const fn with_clip(mut self, clip_index: u16) -> Self {
        self.flags = (self.flags & !(0x3FF << 4)) | ((clip_index as u32 & 0x3FF) << 4);
        self
    }

    #[inline]
    pub const fn with_xform(mut self, xform_index: u16) -> Self {
        self.flags = (self.flags & !(0x3FF << 14)) | ((xform_index as u32 & 0x3FF) << 14);
        self
    }

    #[inline]
    pub fn translated(mut self, dx_px: f32, dy_px: f32) -> Self {
        self.rect[0] += dx_px;
        self.rect[1] += dy_px;
        self
    }

    /// Uniformly scales a local-origin command by `scale` and translates it by `(dx_px, dy_px)`,
    /// preserving fixed pixel AA pads on Bezier glyphs (`1 px`) and soft shadows (`2 px`).
    #[inline]
    pub fn transformed(mut self, scale: f32, dx_px: f32, dy_px: f32) -> Self {
        if (scale - 1.0).abs() <= 1e-6 {
            return self.translated(dx_px, dy_px);
        }
        match self.kind() {
            KIND_GLYPH => {
                let gx = (self.rect[0] + 1.0) * scale + dx_px;
                let gy = (self.rect[1] + 1.0) * scale + dy_px;
                let gw = self.extra[2] * scale;
                let gh = self.extra[3] * scale;
                self.rect = [gx - 1.0, gy - 1.0, gw + 2.0, gh + 2.0];
                self.extra[2] = gw;
                self.extra[3] = gh;
            }
            KIND_SOFT_SHADOW => {
                let cx = (self.rect[0] + self.rect[2] * 0.5) * scale + dx_px;
                let cy = (self.rect[1] + self.rect[3] * 0.5) * scale + dy_px;
                let hw = self.extra[0] * scale;
                let hh = self.extra[1] * scale;
                let radius = self.extra[2] * scale;
                let blur = self.p0 * scale;
                let pad = blur + 2.0;
                self.rect = [
                    cx - hw - pad,
                    cy - hh - pad,
                    (hw + pad) * 2.0,
                    (hh + pad) * 2.0,
                ];
                self.extra[0] = hw;
                self.extra[1] = hh;
                self.extra[2] = radius;
                self.p0 = blur;
            }
            KIND_ROUNDED_RECT => {
                self.rect = [
                    self.rect[0] * scale + dx_px,
                    self.rect[1] * scale + dy_px,
                    self.rect[2] * scale,
                    self.rect[3] * scale,
                ];
                self.p0 *= scale;
                self.p1 *= scale;
            }
            KIND_CIRCLE => {
                self.rect = [
                    self.rect[0] * scale + dx_px,
                    self.rect[1] * scale + dy_px,
                    self.rect[2] * scale,
                    self.rect[3] * scale,
                ];
                self.p1 *= scale;
            }
            #[cfg(feature = "game-primitives")]
            KIND_BADGE_SHAPE => {
                self.rect = [
                    self.rect[0] * scale + dx_px,
                    self.rect[1] * scale + dy_px,
                    self.rect[2] * scale,
                    self.rect[3] * scale,
                ];
                self.p1 *= scale;
            }
            KIND_ROTATED_RECT => {
                self.rect = [
                    self.rect[0] * scale + dx_px,
                    self.rect[1] * scale + dy_px,
                    self.rect[2] * scale,
                    self.rect[3] * scale,
                ];
                self.extra[0] *= scale;
                self.extra[1] *= scale;
                self.extra[2] *= scale;
                self.p1 *= scale;
            }
            #[cfg(feature = "game-primitives")]
            KIND_CHEVRON => {
                self.rect = [
                    self.rect[0] * scale + dx_px,
                    self.rect[1] * scale + dy_px,
                    self.rect[2] * scale,
                    self.rect[3] * scale,
                ];
                self.extra[0] *= scale;
                self.extra[1] *= scale;
                self.extra[2] *= scale;
                self.p1 *= scale;
            }
            // KIND_ICON, KIND_IMAGE, and any future textured quad keep atlas/UV `extra` intact.
            _ => {
                self.rect = [
                    self.rect[0] * scale + dx_px,
                    self.rect[1] * scale + dy_px,
                    self.rect[2] * scale,
                    self.rect[3] * scale,
                ];
            }
        }
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuTile {
    pub tile_x: u32,
    pub tile_y: u32,
    pub cmd_offset: u32,
    pub cmd_count: u32,
}

const _: () = assert!(std::mem::size_of::<GpuTile>() == 16);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileStats {
    pub total_tiles: u32,
    pub dirty_tiles: u32,
    pub command_count: u32,
    /// Tight physical-pixel bounding box `[x, y, width, height]` covering all dirty tiles, or
    /// `None` when no tiles changed. Suitable for scissored compositing or surface damage rects.
    pub dirty_bounds_px: Option<[u32; 4]>,
}

/// 16x16 tile binner and order-sensitive per-tile command hash cache.
///
/// Reuses all backing vectors across frames and emits command indices in front-to-back
/// order so both the CPU binner and GPU compute shader can early-exit on opaque coverage.
#[derive(Default)]
pub struct TileGrid {
    width_px: u32,
    height_px: u32,
    tiles_x: u32,
    tiles_y: u32,
    prev_hashes: Vec<u64>,
    curr_hashes: Vec<u64>,
    tile_counts: Vec<u32>,
    tile_occluded: Vec<u64>,
    tile_dirty: Vec<u64>,
    tile_offsets: Vec<u32>,
    tile_cursor: Vec<u32>,
    cmd_hashes: Vec<u64>,
    cmd_bounds: Vec<[u32; 4]>,
    dirty_tiles: Vec<GpuTile>,
    tile_cmd_indices: Vec<u32>,
    force_all_dirty: bool,
}

impl TileGrid {
    pub fn invalidate(&mut self) {
        self.force_all_dirty = true;
    }

    pub fn is_invalidated(&self) -> bool {
        self.force_all_dirty
    }

    pub fn total_tiles(&self) -> u32 {
        self.tiles_x * self.tiles_y
    }

    pub fn dirty_tiles(&self) -> &[GpuTile] {
        &self.dirty_tiles
    }

    pub fn tile_cmd_indices(&self) -> &[u32] {
        &self.tile_cmd_indices
    }

    /// Returns the tight physical-pixel bounding box `[x, y, width, height]` covering all dirty
    /// tiles, clamped to `(width_px, height_px)`, or `None` when no tiles are dirty.
    pub fn dirty_bounds_px(&self) -> Option<[u32; 4]> {
        if self.dirty_tiles.is_empty() {
            return None;
        }
        let mut min_tx = u32::MAX;
        let mut min_ty = u32::MAX;
        let mut max_tx = 0u32;
        let mut max_ty = 0u32;
        for tile in &self.dirty_tiles {
            min_tx = min_tx.min(tile.tile_x);
            min_ty = min_ty.min(tile.tile_y);
            max_tx = max_tx.max(tile.tile_x);
            max_ty = max_ty.max(tile.tile_y);
        }
        let x0 = min_tx * TILE_SIZE;
        let y0 = min_ty * TILE_SIZE;
        let x1 = ((max_tx + 1) * TILE_SIZE).min(self.width_px);
        let y1 = ((max_ty + 1) * TILE_SIZE).min(self.height_px);
        Some([x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)])
    }

    pub fn bin(
        &mut self,
        width_px: u32,
        height_px: u32,
        commands: &[GpuCommand],
        clip_rects: &[[f32; 4]],
        xforms: &[[f32; 4]],
    ) -> TileStats {
        let width_px = width_px.max(1);
        let height_px = height_px.max(1);
        let tiles_x = width_px.div_ceil(TILE_SIZE);
        let tiles_y = height_px.div_ceil(TILE_SIZE);
        let total = (tiles_x as usize) * (tiles_y as usize);

        let words = total.div_ceil(64);
        if self.width_px != width_px || self.height_px != height_px {
            self.width_px = width_px;
            self.height_px = height_px;
            self.tiles_x = tiles_x;
            self.tiles_y = tiles_y;
            self.prev_hashes.clear();
            self.prev_hashes.resize(total, 0);
            self.curr_hashes.resize(total, 0);
            self.tile_counts.resize(total, 0);
            self.tile_occluded.resize(words, 0);
            self.tile_dirty.resize(words, 0);
            self.tile_offsets.resize(total, 0);
            self.tile_cursor.resize(total, 0);
            self.force_all_dirty = true;
        }

        self.curr_hashes.fill(0);
        self.tile_counts.fill(0);
        self.tile_occluded.fill(0);
        self.tile_dirty.fill(0);
        self.cmd_hashes.clear();
        self.cmd_hashes.extend(
            commands
                .iter()
                .map(|c| hash_command_with_state(c, clip_rects, xforms)),
        );
        self.cmd_bounds.clear();
        self.cmd_bounds.resize(commands.len(), [u32::MAX; 4]);

        let max_tx = tiles_x.saturating_sub(1);
        let max_ty = tiles_y.saturating_sub(1);

        // Pass 1: iterate front-to-back to count overlapped commands per tile and accumulate
        // order-sensitive tile hashes, skipping 64-tile occluded words in one bitmask test.
        for (cmd_idx, cmd) in commands.iter().enumerate().rev() {
            let Some(rect) = clipped_rect(cmd, clip_rects, xforms) else {
                continue;
            };
            let Some((tx0, ty0, tx1, ty1)) = tile_bounds(rect, width_px, height_px, max_tx, max_ty)
            else {
                continue;
            };
            self.cmd_bounds[cmd_idx] = [tx0, ty0, tx1, ty1];
            let h = self.cmd_hashes[cmd_idx];
            let opaque_boxes = opaque_interior_boxes(cmd, rect);
            for ty in ty0..=ty1 {
                let row = (ty * tiles_x) as usize;
                let span_start = row + tx0 as usize;
                let span_end = row + tx1 as usize;
                let w0 = span_start >> 6;
                let w1 = span_end >> 6;
                for w in w0..=w1 {
                    let lo = if w == w0 { span_start & 63 } else { 0 };
                    let hi = if w == w1 { span_end & 63 } else { 63 };
                    let mut visible = word_bit_mask(lo, hi) & !self.tile_occluded[w];
                    if visible == 0 {
                        continue;
                    }
                    let word_base = w << 6;
                    while visible != 0 {
                        let bit = visible.trailing_zeros() as usize;
                        visible &= visible - 1;
                        let tile_idx = word_base | bit;
                        self.tile_counts[tile_idx] += 1;
                        self.curr_hashes[tile_idx] = mix_hash(self.curr_hashes[tile_idx], h);
                    }
                }
                if let Some((b0, b1)) = opaque_boxes {
                    let tile_y0 = (ty * TILE_SIZE) as f32;
                    let tile_y1 = tile_y0 + TILE_SIZE as f32;
                    if let Some((ox0, ox1)) = opaque_row_span(b0, b1, tile_y0, tile_y1, tx0, tx1) {
                        let os = row + ox0 as usize;
                        let oe = row + ox1 as usize;
                        let ow0 = os >> 6;
                        let ow1 = oe >> 6;
                        for (i, word) in self.tile_occluded[ow0..=ow1].iter_mut().enumerate() {
                            let lo = if i == 0 { os & 63 } else { 0 };
                            let hi = if ow0 + i == ow1 { oe & 63 } else { 63 };
                            *word |= word_bit_mask(lo, hi);
                        }
                    }
                }
            }
        }

        // Pass 2: select only tiles whose command hash changed (or all tiles on resize/invalidation).
        self.dirty_tiles.clear();
        let mut total_indices: u32 = 0;
        let force = self.force_all_dirty;
        self.force_all_dirty = false;

        for tile_idx in 0..total {
            let curr = self.curr_hashes[tile_idx];
            if force || curr != self.prev_hashes[tile_idx] {
                let count = self.tile_counts[tile_idx];
                self.prev_hashes[tile_idx] = curr;
                self.tile_offsets[tile_idx] = total_indices;
                self.tile_cursor[tile_idx] = 0;
                self.tile_dirty[tile_idx >> 6] |= 1_u64 << (tile_idx & 63);
                self.dirty_tiles.push(GpuTile {
                    tile_x: (tile_idx as u32) % tiles_x,
                    tile_y: (tile_idx as u32) / tiles_x,
                    cmd_offset: total_indices,
                    cmd_count: count,
                });
                total_indices += count;
            }
        }

        // Pass 3: scatter command indices into dirty tiles in front-to-back order,
        // skipping clean 64-tile words via `tile_dirty`.
        self.tile_cmd_indices.resize(total_indices as usize, 0);
        if total_indices > 0 {
            for cmd_idx in (0..commands.len()).rev() {
                let [tx0, ty0, tx1, ty1] = self.cmd_bounds[cmd_idx];
                if tx0 == u32::MAX {
                    continue;
                }
                for ty in ty0..=ty1 {
                    let row = (ty * tiles_x) as usize;
                    let span_start = row + tx0 as usize;
                    let span_end = row + tx1 as usize;
                    let w0 = span_start >> 6;
                    let w1 = span_end >> 6;
                    for w in w0..=w1 {
                        let lo = if w == w0 { span_start & 63 } else { 0 };
                        let hi = if w == w1 { span_end & 63 } else { 63 };
                        let mut dirty = word_bit_mask(lo, hi) & self.tile_dirty[w];
                        if dirty == 0 {
                            continue;
                        }
                        let word_base = w << 6;
                        while dirty != 0 {
                            let bit = dirty.trailing_zeros() as usize;
                            dirty &= dirty - 1;
                            let tile_idx = word_base | bit;
                            let cursor = self.tile_cursor[tile_idx];
                            if cursor < self.tile_counts[tile_idx] {
                                let base = self.tile_offsets[tile_idx];
                                self.tile_cmd_indices[(base + cursor) as usize] = cmd_idx as u32;
                                self.tile_cursor[tile_idx] = cursor + 1;
                            }
                        }
                    }
                }
            }
        }

        for tile in &self.dirty_tiles {
            debug_assert!(tile.tile_x < tiles_x && tile.tile_y < tiles_y);
            debug_assert!(
                (tile.cmd_offset as usize) + (tile.cmd_count as usize)
                    <= self.tile_cmd_indices.len()
            );
        }

        let dirty_bounds_px = self.dirty_bounds_px();

        TileStats {
            total_tiles: total as u32,
            dirty_tiles: self.dirty_tiles.len() as u32,
            command_count: commands.len() as u32,
            dirty_bounds_px,
        }
    }
}

#[inline]
fn word_bit_mask(start_bit: usize, end_bit_inclusive: usize) -> u64 {
    debug_assert!(start_bit <= end_bit_inclusive && end_bit_inclusive < 64);
    let len = end_bit_inclusive - start_bit + 1;
    let ones = if len == 64 {
        u64::MAX
    } else {
        (1_u64 << len) - 1
    };
    ones << start_bit
}

#[inline]
fn opaque_tx_span(
    b: [f32; 4],
    tile_y0: f32,
    tile_y1: f32,
    tx0: u32,
    tx1: u32,
) -> Option<(u32, u32)> {
    if b[2] <= b[0] || b[3] <= b[1] || tile_y0 < b[1] || tile_y1 > b[3] {
        return None;
    }
    let ts = TILE_SIZE as f32;
    let o0 = (b[0] / ts).ceil().max(0.0) as u32;
    let o1_end = (b[2] / ts).floor();
    if o1_end < 1.0 {
        return None;
    }
    let lo = o0.max(tx0);
    let hi = (o1_end as u32 - 1).min(tx1);
    (lo <= hi).then_some((lo, hi))
}

#[inline]
fn opaque_row_span(
    b0: [f32; 4],
    b1: [f32; 4],
    tile_y0: f32,
    tile_y1: f32,
    tx0: u32,
    tx1: u32,
) -> Option<(u32, u32)> {
    match (
        opaque_tx_span(b0, tile_y0, tile_y1, tx0, tx1),
        opaque_tx_span(b1, tile_y0, tile_y1, tx0, tx1),
    ) {
        (Some((a0, a1)), Some((c0, c1))) => {
            debug_assert!(
                a0 <= c1 + 1 && c0 <= a1 + 1,
                "opaque boxes must overlap on row"
            );
            Some((a0.min(c0), a1.max(c1)))
        }
        (Some(s), None) | (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

fn intersect_box(a: [f32; 4], clip: [f32; 4]) -> [f32; 4] {
    [
        a[0].max(clip[0]),
        a[1].max(clip[1]),
        a[2].min(clip[2]),
        a[3].min(clip[3]),
    ]
}

/// Returns up to two strictly-opaque axis-aligned inner rectangles `[x0, y0, x1, y1]` (with a
/// 1 px AA safety margin) completely covered by `cmd`. Tiles fully inside either box occlude all
/// commands behind `cmd` during front-to-back binning and hashing.
fn opaque_interior_boxes(cmd: &GpuCommand, clipped: [f32; 4]) -> Option<([f32; 4], [f32; 4])> {
    if cmd.xform_index() > 0 {
        return None;
    }
    let opaque_rounded = cmd.kind() == KIND_ROUNDED_RECT
        && cmd.fill[3] >= 0.996
        && (cmd.p1 <= 0.0 || cmd.extra[3] >= 0.996);
    if !opaque_rounded {
        return None;
    }

    let clip_box = [
        clipped[0] + 1.0,
        clipped[1] + 1.0,
        clipped[0] + clipped[2] - 1.0,
        clipped[1] + clipped[3] - 1.0,
    ];
    if clip_box[2] <= clip_box[0] || clip_box[3] <= clip_box[1] {
        return None;
    }

    let r = cmd.p0.abs();
    let x0 = cmd.rect[0] + 1.0;
    let y0 = cmd.rect[1] + 1.0;
    let x1 = cmd.rect[0] + cmd.rect[2] - 1.0;
    let y1 = cmd.rect[1] + cmd.rect[3] - 1.0;
    if r <= 0.5 {
        let b = intersect_box([x0, y0, x1, y1], clip_box);
        return Some((b, [0.0; 4]));
    }
    let horiz = intersect_box([x0, y0 + r, x1, y1 - r], clip_box);
    let vert = intersect_box([x0 + r, y0, x1 - r, y1], clip_box);
    Some((horiz, vert))
}

fn tile_bounds(
    rect: [f32; 4],
    width_px: u32,
    height_px: u32,
    max_tx: u32,
    max_ty: u32,
) -> Option<(u32, u32, u32, u32)> {
    // Expand by 1 px so anti-aliased edge pixels touching a tile boundary are included.
    let x0 = (rect[0] - 1.0).floor();
    let y0 = (rect[1] - 1.0).floor();
    let x1 = (rect[0] + rect[2] + 1.0).ceil();
    let y1 = (rect[1] + rect[3] + 1.0).ceil();
    if x1 <= 0.0 || y1 <= 0.0 || x0 >= width_px as f32 || y0 >= height_px as f32 {
        return None;
    }
    let tx0 = (x0.max(0.0) as u32 / TILE_SIZE).min(max_tx);
    let ty0 = (y0.max(0.0) as u32 / TILE_SIZE).min(max_ty);
    let tx1 = ((x1.min(width_px as f32) as u32).saturating_sub(1) / TILE_SIZE).min(max_tx);
    let ty1 = ((y1.min(height_px as f32) as u32).saturating_sub(1) / TILE_SIZE).min(max_ty);
    Some((tx0, ty0, tx1, ty1))
}

fn transformed_rect(rect: [f32; 4], xf: [f32; 4]) -> [f32; 4] {
    let [cx, cy, ca, sa] = xf;
    let x0 = rect[0] - cx;
    let y0 = rect[1] - cy;
    let x1 = x0 + rect[2];
    let y1 = y0 + rect[3];
    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (rx, ry) in corners {
        let sx = cx + rx * ca - ry * sa;
        let sy = cy + rx * sa + ry * ca;
        min_x = min_x.min(sx);
        min_y = min_y.min(sy);
        max_x = max_x.max(sx);
        max_y = max_y.max(sy);
    }
    [
        min_x,
        min_y,
        (max_x - min_x).max(0.0),
        (max_y - min_y).max(0.0),
    ]
}

fn clipped_rect(
    cmd: &GpuCommand,
    clip_rects: &[[f32; 4]],
    xforms: &[[f32; 4]],
) -> Option<[f32; 4]> {
    let clip_idx = cmd.clip_index();
    let xform_idx = cmd.xform_index();
    let base_rect = if xform_idx > 0 && xform_idx <= xforms.len() {
        transformed_rect(cmd.rect, xforms[xform_idx - 1])
    } else {
        cmd.rect
    };
    if clip_idx == 0 || clip_idx > clip_rects.len() {
        return Some(base_rect);
    }
    let cr = clip_rects[clip_idx - 1];
    let x0 = base_rect[0].max(cr[0]);
    let y0 = base_rect[1].max(cr[1]);
    let x1 = (base_rect[0] + base_rect[2]).min(cr[0] + cr[2]);
    let y1 = (base_rect[1] + base_rect[3]).min(cr[1] + cr[3]);
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some([x0, y0, x1 - x0, y1 - y0])
    }
}

fn hash_command_with_state(cmd: &GpuCommand, clip_rects: &[[f32; 4]], xforms: &[[f32; 4]]) -> u64 {
    let mut h = hash_command_bytes(cmd);
    let clip_idx = cmd.clip_index();
    let xform_idx = cmd.xform_index();
    if clip_idx > 0 && clip_idx <= clip_rects.len() {
        let cr = clip_rects[clip_idx - 1];
        for &chunk in bytemuck::bytes_of(&cr).as_chunks::<8>().0 {
            h = mix_hash(h, u64::from_le_bytes(chunk));
        }
    }
    if xform_idx > 0 && xform_idx <= xforms.len() {
        let xf = xforms[xform_idx - 1];
        for &chunk in bytemuck::bytes_of(&xf).as_chunks::<8>().0 {
            h = mix_hash(h, u64::from_le_bytes(chunk));
        }
    }
    h
}

fn hash_command_bytes(cmd: &GpuCommand) -> u64 {
    let bytes = bytemuck::bytes_of(cmd);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &chunk in bytes.as_chunks::<8>().0 {
        let word = u64::from_le_bytes(chunk);
        h ^= word;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn mix_hash(state: u64, value: u64) -> u64 {
    let mut h = if state == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        state
    };
    h ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = h.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}
