use std::collections::HashMap;
use std::hash::Hash;

use crate::atlas::{AtlasUpload, GlyphAtlas, TextEmitOptions};
use crate::color::Color;
use crate::gpu::GpuFrameData;
use crate::layout::CursorIcon;
use crate::tiler::{GpuCommand, MAX_CLIP_RECTS, MAX_XFORMS, TileGrid, TileStats};

const MAX_STAMP_CACHE_ENTRIES: usize = 512;

/// Reusable frame command buffer, scissor/transform table, platform state diff, and 16x16 binner.
///
/// Owns all per-frame GPU submission buffers so callers only clear once per frame, emit commands
/// (via [`crate::Ui`] or directly into `commands`), and call [`Self::commit`].
pub struct TiledCanvas {
    pub tiler: TileGrid,
    pub commands: Vec<GpuCommand>,
    pub clip_rects: Vec<[f32; 4]>,
    pub clip_radii: Vec<f32>,
    pub xforms: Vec<[f32; 4]>,
    prev_cursor: CursorIcon,
}

impl Default for TiledCanvas {
    fn default() -> Self {
        Self::with_capacity(512)
    }
}

impl TiledCanvas {
    pub fn with_capacity(command_capacity: usize) -> Self {
        Self {
            tiler: TileGrid::default(),
            commands: Vec::with_capacity(command_capacity),
            clip_rects: Vec::with_capacity(16),
            clip_radii: Vec::with_capacity(16),
            xforms: Vec::with_capacity(16),
            prev_cursor: CursorIcon::Default,
        }
    }

    pub fn begin_frame(&mut self) {
        self.commands.clear();
        self.clip_rects.clear();
        self.clip_radii.clear();
        self.xforms.clear();
    }

    /// Appends a single [`GpuCommand`] and returns `&mut Self` for fluent chaining.
    #[inline]
    pub fn draw(&mut self, command: GpuCommand) -> &mut Self {
        self.commands.push(command);
        self
    }

    /// Appends an axis-aligned rectangle command and returns `&mut Self` for fluent chaining.
    #[inline]
    pub fn draw_rect(&mut self, rect_px: [f32; 4], fill: impl Into<Color>) -> &mut Self {
        self.commands.push(GpuCommand::rounded_rect(rect_px, fill));
        self
    }

    /// Appends a circle command inscribed in `rect_px` and returns `&mut Self` for fluent chaining.
    #[inline]
    pub fn draw_circle(&mut self, rect_px: [f32; 4], fill: impl Into<Color>) -> &mut Self {
        self.commands.push(GpuCommand::circle(rect_px, fill));
        self
    }

    /// Appends a radial edge vignette command over `rect_px` and returns `&mut Self` for fluent
    /// chaining.
    #[inline]
    pub fn draw_vignette(
        &mut self,
        rect_px: [f32; 4],
        color: impl Into<Color>,
        inner_radius: f32,
        outer_radius: f32,
    ) -> &mut Self {
        self.commands.push(GpuCommand::vignette(
            rect_px,
            color,
            inner_radius,
            outer_radius,
        ));
        self
    }

    /// Emits a line of GPU Bezier text directly into this canvas's command buffer without a
    /// temporary allocation, returning the rendered advance width in pixels.
    #[inline]
    pub fn draw_text(
        &mut self,
        glyphs: &mut GlyphAtlas,
        text: &str,
        options: TextEmitOptions,
    ) -> f32 {
        if text.is_empty() {
            return 0.0;
        }
        glyphs.emit_text(&mut self.commands, text, options)
    }

    /// Draws an anti-aliased line segment from `start_px` to `end_px` with `thickness_px`.
    pub fn draw_line(
        &mut self,
        start_px: [f32; 2],
        end_px: [f32; 2],
        thickness_px: f32,
        color: crate::color::Color,
        clip_index: u16,
    ) -> &mut Self {
        let dx = end_px[0] - start_px[0];
        let dy = end_px[1] - start_px[1];
        let length = dx.hypot(dy);
        if length <= 1e-3 || thickness_px <= 0.0 {
            return self;
        }
        let cx = (start_px[0] + end_px[0]) * 0.5;
        let cy = (start_px[1] + end_px[1]) * 0.5;
        let angle = dy.atan2(dx);
        let xform = self.push_xform([cx, cy], angle);
        let rect = [
            cx - length * 0.5,
            cy - thickness_px * 0.5,
            length,
            thickness_px,
        ];
        let mut cmd = GpuCommand::rounded_rect(rect, color)
            .with_radius(thickness_px * 0.5)
            .with_clip(clip_index);
        if xform > 0 {
            cmd = cmd.with_xform(xform);
        }
        self.commands.push(cmd);
        self
    }

    /// Pushes a clip rect with optional corner radius (`0.0` = sharp scissor) and invokes `draw_fn`
    /// with the active 1-based clip index.
    #[inline]
    pub fn with_clip<R>(
        &mut self,
        rect_px: [f32; 4],
        corner_radius_px: f32,
        draw_fn: impl FnOnce(&mut Self, u16) -> R,
    ) -> R {
        let clip_index = self.push_clip(rect_px, corner_radius_px);
        draw_fn(self, clip_index)
    }

    /// Pushes a rotated 2D transform around `center_px` and invokes `draw_fn` with the active
    /// 1-based transform index.
    #[inline]
    pub fn with_xform<R>(
        &mut self,
        center_px: [f32; 2],
        angle_rad: f32,
        draw_fn: impl FnOnce(&mut Self, u16) -> R,
    ) -> R {
        let xform_index = self.push_xform(center_px, angle_rad);
        draw_fn(self, xform_index)
    }

    /// Appends a clip rect with optional corner radius (`0.0` = sharp scissor) and returns its
    /// 1-based clip index, or `0` if `MAX_CLIP_RECTS` is reached.
    pub fn push_clip(&mut self, rect_px: [f32; 4], corner_radius_px: f32) -> u16 {
        if self.clip_rects.len() >= MAX_CLIP_RECTS {
            return 0;
        }
        self.clip_rects.push(rect_px);
        self.clip_radii.push(corner_radius_px.max(0.0));
        self.clip_rects.len() as u16
    }

    /// Appends a rotated 2D transform around `center_px` and returns its 1-based transform index,
    /// or `0` if `angle_rad` is near zero or `MAX_XFORMS` is reached.
    pub fn push_xform(&mut self, center_px: [f32; 2], angle_rad: f32) -> u16 {
        if angle_rad.abs() <= 1e-4 || self.xforms.len() >= MAX_XFORMS {
            return 0;
        }
        self.xforms
            .push([center_px[0], center_px[1], angle_rad.cos(), angle_rad.sin()]);
        self.xforms.len() as u16
    }

    /// ARC-style retained platform state diff: returns `Some(current)` only when the requested
    /// cursor shape changed since the previous frame.
    pub fn diff_cursor(&mut self, current: CursorIcon) -> Option<CursorIcon> {
        if current != self.prev_cursor {
            self.prev_cursor = current;
            Some(current)
        } else {
            None
        }
    }

    pub fn current_cursor(&self) -> CursorIcon {
        self.prev_cursor
    }

    pub fn invalidate(&mut self) {
        self.tiler.invalidate();
    }

    pub fn is_invalidated(&self) -> bool {
        self.tiler.is_invalidated()
    }

    pub fn total_tiles(&self) -> u32 {
        self.tiler.total_tiles()
    }

    pub fn command_count(&self) -> u32 {
        self.commands.len() as u32
    }

    /// Returns a hidden frame payload and marks the tile cache dirty for the next visible frame.
    pub fn commit_hidden(&mut self, width_px: u32, height_px: u32) -> (GpuFrameData, TileStats) {
        let mut frame = GpuFrameData::default();
        let stats = self.commit_hidden_into(width_px, height_px, &mut frame);
        (frame, stats)
    }

    /// Writes a hidden frame payload into a caller-reused [`GpuFrameData`] without dropping
    /// backing `Vec` capacities, and marks the tile cache dirty for the next visible frame.
    pub fn commit_hidden_into(
        &mut self,
        width_px: u32,
        height_px: u32,
        out: &mut GpuFrameData,
    ) -> TileStats {
        self.tiler.invalidate();
        out.width_px = width_px;
        out.height_px = height_px;
        out.visible = false;
        out.commands.clear();
        out.clip_rects.clear();
        out.clip_radii.clear();
        out.xforms.clear();
        out.dirty_tiles.clear();
        out.tile_cmd_indices.clear();
        out.glyph_curves_version = 0;
        out.glyph_curves = None;
        out.icon_atlas = None;
        out.image_atlas = None;
        out.image_atlas_layers.clear();
        TileStats::default()
    }

    /// Returns a visible zero-dirty-tile frame payload when the caller skipped layout on an idle frame.
    pub fn commit_unchanged(&self, width_px: u32, height_px: u32) -> (GpuFrameData, TileStats) {
        let mut frame = GpuFrameData::default();
        let stats = self.commit_unchanged_into(width_px, height_px, &mut frame);
        (frame, stats)
    }

    /// Writes a visible zero-dirty-tile frame payload into a caller-reused [`GpuFrameData`]
    /// without dropping backing `Vec` capacities.
    pub fn commit_unchanged_into(
        &self,
        width_px: u32,
        height_px: u32,
        out: &mut GpuFrameData,
    ) -> TileStats {
        out.width_px = width_px;
        out.height_px = height_px;
        out.visible = true;
        out.commands.clear();
        out.clip_rects.clear();
        out.clip_rects.extend_from_slice(&self.clip_rects);
        out.clip_radii.clear();
        out.clip_radii.extend_from_slice(&self.clip_radii);
        out.xforms.clear();
        out.xforms.extend_from_slice(&self.xforms);
        out.dirty_tiles.clear();
        out.tile_cmd_indices.clear();
        out.glyph_curves_version = 0;
        out.glyph_curves = None;
        out.icon_atlas = None;
        out.image_atlas = None;
        out.image_atlas_layers.clear();
        TileStats {
            total_tiles: self.tiler.total_tiles(),
            dirty_tiles: 0,
            command_count: self.commands.len() as u32,
            dirty_bounds_px: None,
        }
    }

    /// Bins recorded commands into 16x16 tiles and packages any pending atlas/glyph uploads.
    pub fn commit(
        &mut self,
        width_px: u32,
        height_px: u32,
        glyphs: &mut GlyphAtlas,
        icon_atlas: Option<AtlasUpload>,
        image_atlas: Option<AtlasUpload>,
    ) -> (GpuFrameData, TileStats) {
        let mut frame = GpuFrameData::default();
        let stats = self.commit_into(
            width_px,
            height_px,
            glyphs,
            icon_atlas,
            image_atlas,
            &mut frame,
        );
        (frame, stats)
    }

    /// Bins recorded commands into 16x16 tiles and writes the result into a caller-reused
    /// [`GpuFrameData`], avoiding per-frame `Vec` allocations on dirty frames.
    pub fn commit_into(
        &mut self,
        width_px: u32,
        height_px: u32,
        glyphs: &mut GlyphAtlas,
        icon_atlas: Option<AtlasUpload>,
        image_atlas: Option<AtlasUpload>,
        out: &mut GpuFrameData,
    ) -> TileStats {
        let stats = self.tiler.bin(
            width_px,
            height_px,
            &self.commands,
            &self.clip_rects,
            &self.xforms,
        );

        let (glyph_curves_version, glyph_curves) = match glyphs.take_curve_upload() {
            Some((v, curves)) => (v, Some(curves)),
            None => (0, None),
        };

        let no_dirty = self.tiler.dirty_tiles().is_empty();
        out.width_px = width_px;
        out.height_px = height_px;
        out.visible = true;
        out.commands.clear();
        if !no_dirty {
            out.commands.extend_from_slice(&self.commands);
        }
        out.clip_rects.clear();
        out.clip_rects.extend_from_slice(&self.clip_rects);
        out.clip_radii.clear();
        out.clip_radii.extend_from_slice(&self.clip_radii);
        out.xforms.clear();
        out.xforms.extend_from_slice(&self.xforms);
        out.dirty_tiles.clear();
        out.dirty_tiles.extend_from_slice(self.tiler.dirty_tiles());
        out.tile_cmd_indices.clear();
        if !no_dirty {
            out.tile_cmd_indices
                .extend_from_slice(self.tiler.tile_cmd_indices());
        }
        out.glyph_curves_version = glyph_curves_version;
        out.glyph_curves = glyph_curves;
        out.icon_atlas = icon_atlas;
        out.image_atlas = image_atlas;
        out.image_atlas_layers.clear();
        stats
    }
}

/// Transform and clip placement for replaying a cached stamp via
/// [`CommandStampCache::stamp_scaled_or_build`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StampPlacement {
    pub scale: f32,
    pub offset_px: [f32; 2],
    pub clip_index: u16,
    pub xform_index: u16,
}

#[derive(Clone, Copy, Debug)]
struct CachedStampEntry {
    start: u32,
    count: u32,
    last_gen: u64,
}

/// Single-frame touch-retained cache of translation-invariant `GpuCommand` slices backed by a flat
/// command pool.
///
/// Built for expensive repeated sub-widgets (such as vector cards or dense list rows) whose
/// internal layout depends only on a compact key `K` and can be replayed at any screen offset,
/// clip scissor, and rotation transform without re-running Taffy layout.
pub struct CommandStampCache<K> {
    entries: HashMap<K, CachedStampEntry>,
    cmd_pool: Vec<GpuCommand>,
    scratch: Vec<GpuCommand>,
    frame_gen: u64,
    hits: u64,
    misses: u64,
}

impl<K> Default for CommandStampCache<K> {
    fn default() -> Self {
        Self {
            entries: HashMap::with_capacity(64),
            cmd_pool: Vec::with_capacity(2048),
            scratch: Vec::with_capacity(128),
            frame_gen: 0,
            hits: 0,
            misses: 0,
        }
    }
}

impl<K: Eq + Hash> CommandStampCache<K> {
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
            self.cmd_pool.clear();
            return;
        }
        self.scratch.clear();
        for entry in self.entries.values_mut() {
            let old_start = entry.start as usize;
            let old_end = old_start + entry.count as usize;
            let new_start = self.scratch.len() as u32;
            self.scratch
                .extend_from_slice(&self.cmd_pool[old_start..old_end]);
            entry.start = new_start;
        }
        std::mem::swap(&mut self.cmd_pool, &mut self.scratch);
        debug_assert!(
            self.entries
                .values()
                .all(|e| (e.start as usize) + (e.count as usize) <= self.cmd_pool.len())
        );
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.cmd_pool.clear();
    }

    /// Returns `(hits, misses, cached_entry_count)`.
    pub fn stats(&self) -> (u64, u64, usize) {
        (self.hits, self.misses, self.entries.len())
    }

    /// Replays a cached local-origin command slice into `out` translated by `offset_px` with the
    /// requested `clip_index` and `xform_index`, or builds and caches it on miss.
    pub fn stamp_or_build(
        &mut self,
        key: K,
        out: &mut Vec<GpuCommand>,
        offset_px: [f32; 2],
        clip_index: u16,
        xform_index: u16,
        build: impl FnOnce(&mut Vec<GpuCommand>),
    ) {
        self.stamp_scaled_or_build(
            key,
            out,
            StampPlacement {
                scale: 1.0,
                offset_px,
                clip_index,
                xform_index,
            },
            build,
        );
    }

    /// Replays a cached canonical-scale local-origin command slice into `out` uniformly scaled by
    /// `placement.scale` and translated by `placement.offset_px`, or builds and caches it on miss.
    pub fn stamp_scaled_or_build(
        &mut self,
        key: K,
        out: &mut Vec<GpuCommand>,
        placement: StampPlacement,
        build: impl FnOnce(&mut Vec<GpuCommand>),
    ) {
        let StampPlacement {
            scale,
            offset_px: [dx, dy],
            clip_index,
            xform_index,
        } = placement;
        if let Some(entry) = self.entries.get_mut(&key) {
            let start = entry.start as usize;
            let end = start + entry.count as usize;
            debug_assert!(end <= self.cmd_pool.len());
            entry.last_gen = self.frame_gen;
            self.hits += 1;
            out.reserve(entry.count as usize);
            for &cmd in &self.cmd_pool[start..end] {
                out.push(
                    cmd.transformed(scale, dx, dy)
                        .with_clip(clip_index)
                        .with_xform(xform_index),
                );
            }
            return;
        }

        if self.entries.len() >= MAX_STAMP_CACHE_ENTRIES {
            self.entries.clear();
            self.cmd_pool.clear();
        }
        self.misses += 1;
        self.scratch.clear();
        build(&mut self.scratch);
        let start = self.cmd_pool.len() as u32;
        let count = self.scratch.len() as u32;
        self.cmd_pool.extend_from_slice(&self.scratch);
        out.reserve(self.scratch.len());
        for &cmd in &self.scratch {
            out.push(
                cmd.transformed(scale, dx, dy)
                    .with_clip(clip_index)
                    .with_xform(xform_index),
            );
        }
        self.entries.insert(
            key,
            CachedStampEntry {
                start,
                count,
                last_gen: self.frame_gen,
            },
        );
    }
}
