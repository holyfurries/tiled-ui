use std::fmt::Debug;
use std::hash::Hash;

use taffy::prelude::*;

use crate::atlas::{FontId, GlyphAtlas, IconAtlas, TextLayoutCache, TextShadow};
use crate::color::WHITE;
#[cfg(feature = "game-primitives")]
use crate::tiler::{FLAG_SURFACE_SHADE, KIND_BADGE_SHAPE};
use crate::tiler::{
    GpuCommand, KIND_CIRCLE, KIND_ICON, KIND_IMAGE, KIND_ROUNDED_RECT, KIND_SOFT_SHADOW,
    MAX_CLIP_RECTS, MAX_XFORMS, pack_cmd_flags,
};

/// Platform-agnostic mouse cursor hint requested by interactive UI elements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CursorIcon {
    #[default]
    Default,
    Pointer,
    Grab,
    Grabbing,
    Text,
}

/// Pointer, viewport, scroll, keyboard-navigation, and delta-time inputs for one UI frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameInput {
    pub width_px: u32,
    pub height_px: u32,
    /// Physical pixels per logical UI pixel (window scale factor * user UI scale).
    pub pixel_scale: f32,
    /// Cursor position in physical pixels from top-left, if inside the window.
    pub cursor_px: Option<[f32; 2]>,
    pub mouse_left_down: bool,
    pub mouse_left_just_pressed: bool,
    pub mouse_left_just_released: bool,
    /// Vertical mouse wheel delta in logical pixels (positive = scroll up, negative = scroll down).
    pub scroll_delta_px: f32,
    /// Advance keyboard focus to the next focusable element (`Tab`).
    pub key_tab: bool,
    /// Move keyboard focus to the previous focusable element (`Shift+Tab`).
    pub key_shift_tab: bool,
    /// Activate the currently keyboard-focused element (`Enter` or `Space`).
    pub key_activate: bool,
    /// Frame delta in seconds for live UI motion easing. `None` evaluates settled targets immediately.
    pub dt: Option<f32>,
}

/// Persisted pointer-capture state for any draggable box or slider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragState<K> {
    pub key: K,
    /// Frozen physical-pixel rect `[x, y, w, h]` at drag start so live UI-scale edits never oscillate.
    pub rect_px: [f32; 4],
    /// Pointer position in physical pixels when the drag started.
    pub start_px: [f32; 2],
    /// Latest pointer position in physical pixels.
    pub current_px: [f32; 2],
}

impl<K> DragState<K> {
    /// Horizontal normalized position in `0.0..=1.0` inside `rect_px` inset by `inset_px` on each side.
    pub fn normalized_x(&self, inset_px: f32) -> f32 {
        let travel = (self.rect_px[2] - 2.0 * inset_px).max(1.0);
        ((self.current_px[0] - self.rect_px[0] - inset_px) / travel).clamp(0.0, 1.0)
    }

    /// Vertical normalized position in `0.0..=1.0` inside `rect_px` inset by `inset_px` on each side.
    pub fn normalized_y(&self, inset_px: f32) -> f32 {
        let travel = (self.rect_px[3] - 2.0 * inset_px).max(1.0);
        ((self.current_px[1] - self.rect_px[1] - inset_px) / travel).clamp(0.0, 1.0)
    }

    /// Total physical-pixel displacement since drag start.
    pub fn delta_px(&self) -> [f32; 2] {
        [
            self.current_px[0] - self.start_px[0],
            self.current_px[1] - self.start_px[1],
        ]
    }
}

/// Immediate-mode keyboard Tab / Shift-Tab focus ring tracker.
pub struct FocusState<K> {
    focused: Option<K>,
    order: Vec<K>,
}

impl<K> Default for FocusState<K> {
    fn default() -> Self {
        Self {
            focused: None,
            order: Vec::with_capacity(16),
        }
    }
}

impl<K: Copy + Eq> FocusState<K> {
    pub fn begin_pass(&mut self, key_tab: bool, key_shift_tab: bool, pointer_pressed: bool) {
        if pointer_pressed {
            self.focused = None;
        }
        if (key_tab || key_shift_tab) && !self.order.is_empty() {
            let n = self.order.len();
            let next_idx = match self
                .focused
                .and_then(|f| self.order.iter().position(|&k| k == f))
            {
                Some(idx) if key_shift_tab => (idx + n - 1) % n,
                Some(idx) => (idx + 1) % n,
                None if key_shift_tab => n - 1,
                None => 0,
            };
            self.focused = Some(self.order[next_idx]);
        }
        self.order.clear();
    }

    pub fn register(&mut self, key: K) {
        if !self.order.contains(&key) {
            self.order.push(key);
        }
    }

    pub fn end_pass(&mut self) {
        if let Some(f) = self.focused
            && !self.order.contains(&f)
        {
            self.focused = None;
        }
    }

    pub fn is_focused(&self, key: K) -> bool {
        self.focused == Some(key)
    }

    pub fn focused(&self) -> Option<K> {
        self.focused
    }

    pub fn set_focused(&mut self, key: Option<K>) {
        self.focused = key;
    }

    pub fn clear(&mut self) {
        self.focused = None;
        self.order.clear();
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LogicalRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl LogicalRect {
    pub fn contains(self, p: [f32; 2]) -> bool {
        p[0] >= self.x && p[0] <= self.x + self.w && p[1] >= self.y && p[1] <= self.y + self.h
    }

    pub fn scaled_around_center(self, scale: f32, dy: f32) -> Self {
        let nw = self.w * scale;
        let nh = self.h * scale;
        Self {
            x: self.x + (self.w - nw) * 0.5,
            y: self.y + (self.h - nh) * 0.5 + dy,
            w: nw,
            h: nh,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HoverMotion {
    pub hover_scale: f32,
    pub hover_lift: f32,
    pub press_scale: f32,
    pub press_lift: f32,
}

#[derive(Clone, Copy, Debug)]
struct MotionEntry<K> {
    key: K,
    scale: f32,
    lift: f32,
    seen: bool,
}

/// Persisted exponential easing state for interactive `HoverMotion` widgets.
///
/// Uses a compact flat `Vec` (zero hashing, zero per-frame allocations after warmup) and snaps
/// to exact targets once settled so the 16x16 tile cache returns to zero dirty tiles.
pub struct MotionStore<K> {
    entries: Vec<MotionEntry<K>>,
    animating: bool,
}

impl<K> Default for MotionStore<K> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            animating: false,
        }
    }
}

impl<K: Copy + Eq> MotionStore<K> {
    pub fn begin_pass(&mut self) {
        self.animating = false;
        for entry in &mut self.entries {
            entry.seen = false;
        }
    }

    pub fn end_pass(&mut self) {
        let before = self.entries.len();
        self.entries.retain(|e| e.seen);
        if self.entries.len() != before {
            self.animating = true;
        }
    }

    pub fn is_animating(&self) -> bool {
        self.animating
    }

    pub fn is_elevated(&self, key: K) -> bool {
        self.entries
            .iter()
            .find(|e| e.key == key)
            .is_some_and(|e| e.scale > 1.005 || e.lift < -0.5)
    }

    pub fn resolve(
        &mut self,
        key: K,
        target_scale: f32,
        target_lift: f32,
        dt: Option<f32>,
    ) -> (f32, f32) {
        let Some(dt) = dt else {
            return (target_scale, target_lift);
        };
        let entry = match self.entries.iter_mut().find(|e| e.key == key) {
            Some(existing) => existing,
            None => {
                self.entries.push(MotionEntry {
                    key,
                    scale: 1.0,
                    lift: 0.0,
                    seen: true,
                });
                self.entries.last_mut().expect("entry pushed above")
            }
        };
        entry.seen = true;
        if dt > 0.0 {
            let blend = 1.0 - (-18.0 * dt.min(0.1)).exp();
            entry.scale += (target_scale - entry.scale) * blend;
            entry.lift += (target_lift - entry.lift) * blend;
            if (entry.scale - target_scale).abs() < 5e-4 {
                entry.scale = target_scale;
            }
            if (entry.lift - target_lift).abs() < 0.05 {
                entry.lift = target_lift;
            }
        }
        if (entry.scale - target_scale).abs() > 0.0 || (entry.lift - target_lift).abs() > 0.0 {
            self.animating = true;
        }
        (entry.scale, entry.lift)
    }
}

/// Analytical drop shadow and optional crisp hover rim rendered behind a box.
#[derive(Clone, Copy, Debug)]
pub struct BoxShadow {
    pub blur: f32,
    pub offset_y: f32,
    pub color: [f32; 4],
    pub hover_rim: Option<[f32; 4]>,
    pub hover_rim_px: f32,
}

impl BoxShadow {
    pub const fn new(blur: f32, offset_y: f32, color: [f32; 4]) -> Self {
        Self {
            blur,
            offset_y,
            color,
            hover_rim: None,
            hover_rim_px: 0.0,
        }
    }

    pub const fn panel() -> Self {
        Self::new(14.0, 6.0, [0.0, 0.0, 0.0, 0.42])
    }

    pub const fn button() -> Self {
        Self::new(6.0, 2.0, [0.0, 0.0, 0.0, 0.30])
    }

    pub const fn with_hover_rim(
        blur: f32,
        offset_y: f32,
        color: [f32; 4],
        hover_rim: [f32; 4],
        hover_rim_px: f32,
    ) -> Self {
        Self {
            blur,
            offset_y,
            color,
            hover_rim: Some(hover_rim),
            hover_rim_px,
        }
    }
}

/// Symmetric SDF badge silhouette rendered via [`KIND_BADGE_SHAPE`].
#[cfg(feature = "game-primitives")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BadgeShape {
    /// Banner with vertical upper body (`body_ratio` in `0.0..1.0`) tapering to a bottom point.
    Pennant { body_ratio: f32 },
    /// Pointed heraldic heater shield.
    Shield,
}

#[cfg(feature = "game-primitives")]
impl BadgeShape {
    fn encode_p0(self) -> f32 {
        match self {
            Self::Pennant { body_ratio } => body_ratio.max(0.01),
            Self::Shield => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScrollbarTheme {
    pub track: [f32; 4],
    pub thumb: [f32; 4],
}

impl Default for ScrollbarTheme {
    fn default() -> Self {
        Self {
            track: [0.3, 0.3, 0.3, 0.25],
            thumb: [0.85, 0.85, 0.85, 0.72],
        }
    }
}

#[derive(Clone)]
pub struct BoxProps<A, H, M> {
    pub fill: Option<[f32; 4]>,
    pub hover_fill: Option<[f32; 4]>,
    pub press_fill: Option<[f32; 4]>,
    pub radius: f32,
    pub border: f32,
    pub border_color: [f32; 4],
    pub hover_border_color: Option<[f32; 4]>,
    pub focus_border_color: Option<[f32; 4]>,
    pub is_circle: bool,
    #[cfg(feature = "game-primitives")]
    pub badge_shape: Option<BadgeShape>,
    /// Optional analytical drop shadow (and hover rim glow) rendered behind the box.
    pub shadow: Option<BoxShadow>,
    /// Optional `(scale, lift_y)` transform applied around the box center.
    pub base_transform: Option<(f32, f32)>,
    pub enabled: bool,
    /// Participates in Tab / Shift-Tab keyboard navigation and Enter/Space activation.
    pub focusable: bool,
    /// Captures pointer drag in `LayoutPass::active_drag` when pressed.
    pub draggable: bool,
    /// Optional explicit cursor shape while hovered (`None` defaults to `Pointer` on clickable boxes).
    pub cursor: Option<CursorIcon>,
    pub motion: Option<HoverMotion>,
    pub motion_key: Option<M>,
    pub action: Option<A>,
    pub outside_click_action: Option<A>,
    pub hover_hint: Option<H>,
    pub is_panel: bool,
    pub reveal_on_parent_hover: bool,
    pub scroll_vertical: bool,
    pub clip_children: bool,
    pub cover_image_uv: Option<[f32; 4]>,
    /// Paint this sibling after non-`z_top` siblings.
    pub z_top: bool,
    /// Mark `pointer_captured = true` when the pointer rests inside this container.
    pub blocks_pointer: bool,
    /// Enable subtle vertical surface gradient and neutral top bevel in `tile_paint.wgsl`.
    #[cfg(feature = "game-primitives")]
    pub surface_shade: bool,
}

impl<A, H, M> Default for BoxProps<A, H, M> {
    fn default() -> Self {
        Self {
            fill: None,
            hover_fill: None,
            press_fill: None,
            radius: 0.0,
            border: 0.0,
            border_color: [0.0; 4],
            hover_border_color: None,
            focus_border_color: None,
            is_circle: false,
            #[cfg(feature = "game-primitives")]
            badge_shape: None,
            shadow: None,
            base_transform: None,
            enabled: false,
            focusable: false,
            draggable: false,
            cursor: None,
            motion: None,
            motion_key: None,
            action: None,
            outside_click_action: None,
            hover_hint: None,
            is_panel: false,
            reveal_on_parent_hover: false,
            scroll_vertical: false,
            clip_children: false,
            cover_image_uv: None,
            z_top: false,
            blocks_pointer: false,
            #[cfg(feature = "game-primitives")]
            surface_shade: false,
        }
    }
}

impl<A, H, M> BoxProps<A, H, M> {
    pub fn transparent() -> Self {
        Self::default()
    }

    pub fn fill(color: [f32; 4]) -> Self {
        Self {
            fill: Some(color),
            ..Self::default()
        }
    }

    pub fn panel(fill: [f32; 4], radius: f32, border: f32, border_color: [f32; 4]) -> Self {
        Self {
            fill: Some(fill),
            radius,
            border,
            border_color,
            shadow: Some(BoxShadow::panel()),
            is_panel: true,
            ..Self::default()
        }
    }
}

impl<A: Copy, H, M: Copy + From<A>> BoxProps<A, H, M> {
    fn resolved_motion_key(&self) -> Option<M> {
        self.motion_key.or_else(|| self.action.map(M::from))
    }
}

#[derive(Clone)]
pub struct TextProps {
    pub content: String,
    pub font: FontId,
    pub size: f32,
    pub color: [f32; 4],
    pub centered: bool,
    pub shadow: Option<TextShadow>,
}

/// Hook allowing downstream crates to embed custom leaf widgets inside the Taffy layout tree.
pub trait CustomWidget {
    fn intrinsic_size(&self) -> Option<[f32; 2]> {
        None
    }
}

impl CustomWidget for () {}

pub enum Widget<A, H, M, I, C = ()> {
    Box(BoxProps<A, H, M>),
    Text(TextProps),
    Icon {
        id: I,
        size: f32,
        tint: [f32; 4],
        pixel_art: bool,
    },
    Custom(C),
}

/// Solved layout and inherited transform state for a leaf node during command emission.
#[derive(Clone, Copy, Debug)]
pub struct NodeState {
    pub rect: LogicalRect,
    pub child_scale: f32,
    pub clip_index: u16,
    pub in_scrollable: bool,
}

/// Persisted immediate-mode Taffy tree + single-frame wrapped-text layout cache.
pub struct UiEngine<A, H, M, I, C = ()> {
    tree: TaffyTree<Widget<A, H, M, I, C>>,
    text_cache: TextLayoutCache,
}

// SAFETY: `taffy::Style` only contains a `*const ()` for CSS `calc()` values, which this crate
// never constructs (`calc` feature is disabled) and `UiEngine` never exposes `&TaffyTree` across
// threads.
unsafe impl<A: Send, H: Send, M: Send, I: Send, C: Send> Send for UiEngine<A, H, M, I, C> {}
// SAFETY: See above.
unsafe impl<A: Sync, H: Sync, M: Sync, I: Sync, C: Sync> Sync for UiEngine<A, H, M, I, C> {}

impl<A, H, M, I, C> Default for UiEngine<A, H, M, I, C> {
    fn default() -> Self {
        let mut tree = TaffyTree::with_capacity(128);
        // Disable integer rounding so fractional UI-scale viewports never truncate full-screen
        // scrims by 1 physical pixel.
        tree.disable_rounding();
        Self {
            tree,
            text_cache: TextLayoutCache::default(),
        }
    }
}

impl<A, H, M, I, C> UiEngine<A, H, M, I, C> {
    /// Marks the start of a logical UI frame for single-frame touch retention in the text cache.
    pub fn begin_frame(&mut self) {
        self.text_cache.begin_frame();
    }

    /// Evicts wrapped-text layout entries not touched during the current frame.
    pub fn end_frame(&mut self) {
        self.text_cache.end_frame();
    }

    pub fn clear_text_cache(&mut self) {
        self.text_cache.clear();
    }

    /// Returns `(hits, misses, cached_entries)` from the wrapped-text layout cache.
    pub fn text_cache_stats(&self) -> (u64, u64, usize) {
        self.text_cache.stats()
    }

    pub fn begin(&mut self) -> Ui<'_, A, H, M, I, C> {
        self.tree.clear();
        Ui {
            tree: &mut self.tree,
            text_cache: &mut self.text_cache,
            stack: Vec::with_capacity(16),
            root: None,
        }
    }
}

/// Immediate-mode Flexbox/Grid builder backed by `taffy::TaffyTree`.
pub struct Ui<'a, A, H, M, I, C = ()> {
    tree: &'a mut TaffyTree<Widget<A, H, M, I, C>>,
    text_cache: &'a mut TextLayoutCache,
    stack: Vec<NodeId>,
    root: Option<NodeId>,
}

#[derive(Clone, Copy, Debug)]
pub struct HoveredTarget<H> {
    pub hint: H,
    pub rect: LogicalRect,
    pub panel_rect: Option<LogicalRect>,
}

/// Mutable engine state shared across a layout solve + command emission pass.
pub struct LayoutPass<'a, A, M, I> {
    pub commands: &'a mut Vec<GpuCommand>,
    pub clip_rects: &'a mut Vec<[f32; 4]>,
    pub clip_radii: &'a mut Vec<f32>,
    pub xforms: &'a mut Vec<[f32; 4]>,
    pub glyphs: &'a mut GlyphAtlas,
    pub icons: &'a IconAtlas<I>,
    pub actions: &'a mut Vec<A>,
    pub action_rects: &'a mut Vec<(A, [f32; 4])>,
    pub scale: f32,
    pub vp_logical: [f32; 2],
    pub dt: Option<f32>,
    pub cursor_px: Option<[f32; 2]>,
    pub cursor_logical: Option<[f32; 2]>,
    pub mouse_down: bool,
    pub mouse_just_pressed: bool,
    pub mouse_just_released: bool,
    pub scroll_delta_px: f32,
    pub key_activate: bool,
    pub scroll_y: &'a mut f32,
    pub motion: &'a mut MotionStore<M>,
    pub focus: &'a mut FocusState<M>,
    pub active_drag: &'a mut Option<DragState<M>>,
    pub cursor: &'a mut CursorIcon,
    pub pointer_captured: &'a mut bool,
    pub hovered_action: &'a mut Option<A>,
    pub scrollbar_theme: ScrollbarTheme,
}

impl<A, M: Copy + Eq, I> LayoutPass<'_, A, M, I> {
    pub fn pointer_in_rect(&self, rect: LogicalRect, clip_index: u16) -> bool {
        let Some(logical) = self.cursor_logical else {
            return false;
        };
        if !rect.contains(logical) {
            return false;
        }
        if clip_index > 0 && usize::from(clip_index) <= self.clip_rects.len() {
            let Some([px, py]) = self.cursor_px else {
                return false;
            };
            let cr = self.clip_rects[usize::from(clip_index - 1)];
            if px < cr[0] || py < cr[1] || px > cr[0] + cr[2] || py > cr[1] + cr[3] {
                return false;
            }
        }
        true
    }

    pub fn push_xform(&mut self, center_px: [f32; 2], angle_rad: f32) -> u16 {
        if angle_rad.abs() > 1e-4 && self.xforms.len() < MAX_XFORMS {
            self.xforms
                .push([center_px[0], center_px[1], angle_rad.cos(), angle_rad.sin()]);
            self.xforms.len() as u16
        } else {
            0
        }
    }

    pub fn request_cursor(&mut self, icon: CursorIcon) {
        if *self.cursor == CursorIcon::Grabbing {
            return;
        }
        *self.cursor = icon;
    }

    /// Captures an active pointer drag anchored to `rect`'s physical-pixel bounds.
    pub fn begin_drag(&mut self, key: M, rect: LogicalRect) {
        let s = self.scale;
        let start = self.cursor_px.unwrap_or([rect.x * s, rect.y * s]);
        *self.active_drag = Some(DragState {
            key,
            rect_px: [rect.x * s, rect.y * s, rect.w * s, rect.h * s],
            start_px: start,
            current_px: start,
        });
        if self.mouse_down && !self.mouse_just_released {
            *self.cursor = CursorIcon::Grabbing;
        }
    }

    /// Advances an active drag owned by `key`, releasing it when the mouse button is up.
    pub fn update_drag(&mut self, key: M) -> Option<DragState<M>> {
        let dragging = self.mouse_down || self.mouse_just_pressed;
        let mut active = (*self.active_drag).filter(|d| d.key == key)?;
        if dragging {
            if let Some(pos) = self.cursor_px {
                active.current_px = pos;
                *self.active_drag = Some(active);
            }
            if !self.mouse_down || self.mouse_just_released {
                *self.active_drag = None;
            } else {
                *self.cursor = CursorIcon::Grabbing;
            }
            Some(active)
        } else {
            *self.active_drag = None;
            None
        }
    }
}

impl<'a, A, H, M, I, C> Ui<'a, A, H, M, I, C> {
    pub fn container(
        &mut self,
        style: Style,
        props: BoxProps<A, H, M>,
        build: impl FnOnce(&mut Self),
    ) {
        let mut style = style;
        if props.border > 0.0 && style.border == Rect::zero() {
            style.border = Rect::length(props.border);
        }
        let id = self
            .tree
            .new_leaf_with_context(style, Widget::Box(props))
            .expect("taffy node allocation");
        self.attach(id);
        self.stack.push(id);
        build(self);
        self.stack.pop();
    }

    pub fn col(&mut self, gap: f32, build: impl FnOnce(&mut Self)) {
        self.container(
            Style {
                flex_direction: FlexDirection::Column,
                gap: gap_xy(0.0, gap),
                ..Style::default()
            },
            BoxProps::transparent(),
            build,
        );
    }

    pub fn col_centered(&mut self, gap: f32, build: impl FnOnce(&mut Self)) {
        self.container(
            Style {
                flex_direction: FlexDirection::Column,
                align_items: Some(AlignItems::CENTER),
                gap: gap_xy(0.0, gap),
                ..Style::default()
            },
            BoxProps::transparent(),
            build,
        );
    }

    pub fn row(&mut self, gap: f32, build: impl FnOnce(&mut Self)) {
        self.container(
            Style {
                flex_direction: FlexDirection::Row,
                align_items: Some(AlignItems::CENTER),
                gap: gap_xy(gap, 0.0),
                ..Style::default()
            },
            BoxProps::transparent(),
            build,
        );
    }

    pub fn scrim(&mut self, alpha: f32, build: impl FnOnce(&mut Self)) {
        self.container(
            Style {
                size: size_full(),
                justify_content: Some(JustifyContent::CENTER),
                align_items: Some(AlignItems::CENTER),
                ..Style::default()
            },
            BoxProps::fill([0.0, 0.0, 0.0, alpha]),
            build,
        );
    }

    pub fn scrim_col(
        &mut self,
        alpha: f32,
        padding: Rect<LengthPercentage>,
        gap: f32,
        build: impl FnOnce(&mut Self),
    ) {
        self.container(
            Style {
                size: size_full(),
                flex_direction: FlexDirection::Column,
                align_items: Some(AlignItems::CENTER),
                justify_content: Some(JustifyContent::CENTER),
                padding,
                gap: gap_xy(0.0, gap),
                ..Style::default()
            },
            BoxProps::fill([0.0, 0.0, 0.0, alpha]),
            build,
        );
    }

    pub fn text_font(
        &mut self,
        font: FontId,
        content: impl Into<String>,
        size: f32,
        color: [f32; 4],
        centered: bool,
        shadow: Option<TextShadow>,
    ) {
        self.text_with(
            Style::default(),
            TextProps {
                content: content.into(),
                font,
                size,
                color,
                centered,
                shadow,
            },
        );
    }

    pub fn text_with(&mut self, style: Style, props: TextProps) {
        let id = self
            .tree
            .new_leaf_with_context(style, Widget::Text(props))
            .expect("taffy text allocation");
        self.attach(id);
    }

    pub fn icon_styled(&mut self, id: I, size: f32, tint: [f32; 4], pixel_art: bool) {
        let node = self
            .tree
            .new_leaf_with_context(
                Style {
                    size: size_px(size, size),
                    flex_shrink: 0.0,
                    ..Style::default()
                },
                Widget::Icon {
                    id,
                    size,
                    tint,
                    pixel_art,
                },
            )
            .expect("taffy icon allocation");
        self.attach(node);
    }

    pub fn custom(&mut self, style: Style, widget: C) {
        let node = self
            .tree
            .new_leaf_with_context(style, Widget::Custom(widget))
            .expect("taffy custom widget allocation");
        self.attach(node);
    }

    fn attach(&mut self, id: NodeId) {
        if let Some(&parent) = self.stack.last() {
            self.tree
                .add_child(parent, id)
                .expect("taffy add_child must succeed");
        } else {
            debug_assert!(self.root.is_none(), "Ui expects a single root container");
            self.root = Some(id);
        }
    }
}

impl<A, H, M, I, C> Ui<'_, A, H, M, I, C>
where
    A: Copy,
    H: Copy,
    M: Copy + Eq + From<A>,
    I: Copy + Eq + Hash + Debug,
    C: CustomWidget,
{
    /// Computes flexbox layout via Taffy and emits GPU commands + click actions in one walk.
    pub fn finish(
        mut self,
        vp_w: f32,
        vp_h: f32,
        pass: &mut LayoutPass<'_, A, M, I>,
        mut emit_custom: impl FnMut(&C, NodeState, &mut LayoutPass<'_, A, M, I>),
    ) -> Option<HoveredTarget<H>> {
        let root = self.root?;
        self.solve_mut(root, vp_w, vp_h, pass);
        let mut hovered = None;
        emit_node(
            self.tree,
            root,
            WalkState::default(),
            pass,
            self.text_cache,
            &mut hovered,
            &mut emit_custom,
        );
        hovered
    }

    /// Solves a floating overlay subtree sized to fit inside `(max_w, max_h)` and emits it at
    /// `anchor(solved_w, solved_h)`.
    pub fn finish_floating(
        self,
        max_w: f32,
        max_h: f32,
        pass: &mut LayoutPass<'_, A, M, I>,
        anchor: impl FnOnce(f32, f32) -> [f32; 2],
        emit_custom: impl FnMut(&C, NodeState, &mut LayoutPass<'_, A, M, I>),
    ) {
        self.finish_floating_clipped(max_w, max_h, 0, pass, anchor, emit_custom);
    }

    pub fn finish_floating_clipped(
        mut self,
        max_w: f32,
        max_h: f32,
        clip_index: u16,
        pass: &mut LayoutPass<'_, A, M, I>,
        anchor: impl FnOnce(f32, f32) -> [f32; 2],
        mut emit_custom: impl FnMut(&C, NodeState, &mut LayoutPass<'_, A, M, I>),
    ) {
        let Some(root) = self.root else {
            return;
        };
        self.solve_mut(root, max_w, max_h, pass);
        let solved = self.tree.layout(root).expect("solved floating layout").size;
        let origin = anchor(solved.width, solved.height);
        let mut ignored = None;
        emit_node(
            self.tree,
            root,
            WalkState {
                origin,
                clip_index,
                ..WalkState::default()
            },
            pass,
            self.text_cache,
            &mut ignored,
            &mut emit_custom,
        );
    }

    fn solve_mut(
        &mut self,
        root: NodeId,
        avail_w: f32,
        avail_h: f32,
        pass: &LayoutPass<'_, A, M, I>,
    ) {
        let scale = pass.scale;
        let glyphs = &*pass.glyphs;
        let text_cache = &mut *self.text_cache;
        self.tree
            .compute_layout_with_measure(
                root,
                Size {
                    width: AvailableSpace::Definite(avail_w),
                    height: AvailableSpace::Definite(avail_h),
                },
                |inputs, _node_id, node_ctx, style| {
                    taffy::compute_leaf_layout(
                        inputs,
                        style,
                        |_val, _basis| 0.0,
                        |known_dims, avail_space| match node_ctx {
                            Some(Widget::Text(text)) => measure_text_leaf(
                                glyphs,
                                text_cache,
                                text,
                                scale,
                                known_dims,
                                avail_space,
                            ),
                            Some(Widget::Icon { size, .. }) => Size {
                                width: known_dims.width.unwrap_or(*size),
                                height: known_dims.height.unwrap_or(*size),
                            },
                            Some(Widget::Custom(custom)) => {
                                let [iw, ih] = custom.intrinsic_size().unwrap_or([0.0, 0.0]);
                                Size {
                                    width: known_dims.width.unwrap_or(iw),
                                    height: known_dims.height.unwrap_or(ih),
                                }
                            }
                            _ => Size::ZERO,
                        },
                    )
                },
            )
            .expect("taffy layout compute");
    }
}

#[derive(Clone, Copy)]
struct WalkState {
    origin: [f32; 2],
    parent_hovered: bool,
    panel_rect: Option<LogicalRect>,
    child_scale: f32,
    child_scale_center: [f32; 2],
    child_lift_y: f32,
    vertical_recenter_in: Option<LogicalRect>,
    clip_index: u16,
    in_scrollable: bool,
}

impl Default for WalkState {
    fn default() -> Self {
        Self {
            origin: [0.0, 0.0],
            parent_hovered: false,
            panel_rect: None,
            child_scale: 1.0,
            child_scale_center: [0.0, 0.0],
            child_lift_y: 0.0,
            vertical_recenter_in: None,
            clip_index: 0,
            in_scrollable: false,
        }
    }
}

fn measure_text_leaf(
    glyphs: &GlyphAtlas,
    text_cache: &mut TextLayoutCache,
    text: &TextProps,
    scale: f32,
    known_dims: Size<Option<f32>>,
    avail_space: Size<AvailableSpace>,
) -> Size<f32> {
    let font_px = text.size * scale;
    let line_h = glyphs.line_height(text.font, font_px) / scale;
    let max_w = match (known_dims.width, avail_space.width) {
        (Some(w), _) => Some(w),
        (None, AvailableSpace::Definite(w)) => Some(w),
        (None, AvailableSpace::MinContent) => {
            let widest_word = text
                .content
                .split_whitespace()
                .map(|w| glyphs.measure_width(text.font, w, font_px) / scale)
                .fold(0.0_f32, f32::max);
            Some(widest_word.max(1.0))
        }
        (None, AvailableSpace::MaxContent) => None,
    };

    let (lines, measured_w_px) = text_cache.wrap_cached(
        glyphs,
        text.font,
        &text.content,
        font_px,
        max_w.map(|w| ((w + 0.25) * scale).max(1.0)),
    );
    let measured_w = measured_w_px / scale;
    let line_count = lines.len().max(1);
    let measured_h = if line_count == 1 {
        line_h
    } else {
        line_count as f32 * line_h + (line_count - 1) as f32 * 2.0
    };

    Size {
        width: known_dims.width.unwrap_or((measured_w + 0.05).ceil()),
        height: known_dims.height.unwrap_or(measured_h.ceil()),
    }
}

fn emit_node<A, H, M, I, C>(
    tree: &TaffyTree<Widget<A, H, M, I, C>>,
    id: NodeId,
    state: WalkState,
    pass: &mut LayoutPass<'_, A, M, I>,
    text_cache: &mut TextLayoutCache,
    hovered_target: &mut Option<HoveredTarget<H>>,
    emit_custom: &mut impl FnMut(&C, NodeState, &mut LayoutPass<'_, A, M, I>),
) where
    A: Copy,
    H: Copy,
    M: Copy + Eq + From<A>,
    I: Copy + Eq + Hash + Debug,
{
    let layout = *tree.layout(id).expect("solved layout");
    let raw_rect = LogicalRect {
        x: state.origin[0] + layout.location.x,
        y: state.origin[1] + layout.location.y,
        w: layout.size.width,
        h: layout.size.height,
    };

    let mut rect = if (state.child_scale - 1.0).abs() > 1e-4 || state.child_lift_y.abs() > 1e-4 {
        let [cx, cy] = state.child_scale_center;
        let s = state.child_scale;
        LogicalRect {
            x: cx + (raw_rect.x - cx) * s,
            y: cy + (raw_rect.y - cy) * s + state.child_lift_y,
            w: raw_rect.w * s,
            h: raw_rect.h * s,
        }
    } else {
        raw_rect
    };
    if let Some(parent_rect) = state.vertical_recenter_in {
        rect.y = parent_rect.y + (parent_rect.h - rect.h) * 0.5;
    }

    let Some(widget) = tree.get_node_context(id) else {
        return;
    };

    match widget {
        Widget::Box(props) => {
            if props.reveal_on_parent_hover && !state.parent_hovered {
                return;
            }
            if let Some(action) = props.action {
                pass.action_rects
                    .push((action, [rect.x, rect.y, rect.w, rect.h]));
            }
            let pointer_over = pass.pointer_in_rect(rect, state.clip_index);
            if pointer_over && props.blocks_pointer {
                *pass.pointer_captured = true;
            }
            let hovered = props.enabled && pointer_over;
            let motion_key = props.resolved_motion_key();
            if props.enabled
                && props.focusable
                && let Some(key) = motion_key
            {
                pass.focus.register(key);
            }
            let focused = props.enabled
                && props.focusable
                && motion_key.is_some_and(|k| pass.focus.is_focused(k));

            if hovered && let Some(action) = props.action {
                *pass.hovered_action = Some(action);
            }
            let mut dragging_self = false;
            if props.enabled
                && props.draggable
                && let Some(key) = motion_key
            {
                if hovered && pass.mouse_just_pressed {
                    pass.begin_drag(key, rect);
                }
                if pass.update_drag(key).is_some() {
                    dragging_self = true;
                }
            }
            if dragging_self && pass.mouse_down && !pass.mouse_just_released {
                pass.request_cursor(CursorIcon::Grabbing);
            } else if pointer_over {
                if let Some(cursor) = props.cursor {
                    pass.request_cursor(cursor);
                } else if props.enabled && props.draggable {
                    pass.request_cursor(CursorIcon::Grab);
                } else if props.enabled && props.action.is_some() {
                    pass.request_cursor(CursorIcon::Pointer);
                }
            }

            let pressed = (hovered && pass.mouse_down) || dragging_self;
            let clicked = hovered && pass.mouse_just_pressed;
            let activated = focused && pass.key_activate;

            if (clicked || activated)
                && let Some(action) = props.action
            {
                pass.actions.push(action);
            }
            if let Some(action) = props.outside_click_action
                && pass.mouse_just_pressed
                && pass.cursor_logical.is_some_and(|p| !rect.contains(p))
            {
                pass.actions.push(action);
            }
            if pointer_over && let Some(hint) = props.hover_hint {
                *hovered_target = Some(HoveredTarget {
                    hint,
                    rect,
                    panel_rect: state.panel_rect,
                });
            }

            let highlighted = hovered || focused;
            let (base_scale, base_lift) = props.base_transform.unwrap_or((1.0, 0.0));
            let (target_scale, target_lift) = match (props.motion, pressed, highlighted) {
                (Some(m), true, _) => (m.press_scale, m.press_lift),
                (Some(m), false, true) => (m.hover_scale, m.hover_lift),
                _ => (1.0, 0.0),
            };
            let (hover_scale, hover_lift) = if props.motion.is_some()
                && let Some(key) = motion_key
            {
                pass.motion.resolve(key, target_scale, target_lift, pass.dt)
            } else {
                (target_scale, target_lift)
            };
            let motion_scale = base_scale * hover_scale;
            let motion_lift = base_lift + hover_lift;
            let draw_rect = rect.scaled_around_center(motion_scale, motion_lift);
            if let Some(sh) = props.shadow {
                let hover_t = props
                    .motion
                    .filter(|m| m.hover_scale > 1.001)
                    .map_or(0.0, |m| {
                        ((hover_scale - 1.0) / (m.hover_scale - 1.0)).clamp(0.0, 1.0)
                    });
                let shadow_radius = if props.is_circle {
                    draw_rect.w.min(draw_rect.h) * 0.5
                } else {
                    props.radius * motion_scale
                };
                emit_soft_shadow(
                    pass.commands,
                    SoftShadowOptions {
                        rect: draw_rect,
                        radius: shadow_radius,
                        blur: sh.blur + 6.0 * hover_t,
                        offset_y: sh.offset_y + 6.0 * hover_t,
                        color: sh.color,
                        clip_index: state.clip_index,
                        scale: pass.scale,
                        viewport_logical: pass.vp_logical,
                    },
                );
                if let Some(rim_color) = sh.hover_rim
                    && hover_t > 0.02
                    && sh.hover_rim_px > 0.0
                {
                    let rim = sh.hover_rim_px * hover_t;
                    let s = pass.scale;
                    pass.commands.push(GpuCommand {
                        rect: [
                            (draw_rect.x - rim) * s,
                            (draw_rect.y - rim) * s,
                            (draw_rect.w + rim * 2.0) * s,
                            (draw_rect.h + rim * 2.0) * s,
                        ],
                        fill: [
                            rim_color[0],
                            rim_color[1],
                            rim_color[2],
                            rim_color[3] * hover_t,
                        ],
                        extra: [0.0; 4],
                        p0: (shadow_radius + rim) * s,
                        p1: 0.0,
                        flags: pack_cmd_flags(KIND_ROUNDED_RECT, state.clip_index, 0, 0),
                        aux_rgba: 0,
                    });
                }
            }
            let fill = if pressed {
                props.press_fill.or(props.hover_fill).or(props.fill)
            } else if highlighted {
                props.hover_fill.or(props.fill)
            } else {
                props.fill
            };
            let border_color = if focused {
                props
                    .focus_border_color
                    .or(props.hover_border_color)
                    .unwrap_or(props.border_color)
            } else if hovered {
                props.hover_border_color.unwrap_or(props.border_color)
            } else {
                props.border_color
            };

            if let Some(uv) = props.cover_image_uv {
                let s = pass.scale;
                pass.commands.push(GpuCommand {
                    rect: [
                        draw_rect.x * s,
                        draw_rect.y * s,
                        draw_rect.w * s,
                        draw_rect.h * s,
                    ],
                    fill: WHITE,
                    extra: uv,
                    p0: 0.0,
                    p1: 0.0,
                    flags: pack_cmd_flags(KIND_IMAGE, state.clip_index, 0, 0),
                    aux_rgba: 0,
                });
            } else {
                #[cfg(feature = "game-primitives")]
                let emitted_badge = if let Some(shape) = props.badge_shape {
                    let s = pass.scale;
                    pass.commands.push(GpuCommand {
                        rect: [
                            draw_rect.x * s,
                            draw_rect.y * s,
                            draw_rect.w * s,
                            draw_rect.h * s,
                        ],
                        fill: fill.unwrap_or([0.0; 4]),
                        extra: border_color,
                        p0: shape.encode_p0(),
                        p1: props.border * motion_scale * s,
                        flags: pack_cmd_flags(KIND_BADGE_SHAPE, state.clip_index, 0, 0),
                        aux_rgba: 0,
                    });
                    true
                } else {
                    false
                };
                #[cfg(not(feature = "game-primitives"))]
                let emitted_badge = false;

                if !emitted_badge && (fill.is_some() || props.border > 0.0) {
                    let s = pass.scale;
                    let kind = if props.is_circle {
                        KIND_CIRCLE
                    } else {
                        KIND_ROUNDED_RECT
                    };
                    #[cfg(feature = "game-primitives")]
                    let extra_bits = if props.surface_shade {
                        FLAG_SURFACE_SHADE
                    } else {
                        0
                    };
                    #[cfg(not(feature = "game-primitives"))]
                    let extra_bits = 0;
                    pass.commands.push(GpuCommand {
                        rect: [
                            draw_rect.x * s,
                            draw_rect.y * s,
                            draw_rect.w * s,
                            draw_rect.h * s,
                        ],
                        fill: fill.unwrap_or([0.0; 4]),
                        extra: border_color,
                        p0: props.radius * motion_scale * s,
                        p1: props.border * motion_scale * s,
                        flags: pack_cmd_flags(kind, state.clip_index, 0, extra_bits),
                        aux_rgba: 0,
                    });
                }
            }

            let children = tree.children(id).expect("taffy children");
            let mut child_clip_index = state.clip_index;
            let mut scroll_offset_y = 0.0_f32;
            let mut scrollbar_thumb: Option<(f32, f32)> = None;
            let mut child_in_scrollable = state.in_scrollable;
            if props.scroll_vertical {
                let content_h = children
                    .iter()
                    .map(|&cid| {
                        let cl = tree.layout(cid).expect("child layout");
                        cl.location.y + cl.size.height
                    })
                    .fold(0.0_f32, f32::max)
                    + layout.padding.bottom;
                let max_scroll = (content_h - rect.h).max(0.0);
                *pass.scroll_y = (*pass.scroll_y - pass.scroll_delta_px).clamp(0.0, max_scroll);
                scroll_offset_y = *pass.scroll_y;
                if max_scroll > 0.5 && content_h > 0.0 {
                    child_in_scrollable = true;
                    let thumb_h = ((rect.h / content_h) * rect.h).clamp(28.0, rect.h);
                    let thumb_y = (scroll_offset_y / max_scroll) * (rect.h - thumb_h);
                    scrollbar_thumb = Some((thumb_y, thumb_h));
                }
            }
            if (props.scroll_vertical || props.clip_children)
                && pass.clip_rects.len() < MAX_CLIP_RECTS
            {
                let s = pass.scale;
                let mut clip = [rect.x * s, rect.y * s, rect.w * s, rect.h * s];
                if state.clip_index > 0 {
                    let parent = pass.clip_rects[usize::from(state.clip_index - 1)];
                    let x0 = clip[0].max(parent[0]);
                    let y0 = clip[1].max(parent[1]);
                    let x1 = (clip[0] + clip[2]).min(parent[0] + parent[2]);
                    let y1 = (clip[1] + clip[3]).min(parent[1] + parent[3]);
                    clip = [x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)];
                }
                pass.clip_rects.push(clip);
                pass.clip_radii.push((props.radius * s).max(0.0));
                child_clip_index = pass.clip_rects.len() as u16;
            }

            let hides_child_when_idle = !pointer_over
                && children.iter().any(|&cid| {
                    matches!(
                        tree.get_node_context(cid),
                        Some(Widget::Box(b)) if b.reveal_on_parent_hover
                    )
                });
            let child_scale_center = if (motion_scale - 1.0).abs() > 1e-4 {
                [rect.x + rect.w * 0.5, rect.y + rect.h * 0.5]
            } else {
                state.child_scale_center
            };
            let next_state = WalkState {
                origin: [0.0, 0.0],
                parent_hovered: pointer_over,
                panel_rect: if props.is_panel {
                    Some(draw_rect)
                } else {
                    state.panel_rect
                },
                child_scale: state.child_scale * motion_scale,
                child_scale_center,
                child_lift_y: state.child_lift_y + motion_lift,
                vertical_recenter_in: hides_child_when_idle.then_some(draw_rect),
                clip_index: child_clip_index,
                in_scrollable: child_in_scrollable,
            };
            let child_origin = [raw_rect.x, raw_rect.y - scroll_offset_y];
            let mut deferred_z_top = Vec::new();
            let mut deferred_elevated = Vec::new();
            let mut deferred_hovered = None;
            for child in children {
                let child_l = *tree.layout(child).expect("child layout");
                let child_r = LogicalRect {
                    x: child_origin[0] + child_l.location.x,
                    y: child_origin[1] + child_l.location.y,
                    w: child_l.size.width,
                    h: child_l.size.height,
                };
                let (is_z_top, has_motion, is_elevated) = match tree.get_node_context(child) {
                    Some(Widget::Box(b)) => (
                        b.z_top,
                        b.motion.is_some(),
                        b.motion.is_some()
                            && b.resolved_motion_key()
                                .is_some_and(|k| pass.motion.is_elevated(k)),
                    ),
                    _ => (false, false, false),
                };
                let lift_top = deferred_hovered.is_none()
                    && has_motion
                    && pass.pointer_in_rect(child_r, child_clip_index);
                if lift_top {
                    deferred_hovered = Some(child);
                } else if is_elevated {
                    deferred_elevated.push(child);
                } else if is_z_top {
                    deferred_z_top.push(child);
                } else {
                    emit_node(
                        tree,
                        child,
                        WalkState {
                            origin: child_origin,
                            ..next_state
                        },
                        pass,
                        text_cache,
                        hovered_target,
                        emit_custom,
                    );
                }
            }
            for child in deferred_z_top {
                emit_node(
                    tree,
                    child,
                    WalkState {
                        origin: child_origin,
                        ..next_state
                    },
                    pass,
                    text_cache,
                    hovered_target,
                    emit_custom,
                );
            }
            for child in deferred_elevated {
                emit_node(
                    tree,
                    child,
                    WalkState {
                        origin: child_origin,
                        ..next_state
                    },
                    pass,
                    text_cache,
                    hovered_target,
                    emit_custom,
                );
            }
            if let Some(child) = deferred_hovered {
                emit_node(
                    tree,
                    child,
                    WalkState {
                        origin: child_origin,
                        ..next_state
                    },
                    pass,
                    text_cache,
                    hovered_target,
                    emit_custom,
                );
            }
            if let Some((thumb_y, thumb_h)) = scrollbar_thumb {
                let s = pass.scale;
                let bar_w = 4.0;
                let bar_x = rect.x + rect.w - bar_w - 2.0;
                let sb_flags = pack_cmd_flags(KIND_ROUNDED_RECT, state.clip_index, 0, 0);
                pass.commands.push(GpuCommand {
                    rect: [bar_x * s, rect.y * s, bar_w * s, rect.h * s],
                    fill: pass.scrollbar_theme.track,
                    extra: [0.0; 4],
                    p0: 2.0 * s,
                    p1: 0.0,
                    flags: sb_flags,
                    aux_rgba: 0,
                });
                pass.commands.push(GpuCommand {
                    rect: [bar_x * s, (rect.y + thumb_y) * s, bar_w * s, thumb_h * s],
                    fill: pass.scrollbar_theme.thumb,
                    extra: [0.0; 4],
                    p0: 2.0 * s,
                    p1: 0.0,
                    flags: sb_flags,
                    aux_rgba: 0,
                });
            }
        }
        Widget::Text(text) => {
            let s = pass.scale;
            let base_font_px = text.size * s;
            let font_px = base_font_px * state.child_scale;
            // Wrap at the unscaled base layout width so hover/press motion keeps line breaks
            // locked and hits `TextLayoutCache` on every animation frame without jitter.
            let (lines, _) = text_cache.wrap_cached(
                pass.glyphs,
                text.font,
                &text.content,
                base_font_px,
                Some(((raw_rect.w + 0.25) * s).max(1.0)),
            );
            let line_h = pass.glyphs.line_height(text.font, font_px) / s;
            let scaled_shadow = text.shadow.map(|sh| sh.scaled(s * state.child_scale));
            let mut y = rect.y;
            for line in lines.iter().copied() {
                let slice = &text.content[line.start..line.end];
                let line_w = (line.width_px / s) * state.child_scale;
                let x = if text.centered {
                    rect.x + (rect.w - line_w) * 0.5
                } else {
                    rect.x
                };
                pass.glyphs.emit_text(
                    pass.commands,
                    slice,
                    crate::atlas::TextEmitOptions {
                        font_id: text.font,
                        origin_x_px: x * s,
                        origin_y_px: y * s,
                        size_px: font_px,
                        color_linear: text.color,
                        clip_index: state.clip_index,
                        shadow: scaled_shadow,
                    },
                );
                y += line_h + 2.0 * state.child_scale;
            }
        }
        Widget::Icon {
            id,
            size,
            tint,
            pixel_art,
        } => {
            let Some(ir) = pass.icons.rect(*id) else {
                return;
            };
            let s = pass.scale;
            let draw_sz = size * state.child_scale;
            let filter_mode = if *pixel_art { 0.0 } else { 1.0 };
            pass.commands.push(GpuCommand {
                rect: [rect.x * s, rect.y * s, draw_sz * s, draw_sz * s],
                fill: *tint,
                extra: [ir.x as f32, ir.y as f32, ir.w as f32, ir.h as f32],
                p0: filter_mode,
                p1: 0.0,
                flags: pack_cmd_flags(KIND_ICON, state.clip_index, 0, 0),
                aux_rgba: 0,
            });
        }
        Widget::Custom(custom) => {
            emit_custom(
                custom,
                NodeState {
                    rect,
                    child_scale: state.child_scale,
                    clip_index: state.clip_index,
                    in_scrollable: state.in_scrollable,
                },
                pass,
            );
        }
    }
}

/// Options for emitting an analytical soft rounded-box shadow via [`emit_soft_shadow`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftShadowOptions {
    pub rect: LogicalRect,
    pub radius: f32,
    pub blur: f32,
    pub offset_y: f32,
    pub color: [f32; 4],
    pub clip_index: u16,
    pub scale: f32,
    pub viewport_logical: [f32; 2],
}

pub fn emit_soft_shadow(commands: &mut Vec<GpuCommand>, options: SoftShadowOptions) {
    let SoftShadowOptions {
        rect,
        radius,
        blur,
        offset_y,
        color,
        clip_index,
        scale,
        viewport_logical: vp_logical,
    } = options;
    if color[3] <= 0.004 || blur <= 0.0 || rect.w <= 0.0 || rect.h <= 0.0 {
        return;
    }
    let hw = rect.w * 0.5;
    let hh = rect.h * 0.5;
    let cx = rect.x + hw;
    let cy = rect.y + hh + offset_y;
    let eff_blur = if clip_index == 0 {
        let avail = (cx - hw)
            .min(cy - hh)
            .min(vp_logical[0] - (cx + hw))
            .min(vp_logical[1] - (cy + hh));
        blur.min((avail - 2.5 / scale).max(0.0))
    } else {
        blur
    };
    if eff_blur < 1.25 {
        return;
    }
    let blur_px = eff_blur * scale;
    let pad_px = blur_px + 2.0;
    let hw_px = hw * scale;
    let hh_px = hh * scale;
    commands.push(GpuCommand {
        rect: [
            cx * scale - hw_px - pad_px,
            cy * scale - hh_px - pad_px,
            (hw_px + pad_px) * 2.0,
            (hh_px + pad_px) * 2.0,
        ],
        fill: color,
        extra: [hw_px, hh_px, radius * scale, 0.0],
        p0: blur_px,
        p1: 0.0,
        flags: pack_cmd_flags(KIND_SOFT_SHADOW, clip_index, 0, 0),
        aux_rgba: 0,
    });
}

pub fn rotated_aabb(
    center_px: [f32; 2],
    hw_px: f32,
    hh_px: f32,
    angle: f32,
    pad_px: f32,
) -> [f32; 4] {
    let ca = angle.cos().abs();
    let sa = angle.sin().abs();
    let ex = hw_px * ca + hh_px * sa + pad_px;
    let ey = hw_px * sa + hh_px * ca + pad_px;
    [center_px[0] - ex, center_px[1] - ey, ex * 2.0, ey * 2.0]
}

pub fn size_full() -> Size<Dimension> {
    Size {
        width: percent(1.0),
        height: percent(1.0),
    }
}

pub fn size_px(w: f32, h: f32) -> Size<Dimension> {
    Size {
        width: length(w),
        height: length(h),
    }
}

pub fn pad_all(v: f32) -> Rect<LengthPercentage> {
    Rect::length(v)
}

pub fn pad_xy(x: f32, y: f32) -> Rect<LengthPercentage> {
    Rect {
        left: length(x),
        right: length(x),
        top: length(y),
        bottom: length(y),
    }
}

pub fn gap_xy(x: f32, y: f32) -> Size<LengthPercentage> {
    Size {
        width: length(x),
        height: length(y),
    }
}

pub fn margin_top(v: f32) -> Rect<LengthPercentageAuto> {
    Rect {
        left: length(0.0),
        right: length(0.0),
        top: length(v),
        bottom: length(0.0),
    }
}
