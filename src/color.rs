/// Linear RGBA color (`[r, g, b, a]` in `0.0..=1.0`), with compile-time sRGB and hex constructors.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color(pub [f32; 4]);

impl Color {
    pub const WHITE: Self = Self([1.0, 1.0, 1.0, 1.0]);
    pub const BLACK: Self = Self([0.0, 0.0, 0.0, 1.0]);
    pub const TRANSPARENT: Self = Self([0.0, 0.0, 0.0, 0.0]);

    /// Constructs a color directly from linear RGBA channels.
    #[inline]
    pub const fn from_linear(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self([r, g, b, a])
    }

    /// Converts an sRGB `[r, g, b, a]` color (each in `0.0..=1.0`) to linear RGBA at compile time.
    #[inline]
    pub const fn from_srgb(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self(srgb_const(r, g, b, a))
    }

    /// Converts an sRGB color with perceptual opacity `0.0..=1.0` to linear RGBA at compile time.
    ///
    /// Like [`Self::from_srgb`], except `opacity` is mapped via [`perceptual_alpha`] so dark
    /// scrims and translucent overlays dim bright backgrounds intuitively on sRGB targets.
    #[inline]
    pub const fn from_srgb_perceptual(r: f32, g: f32, b: f32, opacity: f32) -> Self {
        Self(srgb_const(r, g, b, perceptual_alpha(opacity)))
    }

    /// Converts 8-bit sRGB channels (`0..=255`) to linear RGBA at compile time.
    #[inline]
    pub const fn from_srgb_u8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self(srgb_const(
            r as f32 / 255.0,
            g as f32 / 255.0,
            b as f32 / 255.0,
            a as f32 / 255.0,
        ))
    }

    /// Converts a packed `0xRRGGBB` sRGB hex literal to opaque linear RGBA at compile time.
    #[inline]
    pub const fn from_hex(rgb: u32) -> Self {
        Self::from_srgb_u8(
            ((rgb >> 16) & 0xFF) as u8,
            ((rgb >> 8) & 0xFF) as u8,
            (rgb & 0xFF) as u8,
            255,
        )
    }

    /// Converts a packed `0xRRGGBBAA` sRGB hex literal to linear RGBA at compile time.
    #[inline]
    pub const fn from_hex_rgba(rgba: u32) -> Self {
        Self::from_srgb_u8(
            ((rgba >> 24) & 0xFF) as u8,
            ((rgba >> 16) & 0xFF) as u8,
            ((rgba >> 8) & 0xFF) as u8,
            (rgba & 0xFF) as u8,
        )
    }

    /// Returns this color with its alpha channel replaced by `alpha`.
    #[inline]
    pub const fn with_alpha(mut self, alpha: f32) -> Self {
        self.0[3] = alpha;
        self
    }

    /// Returns this color with its alpha channel set from a perceptual opacity (`0.0..=1.0`) via
    /// [`perceptual_alpha`].
    #[inline]
    pub const fn with_perceptual_alpha(mut self, opacity: f32) -> Self {
        self.0[3] = perceptual_alpha(opacity);
        self
    }

    /// Returns the alpha channel (`0.0..=1.0`).
    #[inline]
    pub const fn alpha(self) -> f32 {
        self.0[3]
    }

    /// Linearly interpolates each RGBA channel toward `other` by `t` (`0.0` = `self`, `1.0` = `other`).
    #[inline]
    pub const fn mix(self, other: Self, t: f32) -> Self {
        Self([
            self.0[0] + (other.0[0] - self.0[0]) * t,
            self.0[1] + (other.0[1] - self.0[1]) * t,
            self.0[2] + (other.0[2] - self.0[2]) * t,
            self.0[3] + (other.0[3] - self.0[3]) * t,
        ])
    }

    /// Returns the underlying linear RGBA `[r, g, b, a]` array.
    #[inline]
    pub const fn to_linear(self) -> [f32; 4] {
        self.0
    }
}

impl Default for Color {
    #[inline]
    fn default() -> Self {
        Self::TRANSPARENT
    }
}

impl From<[f32; 4]> for Color {
    #[inline]
    fn from(linear: [f32; 4]) -> Self {
        Self(linear)
    }
}

impl From<Color> for [f32; 4] {
    #[inline]
    fn from(color: Color) -> Self {
        color.0
    }
}

/// Opaque linear white (`[1.0, 1.0, 1.0, 1.0]`).
pub const WHITE: [f32; 4] = Color::WHITE.0;

const fn srgb_ch(c: f32) -> f32 {
    let c = c as f64;
    if c <= 0.04045 {
        (c / 12.92) as f32
    } else {
        // Exact IEC 61966-2-1 sRGB -> linear: ((c + 0.055) / 1.055)^2.4 = x^2 * (x^(1/5))^2.
        // For c > 0.04045, x is in (0.09, 1.0] so r = x^(1/5) lies in (0.618, 1.0];
        // 6 Newton iterations from 0.85 converge to full f64 precision.
        let x = (c + 0.055) / 1.055;
        let mut r = 0.85_f64;
        let mut i = 0;
        while i < 6 {
            let r2 = r * r;
            r = (4.0 * r + x / (r2 * r2)) * 0.2;
            i += 1;
        }
        (x * x * r * r) as f32
    }
}

/// Converts a perceptual (sRGB-space) opacity `0.0..=1.0` to the linear alpha that dims a white
/// background on an sRGB render target to `1.0 - opacity` perceived brightness.
///
/// Because `tiled-ui` composites in linear light onto sRGB surfaces, linear alpha `0.75` leaves a
/// bright scene at ~56% sRGB brightness, whereas `perceptual_alpha(0.75)` (~`0.949`) leaves it at
/// 25% sRGB brightness.
#[inline]
pub const fn perceptual_alpha(opacity: f32) -> f32 {
    if opacity <= 0.0 {
        0.0
    } else if opacity >= 1.0 {
        1.0
    } else {
        1.0 - srgb_ch(1.0 - opacity)
    }
}

/// Converts an sRGB `[r, g, b, a]` color (each in `0.0..=1.0`) to linear RGBA at compile time.
pub const fn srgb_const(r: f32, g: f32, b: f32, a: f32) -> [f32; 4] {
    [srgb_ch(r), srgb_ch(g), srgb_ch(b), a]
}

/// Returns `color` with its alpha channel replaced by `alpha`.
pub const fn with_alpha(mut color: [f32; 4], alpha: f32) -> [f32; 4] {
    color[3] = alpha;
    color
}

/// Converts an 8-bit sRGB channel to linear `0.0..=1.0`.
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = f32::from(v) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a linear `0.0..=1.0` channel to 8-bit sRGB.
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

/// Packs a linear RGBA color into little-endian sRGB RGBA8 (`unpack4x8unorm` layout) to preserve
/// perceptual shadow precision in 32 bits.
pub fn pack_linear_as_srgb_rgba8(linear: [f32; 4]) -> u32 {
    let r = u32::from(linear_to_srgb_u8(linear[0]));
    let g = u32::from(linear_to_srgb_u8(linear[1]));
    let b = u32::from(linear_to_srgb_u8(linear[2]));
    let a = (linear[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    r | (g << 8) | (b << 16) | (a << 24)
}
