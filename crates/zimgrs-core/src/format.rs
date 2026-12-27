//! Image format descriptions, enums matching `zimg`, and error types.

use std::fmt;

/// Error type returned by `zimgrs-core` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidFormat(&'static str),
    Unsupported(&'static str),
    BufferTooSmall { expected: usize, actual: usize },
    PlaneCountMismatch { expected: usize, actual: usize },
    DimensionMismatch(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidFormat(msg) => write!(f, "invalid image format: {msg}"),
            Error::Unsupported(msg) => write!(f, "unsupported operation: {msg}"),
            Error::BufferTooSmall { expected, actual } => {
                write!(f, "buffer too small: expected at least {expected} bytes, got {actual}")
            }
            Error::PlaneCountMismatch { expected, actual } => {
                write!(f, "plane count mismatch: expected {expected}, got {actual}")
            }
            Error::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Supported sample types matching `zimg_pixel_type_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelType {
    Byte,
    Word,
    Half,
    Float,
}

impl PixelType {
    /// Size in bytes of a single sample.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            PixelType::Byte => 1,
            PixelType::Word | PixelType::Half => 2,
            PixelType::Float => 4,
        }
    }

    /// Default bit depth for this pixel type.
    #[inline]
    pub const fn default_depth(self) -> u32 {
        match self {
            PixelType::Byte => 8,
            PixelType::Word | PixelType::Half => 16,
            PixelType::Float => 32,
        }
    }

    /// Whether this pixel type represents integer samples.
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(self, PixelType::Byte | PixelType::Word)
    }
}

/// Sample range matching `zimg_pixel_range_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PixelRange {
    #[default]
    Limited,
    Full,
}

/// Color family matching `zimg_color_family_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ColorFamily {
    Grey,
    Rgb,
    #[default]
    Yuv,
}

impl ColorFamily {
    /// Number of planes used by this color family.
    #[inline]
    pub const fn plane_count(self) -> usize {
        match self {
            ColorFamily::Grey => 1,
            ColorFamily::Rgb | ColorFamily::Yuv => 3,
        }
    }
}

/// Chroma siting matching `zimg_chroma_location_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ChromaLocation {
    /// MPEG-2/4 / H.264 / H.265 default: horizontally aligned with left luma column, vertically centered.
    #[default]
    Left,
    /// MPEG-1 / JPEG: centered horizontally and vertically.
    Center,
    /// UHD / BT.2020: aligned with top-left luma sample.
    TopLeft,
    /// Centered horizontally, aligned with top luma row.
    Top,
    /// Aligned with bottom-left luma sample.
    BottomLeft,
    /// Centered horizontally, aligned with bottom luma row.
    Bottom,
}

impl ChromaLocation {
    /// Returns the chroma sample center offset `(x, y)` in luma sample coordinates
    /// for a given `(subsample_w, subsample_h)` log2 shift.
    ///
    /// A value of `0.0` means the chroma sample sits directly on top of the
    /// even-indexed luma sample. Positive values shift right / down.
    pub fn offset_in_luma(self, subsample_w: u32, subsample_h: u32) -> (f64, f64) {
        let x = if subsample_w == 0 {
            0.0
        } else {
            match self {
                ChromaLocation::Left | ChromaLocation::TopLeft | ChromaLocation::BottomLeft => 0.0,
                ChromaLocation::Center | ChromaLocation::Top | ChromaLocation::Bottom => {
                    0.5 * ((1u32 << subsample_w) - 1) as f64
                }
            }
        };
        let y = if subsample_h == 0 {
            0.0
        } else {
            match self {
                ChromaLocation::TopLeft | ChromaLocation::Top => 0.0,
                ChromaLocation::Left | ChromaLocation::Center => {
                    0.5 * ((1u32 << subsample_h) - 1) as f64
                }
                ChromaLocation::BottomLeft | ChromaLocation::Bottom => {
                    ((1u32 << subsample_h) - 1) as f64
                }
            }
        };
        (x, y)
    }
}

/// Matrix coefficients matching `zimg_matrix_coefficients_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MatrixCoefficients {
    Rgb,
    #[default]
    Bt709,
    Unspecified,
    Bt470bg,
    Smpte170m,
    Ycgco,
    Bt2020Ncl,
    Bt2020Cl,
    Ictcp,
}

/// Transfer characteristics matching `zimg_transfer_characteristics_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TransferCharacteristics {
    #[default]
    Bt709,
    Unspecified,
    Bt470m,
    Bt470bg,
    Bt601,
    Smpte240m,
    Linear,
    Iec61966_2_1,
    Bt2020_10,
    Bt2020_12,
    St2084,
    StdB67,
}

/// Color primaries matching `zimg_color_primaries_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ColorPrimaries {
    #[default]
    Bt709,
    Unspecified,
    Bt470m,
    Bt470bg,
    Smpte170m,
    Smpte240m,
    Bt2020,
    St431_2,
    St432_1,
}

/// Supported resampling kernels matching `zimg_resample_filter_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ResampleFilter {
    Point,
    Bilinear,
    #[default]
    Bicubic,
    Spline16,
    Spline36,
    Spline64,
    Lanczos,
}

/// Dithering algorithm matching `zimg_dither_type_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DitherType {
    #[default]
    None,
    Ordered,
    Random,
    ErrorDiffusion,
}

/// Complete image format specification matching `zimg_image_format`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageFormat {
    pub width: usize,
    pub height: usize,
    pub pixel_type: PixelType,
    pub depth: u32,
    pub pixel_range: PixelRange,
    pub color_family: ColorFamily,
    pub subsample_w: u32,
    pub subsample_h: u32,
    pub chroma_location: ChromaLocation,
    pub matrix_coefficients: MatrixCoefficients,
    pub transfer_characteristics: TransferCharacteristics,
    pub color_primaries: ColorPrimaries,
    /// Reference peak luminance in cd/m^2 (nits). Default is 100.0 for SDR, 1000.0 for HLG, etc.
    pub nominal_peak_luminance: f64,
}

impl ImageFormat {
    /// Creates a standard YUV format with sensible defaults (BT.709 limited, left chroma siting).
    pub fn new(width: usize, height: usize, pixel_type: PixelType) -> Self {
        Self {
            width,
            height,
            pixel_type,
            depth: pixel_type.default_depth(),
            pixel_range: if pixel_type.is_integer() {
                PixelRange::Limited
            } else {
                PixelRange::Full
            },
            color_family: ColorFamily::Yuv,
            subsample_w: 0,
            subsample_h: 0,
            chroma_location: ChromaLocation::Left,
            matrix_coefficients: MatrixCoefficients::Bt709,
            transfer_characteristics: TransferCharacteristics::Bt709,
            color_primaries: ColorPrimaries::Bt709,
            nominal_peak_luminance: 100.0,
        }
    }

    /// Creates a standard RGB format with full range and identity matrix.
    pub fn new_rgb(width: usize, height: usize, pixel_type: PixelType) -> Self {
        Self {
            color_family: ColorFamily::Rgb,
            pixel_range: PixelRange::Full,
            matrix_coefficients: MatrixCoefficients::Rgb,
            ..Self::new(width, height, pixel_type)
        }
    }

    /// Validates format invariants.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::InvalidFormat("width and height must be > 0"));
        }
        if self.subsample_w > 2 || self.subsample_h > 2 {
            return Err(Error::InvalidFormat("chroma subsampling log2 must be <= 2"));
        }
        if self.color_family != ColorFamily::Yuv && (self.subsample_w != 0 || self.subsample_h != 0)
        {
            return Err(Error::InvalidFormat("only YUV formats may be subsampled"));
        }
        let sw = 1usize << self.subsample_w;
        let sh = 1usize << self.subsample_h;
        if self.width % sw != 0 || self.height % sh != 0 {
            return Err(Error::InvalidFormat(
                "dimensions must be divisible by chroma subsampling factors",
            ));
        }
        match self.pixel_type {
            PixelType::Byte if self.depth == 0 || self.depth > 8 => {
                return Err(Error::InvalidFormat("Byte depth must be in 1..=8"));
            }
            PixelType::Word if self.depth == 0 || self.depth > 16 => {
                return Err(Error::InvalidFormat("Word depth must be in 1..=16"));
            }
            _ => {}
        }
        if !self.nominal_peak_luminance.is_finite() || self.nominal_peak_luminance <= 0.0 {
            return Err(Error::InvalidFormat(
                "nominal_peak_luminance must be finite and > 0",
            ));
        }
        Ok(())
    }

    /// Dimensions `(width, height)` for plane index `p` (0 = Y/R, 1 = U/G, 2 = V/B).
    pub fn plane_dimensions(&self, plane: usize) -> (usize, usize) {
        if self.color_family == ColorFamily::Yuv && plane > 0 {
            (self.width >> self.subsample_w, self.height >> self.subsample_h)
        } else {
            (self.width, self.height)
        }
    }

    /// Returns whether plane index `p` is a chroma plane (U/V in YUV).
    #[inline]
    pub const fn is_chroma_plane(&self, plane: usize) -> bool {
        matches!(self.color_family, ColorFamily::Yuv) && plane > 0
    }
}

/// Owned 2D single-channel floating-point plane (`f32`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneF32 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl PlaneF32 {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height],
        }
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[f32] {
        let start = y * self.width;
        &self.data[start..start + self.width]
    }

    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        let start = y * self.width;
        &mut self.data[start..start + self.width]
    }
}

/// Packed byte-oriented planar image buffer matching `ImageFormat`.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedImage {
    pub format: ImageFormat,
    /// One byte vector per plane (1 for Grey, 3 for RGB/YUV), tightly packed in native endianness.
    pub planes: Vec<Vec<u8>>,
}

impl PackedImage {
    pub fn new(format: ImageFormat) -> Result<Self> {
        format.validate()?;
        let bps = format.pixel_type.byte_size();
        let count = format.color_family.plane_count();
        let mut planes = Vec::with_capacity(count);
        for p in 0..count {
            let (w, h) = format.plane_dimensions(p);
            planes.push(vec![0u8; w * h * bps]);
        }
        Ok(Self { format, planes })
    }
}
