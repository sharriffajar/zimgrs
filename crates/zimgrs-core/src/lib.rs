#![forbid(unsafe_code)]

//! Core HDR colorspace, scaling, and dithering abstractions for `zimgrs`.

/// Supported sample types matching `zimg_pixel_type_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelType {
    Byte,
    Word,
    Half,
    Float,
}

/// Supported resampling kernels matching `zimg_resample_filter_e`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleFilter {
    Point,
    Bilinear,
    Bicubic,
    Spline16,
    Spline36,
    Spline64,
    Lanczos,
}

/// Version string reported by `zimgrs`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
