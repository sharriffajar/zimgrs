#![forbid(unsafe_code)]

//! Core HDR colorspace, scaling, and dithering engine for `zimgrs`.

pub mod colorspace;
pub mod depth;
pub mod dither;
pub mod format;
pub mod graph;
pub mod pipeline;
pub mod resample;

pub use colorspace::{
    convert_colorspace, from_linear, gamut_matrix, rgb_to_xyz_matrix, rgb_to_yuv, to_linear,
    yuv_to_rgb, ColorspaceParams,
};
pub use depth::{f16_to_f32, f32_to_f16, pack_plane, range_params, unpack_plane};
pub use dither::{pack_plane_dithered, pack_plane_dithered_into};
pub use format::{
    ChromaLocation, ColorFamily, ColorPrimaries, DitherType, Error, ImageFormat,
    MatrixCoefficients, PackedImage, PixelRange, PixelType, PlaneF32, ResampleFilter, Result,
    TransferCharacteristics,
};
pub use graph::{CompiledGraph, ScratchPool};
pub use pipeline::{process_image, ActiveRegion, PipelineParams};
pub use resample::{
    eval_kernel, filter_support, resample_horizontal, resample_plane_2d,
    resample_plane_2d_region, resample_vertical, FilterWeights, WeightRow,
};

/// Version string reported by `zimgrs`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
