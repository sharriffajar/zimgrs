//! End-to-end Fase 1 pure-Rust conversion pipeline tying together depth unpack,
//! chroma siting, colorspace/HDR transfer, separable resampling, and dithering.

use crate::colorspace::{convert_colorspace, ColorspaceParams};
use crate::depth::unpack_plane;
use crate::dither::pack_plane_dithered;
use crate::format::{
    ColorFamily, DitherType, Error, ImageFormat, PackedImage, PlaneF32, ResampleFilter, Result,
};
use crate::resample::{resample_plane_2d, resample_plane_2d_region_params};

/// Optional active sub-region in source luma coordinates (matches `zimg_image_format::active_region`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveRegion {
    pub left: f64,
    pub top: f64,
    pub width: f64,
    pub height: f64,
}

/// Configuration parameters for a `Pipeline`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineParams {
    pub resample_filter: ResampleFilter,
    pub resample_filter_uv: ResampleFilter,
    pub dither_type: DitherType,
    pub lanczos_taps: u32,
    pub bicubic_b: f64,
    pub bicubic_c: f64,
    pub active_region: Option<ActiveRegion>,
}

impl Default for PipelineParams {
    fn default() -> Self {
        Self {
            resample_filter: ResampleFilter::Bicubic,
            resample_filter_uv: ResampleFilter::Bilinear,
            dither_type: DitherType::None,
            lanczos_taps: 3,
            bicubic_b: 0.0,
            bicubic_c: 0.5,
            active_region: None,
        }
    }
}

/// Processes a `PackedImage` from `src_fmt` to `dst_fmt` using the provided `PipelineParams`.
pub fn process_image(
    src: &PackedImage,
    dst_fmt: &ImageFormat,
    params: &PipelineParams,
) -> Result<PackedImage> {
    src.format.validate()?;
    dst_fmt.validate()?;

    let src_fmt = &src.format;
    let src_count = src_fmt.color_family.plane_count();
    if src.planes.len() != src_count {
        return Err(Error::PlaneCountMismatch {
            expected: src_count,
            actual: src.planes.len(),
        });
    }

    // 1. Unpack source planes into normalized f32
    let mut planes: Vec<PlaneF32> = Vec::with_capacity(src_count);
    for (p, buf) in src.planes.iter().enumerate() {
        let (pw, ph) = src_fmt.plane_dimensions(p);
        let plane = unpack_plane(
            buf,
            pw,
            ph,
            src_fmt.pixel_type,
            src_fmt.depth,
            src_fmt.pixel_range,
            src_fmt.is_chroma_plane(p),
        )?;
        planes.push(plane);
    }

    // Determine whether we need full-resolution chroma for colorspace conversion
    let need_colorspace = src_fmt.color_family != dst_fmt.color_family
        || src_fmt.matrix_coefficients != dst_fmt.matrix_coefficients
        || src_fmt.transfer_characteristics != dst_fmt.transfer_characteristics
        || src_fmt.color_primaries != dst_fmt.color_primaries
        || (src_fmt.transfer_characteristics != dst_fmt.transfer_characteristics)
        || (src_fmt.nominal_peak_luminance - dst_fmt.nominal_peak_luminance).abs() > 1e-6;

    // 2. Upsample chroma to luma grid when needed (preserving exact ChromaLocation)
    let chroma_upsampled = src_fmt.color_family == ColorFamily::Yuv
        && (src_fmt.subsample_w > 0 || src_fmt.subsample_h > 0)
        && (need_colorspace || dst_fmt.color_family != ColorFamily::Yuv);
    if chroma_upsampled {
        let src_sw = (1u32 << src_fmt.subsample_w) as f64;
        let src_sh = (1u32 << src_fmt.subsample_h) as f64;
        let (src_ox, src_oy) = src_fmt
            .chroma_location
            .offset_in_luma(src_fmt.subsample_w, src_fmt.subsample_h);
        let step_x = 1.0 / src_sw;
        let step_y = 1.0 / src_sh;
        let shift_x = ((0.5 - 0.5) - src_ox) / src_sw + 0.5 - 0.5 * step_x;
        let shift_y = ((0.5 - 0.5) - src_oy) / src_sh + 0.5 - 0.5 * step_y;
        for p in 1..3 {
            planes[p] = resample_plane_2d(
                &planes[p],
                src_fmt.width,
                src_fmt.height,
                params.resample_filter_uv,
                shift_x,
                shift_y,
                params.lanczos_taps,
            );
        }
    }

    // Promote Grey <-> RGB/YUV cleanly if families differ
    if src_fmt.color_family == ColorFamily::Grey && dst_fmt.color_family != ColorFamily::Grey {
        let y = planes.remove(0);
        if dst_fmt.color_family == ColorFamily::Rgb {
            planes.push(y.clone());
            planes.push(y.clone());
            planes.push(y);
        } else {
            let zero = PlaneF32::new(y.width, y.height);
            planes.push(y);
            planes.push(zero.clone());
            planes.push(zero);
        }
    } else if src_fmt.color_family != ColorFamily::Grey && dst_fmt.color_family == ColorFamily::Grey
    {
        if src_fmt.color_family == ColorFamily::Rgb {
            let mut p0 = planes.remove(0);
            let mut p1 = planes.remove(0);
            let mut p2 = planes.remove(0);
            convert_colorspace(
                &mut p0,
                &mut p1,
                &mut p2,
                ColorspaceParams {
                    family: src_fmt.color_family,
                    matrix: src_fmt.matrix_coefficients,
                    transfer: src_fmt.transfer_characteristics,
                    primaries: src_fmt.color_primaries,
                    nominal_peak_luminance: src_fmt.nominal_peak_luminance,
                },
                ColorspaceParams {
                    family: ColorFamily::Yuv,
                    matrix: dst_fmt.matrix_coefficients,
                    transfer: dst_fmt.transfer_characteristics,
                    primaries: dst_fmt.color_primaries,
                    nominal_peak_luminance: dst_fmt.nominal_peak_luminance,
                },
            );
            planes.push(p0);
        } else {
            planes.truncate(1);
        }
    } else if src_fmt.color_family != ColorFamily::Grey && need_colorspace {
        // 3. Colorspace / HDR transfer / gamut conversion
        let mut p2 = planes.pop().unwrap();
        let mut p1 = planes.pop().unwrap();
        let mut p0 = planes.pop().unwrap();
        convert_colorspace(
            &mut p0,
            &mut p1,
            &mut p2,
            ColorspaceParams {
                family: src_fmt.color_family,
                matrix: src_fmt.matrix_coefficients,
                transfer: src_fmt.transfer_characteristics,
                primaries: src_fmt.color_primaries,
                nominal_peak_luminance: src_fmt.nominal_peak_luminance,
            },
            ColorspaceParams {
                family: dst_fmt.color_family,
                matrix: dst_fmt.matrix_coefficients,
                transfer: dst_fmt.transfer_characteristics,
                primaries: dst_fmt.color_primaries,
                nominal_peak_luminance: dst_fmt.nominal_peak_luminance,
            },
        );
        planes.push(p0);
        planes.push(p1);
        planes.push(p2);
    }

    // 4. Resample luma (and chroma) to destination dimensions
    let dst_count = dst_fmt.color_family.plane_count();
    let mut out_planes: Vec<Vec<u8>> = Vec::with_capacity(dst_count);

    for (p, plane) in planes.into_iter().enumerate() {
        let (dst_w, dst_h) = dst_fmt.plane_dimensions(p);
        let is_chroma = dst_fmt.is_chroma_plane(p);

        // Compute active region scaled to this plane's coordinates
        let (ar_left, ar_top, ar_w, ar_h) = match params.active_region {
            Some(ar) => {
                let sx = plane.width as f64 / src_fmt.width as f64;
                let sy = plane.height as f64 / src_fmt.height as f64;
                let l = if ar.left.is_finite() { ar.left * sx } else { 0.0 };
                let t = if ar.top.is_finite() { ar.top * sy } else { 0.0 };
                let w = if ar.width.is_finite() && ar.width > 0.0 {
                    ar.width * sx
                } else {
                    plane.width as f64
                };
                let h = if ar.height.is_finite() && ar.height > 0.0 {
                    ar.height * sy
                } else {
                    plane.height as f64
                };
                (l, t, w, h)
            }
            None => (0.0, 0.0, plane.width as f64, plane.height as f64),
        };

        let (shift_x, shift_y, filter) = if is_chroma && chroma_upsampled {
            let dst_sw = (1u32 << dst_fmt.subsample_w) as f64;
            let dst_sh = (1u32 << dst_fmt.subsample_h) as f64;
            let (dst_ox, dst_oy) = dst_fmt
                .chroma_location
                .offset_in_luma(dst_fmt.subsample_w, dst_fmt.subsample_h);
            let luma_scale_x = ar_w / dst_fmt.width as f64;
            let luma_scale_y = ar_h / dst_fmt.height as f64;
            let step_x = dst_sw * luma_scale_x;
            let step_y = dst_sh * luma_scale_y;
            let sx = ((dst_ox + 0.5) * luma_scale_x - 0.5) + 0.5 - 0.5 * step_x;
            let sy = ((dst_oy + 0.5) * luma_scale_y - 0.5) + 0.5 - 0.5 * step_y;
            (ar_left + sx, ar_top + sy, params.resample_filter_uv)
        } else if is_chroma {
            // Exact zimg chroma siting shift in source chroma sample coordinates
            let src_sw = (1u32 << src_fmt.subsample_w) as f64;
            let src_sh = (1u32 << src_fmt.subsample_h) as f64;
            let dst_sw = (1u32 << dst_fmt.subsample_w) as f64;
            let dst_sh = (1u32 << dst_fmt.subsample_h) as f64;
            let (src_ox, src_oy) = src_fmt
                .chroma_location
                .offset_in_luma(src_fmt.subsample_w, src_fmt.subsample_h);
            let (dst_ox, dst_oy) = dst_fmt
                .chroma_location
                .offset_in_luma(dst_fmt.subsample_w, dst_fmt.subsample_h);
            let luma_scale_x = ar_w * src_sw / dst_fmt.width as f64;
            let luma_scale_y = ar_h * src_sh / dst_fmt.height as f64;
            let step_x = (dst_sw / src_sw) * luma_scale_x;
            let step_y = (dst_sh / src_sh) * luma_scale_y;
            let sx = ((dst_ox + 0.5) * luma_scale_x - 0.5 - src_ox) / src_sw + 0.5 - 0.5 * step_x;
            let sy = ((dst_oy + 0.5) * luma_scale_y - 0.5 - src_oy) / src_sh + 0.5 - 0.5 * step_y;
            (ar_left + sx, ar_top + sy, params.resample_filter_uv)
        } else {
            (ar_left, ar_top, params.resample_filter)
        };

        let resampled = resample_plane_2d_region_params(
            &plane,
            dst_w,
            dst_h,
            filter,
            shift_x,
            shift_y,
            ar_w,
            ar_h,
            params.lanczos_taps,
            params.bicubic_b,
            params.bicubic_c,
        );

        // 5. Dither & pack to destination pixel format/range
        let packed = pack_plane_dithered(
            &resampled,
            dst_fmt.pixel_type,
            dst_fmt.depth,
            dst_fmt.pixel_range,
            is_chroma,
            params.dither_type,
            (p as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9),
        );
        out_planes.push(packed);
    }

    Ok(PackedImage {
        format: dst_fmt.clone(),
        planes: out_planes,
    })
}
