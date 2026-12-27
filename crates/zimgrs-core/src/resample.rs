//! Separable resampling kernels with exact shift support for chroma siting.

use std::f64::consts::PI;

use crate::format::{PlaneF32, ResampleFilter};

/// Returns the filter support radius in source samples.
#[inline]
pub fn filter_support(filter: ResampleFilter, lanczos_taps: u32) -> f64 {
    match filter {
        ResampleFilter::Point => 0.0,
        ResampleFilter::Bilinear => 1.0,
        ResampleFilter::Bicubic => 2.0,
        ResampleFilter::Spline16 => 2.0,
        ResampleFilter::Spline36 => 3.0,
        ResampleFilter::Spline64 => 4.0,
        ResampleFilter::Lanczos => lanczos_taps.max(1) as f64,
    }
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Evaluates a resampling kernel at distance `x` (already scaled by filter shrink factor).
pub fn eval_kernel(filter: ResampleFilter, x: f64, lanczos_taps: u32) -> f64 {
    eval_kernel_params(filter, x, lanczos_taps, 1.0 / 3.0, 1.0 / 3.0)
}

/// Evaluates a resampling kernel with explicit bicubic `(b, c)` parameters.
pub fn eval_kernel_params(
    filter: ResampleFilter,
    x: f64,
    lanczos_taps: u32,
    bicubic_b: f64,
    bicubic_c: f64,
) -> f64 {
    let ax = x.abs();
    match filter {
        ResampleFilter::Point => {
            if ax < 0.5 {
                1.0
            } else {
                0.0
            }
        }
        ResampleFilter::Bilinear => (1.0 - ax).max(0.0),
        ResampleFilter::Bicubic => {
            let b = bicubic_b;
            let c = bicubic_c;
            if ax < 1.0 {
                ((12.0 - 9.0 * b - 6.0 * c) * ax * ax * ax
                    + (-18.0 + 12.0 * b + 6.0 * c) * ax * ax
                    + (6.0 - 2.0 * b))
                    / 6.0
            } else if ax < 2.0 {
                ((-b - 6.0 * c) * ax * ax * ax
                    + (6.0 * b + 30.0 * c) * ax * ax
                    + (-12.0 * b - 48.0 * c) * ax
                    + (8.0 * b + 24.0 * c))
                    / 6.0
            } else {
                0.0
            }
        }
        ResampleFilter::Spline16 => {
            if ax < 1.0 {
                ((ax - 9.0 / 5.0) * ax - 1.0 / 5.0) * ax + 1.0
            } else if ax < 2.0 {
                let t = ax - 1.0;
                ((-1.0 / 3.0 * t + 4.0 / 5.0) * t - 7.0 / 15.0) * t
            } else {
                0.0
            }
        }
        ResampleFilter::Spline36 => {
            if ax < 1.0 {
                ((13.0 / 11.0 * ax - 453.0 / 209.0) * ax - 3.0 / 209.0) * ax + 1.0
            } else if ax < 2.0 {
                let t = ax - 1.0;
                ((-6.0 / 11.0 * t + 270.0 / 209.0) * t - 156.0 / 209.0) * t
            } else if ax < 3.0 {
                let t = ax - 2.0;
                ((1.0 / 11.0 * t - 45.0 / 209.0) * t + 26.0 / 209.0) * t
            } else {
                0.0
            }
        }
        ResampleFilter::Spline64 => {
            if ax < 1.0 {
                ((49.0 / 41.0 * ax - 6387.0 / 2911.0) * ax - 3.0 / 2911.0) * ax + 1.0
            } else if ax < 2.0 {
                let t = ax - 1.0;
                ((-24.0 / 41.0 * t + 4032.0 / 2911.0) * t - 2328.0 / 2911.0) * t
            } else if ax < 3.0 {
                let t = ax - 2.0;
                ((6.0 / 41.0 * t - 1008.0 / 2911.0) * t + 582.0 / 2911.0) * t
            } else if ax < 4.0 {
                let t = ax - 3.0;
                ((-1.0 / 41.0 * t + 168.0 / 2911.0) * t - 97.0 / 2911.0) * t
            } else {
                0.0
            }
        }
        ResampleFilter::Lanczos => {
            let taps = lanczos_taps.max(1) as f64;
            if ax < taps {
                sinc(x) * sinc(x / taps)
            } else {
                0.0
            }
        }
    }
}

/// Precomputed sparse 1D resampling weight table.
#[derive(Debug, Clone)]
pub struct FilterWeights {
    pub dst_len: usize,
    pub rows: Vec<WeightRow>,
}

#[derive(Debug, Clone)]
pub struct WeightRow {
    pub left: usize,
    pub weights: Vec<f32>,
}

impl FilterWeights {
    /// Computes normalized 1D resampling weights mapping `src_len` -> `dst_len`.
    ///
    /// `shift` is in source sample coordinates (used for exact chroma siting).
    /// `src_width` is the active source span (defaults to `src_len as f64`).
    pub fn build(
        filter: ResampleFilter,
        src_len: usize,
        dst_len: usize,
        shift: f64,
        src_width: f64,
        lanczos_taps: u32,
    ) -> Self {
        Self::build_with_bicubic(
            filter,
            src_len,
            dst_len,
            shift,
            src_width,
            lanczos_taps,
            1.0 / 3.0,
            1.0 / 3.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_bicubic(
        filter: ResampleFilter,
        src_len: usize,
        dst_len: usize,
        shift: f64,
        src_width: f64,
        lanczos_taps: u32,
        bicubic_b: f64,
        bicubic_c: f64,
    ) -> Self {
        assert!(src_len > 0 && dst_len > 0);
        let scale = dst_len as f64 / src_width;
        let step = 1.0 / scale;
        let filter_scale = scale.min(1.0); // widen kernel when downscaling (anti-aliasing)
        let mut rows = Vec::with_capacity(dst_len);

        if filter == ResampleFilter::Point {
            for i in 0..dst_len {
                let center = shift + (i as f64 + 0.5) * step - 0.5;
                let idx = center.round().clamp(0.0, (src_len - 1) as f64) as usize;
                rows.push(WeightRow {
                    left: idx,
                    weights: vec![1.0],
                });
            }
            return Self { dst_len, rows };
        }

        let support = filter_support(filter, lanczos_taps) / filter_scale;

        for i in 0..dst_len {
            let center = shift + (i as f64 + 0.5) * step - 0.5;
            let left_f = (center - support).ceil();
            let right_f = (center + support).floor();

            let mut acc = vec![0.0f64; src_len];
            let mut sum = 0.0f64;

            let start = left_f as isize;
            let end = right_f as isize;
            for k in start..=end {
                let w = eval_kernel_params(
                    filter,
                    (k as f64 - center) * filter_scale,
                    lanczos_taps,
                    bicubic_b,
                    bicubic_c,
                );
                if w == 0.0 {
                    continue;
                }
                let clamped = k.clamp(0, (src_len - 1) as isize) as usize;
                acc[clamped] += w;
                sum += w;
            }

            if sum.abs() < 1e-12 {
                let idx = center.round().clamp(0.0, (src_len - 1) as f64) as usize;
                rows.push(WeightRow {
                    left: idx,
                    weights: vec![1.0],
                });
                continue;
            }

            let first = acc.iter().position(|&v| v.abs() > 1e-12).unwrap_or(0);
            let last = acc
                .iter()
                .rposition(|&v| v.abs() > 1e-12)
                .unwrap_or(first);
            let inv_sum = 1.0 / sum;
            let weights: Vec<f32> = acc[first..=last].iter().map(|&v| (v * inv_sum) as f32).collect();
            rows.push(WeightRow {
                left: first,
                weights,
            });
        }

        Self { dst_len, rows }
    }
}

/// Resamples a single plane horizontally using precomputed weights.
pub fn resample_horizontal(src: &PlaneF32, weights: &FilterWeights) -> PlaneF32 {
    let dst_w = weights.dst_len;
    let h = src.height;
    let mut dst = PlaneF32::new(dst_w, h);

    for y in 0..h {
        let srow = src.row(y);
        let drow = dst.row_mut(y);
        for (x, row) in weights.rows.iter().enumerate() {
            let mut sum = 0.0f32;
            let slice = &srow[row.left..row.left + row.weights.len()];
            for (&s, &w) in slice.iter().zip(row.weights.iter()) {
                sum += s * w;
            }
            drow[x] = sum;
        }
    }
    dst
}

/// Resamples a single plane vertically using precomputed weights.
pub fn resample_vertical(src: &PlaneF32, weights: &FilterWeights) -> PlaneF32 {
    let w = src.width;
    let dst_h = weights.dst_len;
    let mut dst = PlaneF32::new(w, dst_h);

    for (y, row) in weights.rows.iter().enumerate() {
        let drow = dst.row_mut(y);
        for (k, &weight) in row.weights.iter().enumerate() {
            let srow = src.row(row.left + k);
            for (d, &s) in drow.iter_mut().zip(srow.iter()) {
                *d += s * weight;
            }
        }
    }
    dst
}

/// Convenience 2D separable resample with explicit source coordinate shift `(shift_x, shift_y)`
/// and optional active source span `(active_w, active_h)`.
pub fn resample_plane_2d(
    src: &PlaneF32,
    dst_w: usize,
    dst_h: usize,
    filter: ResampleFilter,
    shift_x: f64,
    shift_y: f64,
    lanczos_taps: u32,
) -> PlaneF32 {
    resample_plane_2d_region(
        src,
        dst_w,
        dst_h,
        filter,
        shift_x,
        shift_y,
        src.width as f64,
        src.height as f64,
        lanczos_taps,
    )
}

/// 2D separable resample sampling from `[shift_x, shift_x + active_w) x [shift_y, shift_y + active_h)`.
#[allow(clippy::too_many_arguments)]
pub fn resample_plane_2d_region(
    src: &PlaneF32,
    dst_w: usize,
    dst_h: usize,
    filter: ResampleFilter,
    shift_x: f64,
    shift_y: f64,
    active_w: f64,
    active_h: f64,
    lanczos_taps: u32,
) -> PlaneF32 {
    resample_plane_2d_region_params(
        src,
        dst_w,
        dst_h,
        filter,
        shift_x,
        shift_y,
        active_w,
        active_h,
        lanczos_taps,
        1.0 / 3.0,
        1.0 / 3.0,
    )
}

/// 2D separable resample with explicit bicubic `(b, c)` parameters.
#[allow(clippy::too_many_arguments)]
pub fn resample_plane_2d_region_params(
    src: &PlaneF32,
    dst_w: usize,
    dst_h: usize,
    filter: ResampleFilter,
    shift_x: f64,
    shift_y: f64,
    active_w: f64,
    active_h: f64,
    lanczos_taps: u32,
    bicubic_b: f64,
    bicubic_c: f64,
) -> PlaneF32 {
    let exact_identity = src.width == dst_w
        && src.height == dst_h
        && shift_x == 0.0
        && shift_y == 0.0
        && (active_w - src.width as f64).abs() < 1e-9
        && (active_h - src.height as f64).abs() < 1e-9;
    if exact_identity {
        return src.clone();
    }

    let tmp = if src.width == dst_w && shift_x == 0.0 && (active_w - src.width as f64).abs() < 1e-9 {
        src.clone()
    } else {
        let wx = FilterWeights::build_with_bicubic(
            filter,
            src.width,
            dst_w,
            shift_x,
            active_w,
            lanczos_taps,
            bicubic_b,
            bicubic_c,
        );
        resample_horizontal(src, &wx)
    };

    if tmp.height == dst_h && shift_y == 0.0 && (active_h - tmp.height as f64).abs() < 1e-9 {
        tmp
    } else {
        let wy = FilterWeights::build_with_bicubic(
            filter,
            tmp.height,
            dst_h,
            shift_y,
            active_h,
            lanczos_taps,
            bicubic_b,
            bicubic_c,
        );
        resample_vertical(&tmp, &wy)
    }
}
