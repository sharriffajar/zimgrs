//! Precomputed filter graph (`CompiledGraph`) and reusable `ScratchPool` for
//! zero-allocation steady-state frame processing.

use crate::colorspace::{from_linear, gamut_matrix, mul3x3_vec, rgb_to_yuv, to_linear, yuv_to_rgb};
use crate::depth::{f16_to_f32, f32_to_f16, float_to_quant, range_params};
use crate::dither::pack_plane_dithered_into;
use crate::format::{
    ColorFamily, DitherType, Error, ImageFormat, PackedImage, PixelRange, PixelType, PlaneF32,
    ResampleFilter, Result, TransferCharacteristics,
};
use crate::pipeline::PipelineParams;
use crate::resample::FilterWeights;

/// Reusable scratch buffers avoiding per-frame heap allocations.
#[derive(Debug, Default)]
pub struct ScratchPool {
    pub planes: Vec<PlaneF32>,
    pub tmp_plane: Option<PlaneF32>,
    pub resampled: Option<PlaneF32>,
    pub upsample_tmp: Option<PlaneF32>,
    pub upsampled_u: Option<PlaneF32>,
    pub upsampled_v: Option<PlaneF32>,
    pub out_planes: Vec<Vec<u8>>,
}

impl ScratchPool {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_plane(slot: &mut Option<PlaneF32>, width: usize, height: usize) -> &mut PlaneF32 {
        let len = width * height;
        let plane = slot.get_or_insert_with(|| PlaneF32::new(width, height));
        plane.width = width;
        plane.height = height;
        if plane.data.len() < len {
            plane.data.resize(len, 0.0);
        }
        plane
    }
}

#[inline]
fn is_rec709_curve(tf: TransferCharacteristics) -> bool {
    matches!(
        tf,
        TransferCharacteristics::Bt709
            | TransferCharacteristics::Bt601
            | TransferCharacteristics::Bt2020_10
            | TransferCharacteristics::Bt2020_12
    )
}

#[inline]
fn is_hdr_transfer(tf: TransferCharacteristics) -> bool {
    matches!(
        tf,
        TransferCharacteristics::St2084 | TransferCharacteristics::StdB67
    )
}

#[inline]
fn apply_ootf(c: [f64; 3], primaries: crate::format::ColorPrimaries, gamma: f64) -> [f64; 3] {
    let (kr, kb) = match primaries {
        crate::format::ColorPrimaries::Bt2020 => (0.2627, 0.0593),
        crate::format::ColorPrimaries::Smpte170m
        | crate::format::ColorPrimaries::Smpte240m
        | crate::format::ColorPrimaries::Bt470bg => (0.299, 0.114),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let y = (kr * c[0] + kg * c[1] + kb * c[2]).max(0.0);
    if y == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let scale = y.powf(gamma - 1.0);
    [c[0] * scale, c[1] * scale, c[2] * scale]
}

const TRANSFER_LUT_SIZE: usize = 4096;

#[derive(Debug, Clone)]
struct PlaneResamplePlan {
    weights_x: Option<FilterWeights>,
    weights_y: Option<FilterWeights>,
}

/// Evaluates a linearly interpolated 1D transfer LUT on `[0.0, 1.0]`, falling back to `f` outside.
#[inline]
fn eval_lut(lut: &[f64; TRANSFER_LUT_SIZE + 1], x: f64) -> Option<f64> {
    if !(0.0..=1.0).contains(&x) {
        return None;
    }
    let pos = x * TRANSFER_LUT_SIZE as f64;
    let idx = (pos as usize).min(TRANSFER_LUT_SIZE - 1);
    let frac = pos - idx as f64;
    Some(lut[idx] + (lut[idx + 1] - lut[idx]) * frac)
}

/// A compiled, immutable conversion graph with precomputed resampling weights,
/// transfer LUTs, and colorspace matrices. Execute repeatedly with a `&mut ScratchPool`
/// for zero steady-state allocations.
#[derive(Debug, Clone)]
pub struct CompiledGraph {
    pub src_format: ImageFormat,
    pub dst_format: ImageFormat,
    pub params: PipelineParams,
    chroma_upsampled: bool,
    upsample_x: Option<FilterWeights>,
    upsample_y: Option<FilterWeights>,
    need_colorspace: bool,
    need_matrix: bool,
    need_linear: bool,
    display_referred: bool,
    gamut: [[f64; 3]; 3],
    peak_scale: f64,
    src_lut: Option<Box<[f64; TRANSFER_LUT_SIZE + 1]>>,
    dst_lut: Option<Box<[f64; TRANSFER_LUT_SIZE + 1]>>,
    plane_plans: Vec<PlaneResamplePlan>,
}

impl CompiledGraph {
    /// Compiles and validates a conversion graph from `src_format` to `dst_format`.
    pub fn compile(
        src_format: ImageFormat,
        dst_format: ImageFormat,
        params: PipelineParams,
    ) -> Result<Self> {
        src_format.validate()?;
        dst_format.validate()?;

        let need_matrix = src_format.color_family != dst_format.color_family
            || src_format.matrix_coefficients != dst_format.matrix_coefficients;
        let need_linear = src_format.transfer_characteristics
            != dst_format.transfer_characteristics
            || src_format.color_primaries != dst_format.color_primaries
            || (src_format.transfer_characteristics == TransferCharacteristics::St2084
                && (src_format.nominal_peak_luminance - dst_format.nominal_peak_luminance).abs()
                    > 1e-6);
        let need_colorspace = need_matrix
            || need_linear
            || (src_format.nominal_peak_luminance - dst_format.nominal_peak_luminance).abs() > 1e-6;
        let display_referred = is_hdr_transfer(src_format.transfer_characteristics)
            || is_hdr_transfer(dst_format.transfer_characteristics);
        let gamut = gamut_matrix(src_format.color_primaries, dst_format.color_primaries);
        let peak_scale =
            if (src_format.nominal_peak_luminance - dst_format.nominal_peak_luminance).abs() > 1e-6 {
                src_format.nominal_peak_luminance / dst_format.nominal_peak_luminance
            } else {
                1.0
            };

        let chroma_upsampled = src_format.color_family == ColorFamily::Yuv
            && (src_format.subsample_w > 0 || src_format.subsample_h > 0)
            && (need_colorspace || dst_format.color_family != ColorFamily::Yuv);

        let (upsample_x, upsample_y) = if chroma_upsampled {
            let (cw, ch) = src_format.plane_dimensions(1);
            let src_sw = (1u32 << src_format.subsample_w) as f64;
            let src_sh = (1u32 << src_format.subsample_h) as f64;
            let (src_ox, src_oy) = src_format
                .chroma_location
                .offset_in_luma(src_format.subsample_w, src_format.subsample_h);
            let step_x = 1.0 / src_sw;
            let step_y = 1.0 / src_sh;
            let shift_x = ((0.5 - 0.5) - src_ox) / src_sw + 0.5 - 0.5 * step_x;
            let shift_y = ((0.5 - 0.5) - src_oy) / src_sh + 0.5 - 0.5 * step_y;
            let wx = if cw == src_format.width && shift_x == 0.0 {
                None
            } else {
                Some(FilterWeights::build_with_bicubic(
                    params.resample_filter_uv,
                    cw,
                    src_format.width,
                    shift_x,
                    cw as f64,
                    params.lanczos_taps,
                    params.bicubic_b,
                    params.bicubic_c,
                ))
            };
            let wy = if ch == src_format.height && shift_y == 0.0 {
                None
            } else {
                Some(FilterWeights::build_with_bicubic(
                    params.resample_filter_uv,
                    ch,
                    src_format.height,
                    shift_y,
                    ch as f64,
                    params.lanczos_taps,
                    params.bicubic_b,
                    params.bicubic_c,
                ))
            };
            (wx, wy)
        } else {
            (None, None)
        };

        let dst_count = dst_format.color_family.plane_count();
        let mut plane_plans = Vec::with_capacity(dst_count);

        for p in 0..dst_count {
            let (dst_w, dst_h) = dst_format.plane_dimensions(p);
            let is_chroma = dst_format.is_chroma_plane(p);
            let (pw, ph) = if chroma_upsampled || src_format.color_family != ColorFamily::Yuv {
                (src_format.width, src_format.height)
            } else {
                src_format.plane_dimensions(p)
            };

            let (ar_left, ar_top, ar_w, ar_h) = match params.active_region {
                Some(ar) => {
                    let sx = pw as f64 / src_format.width as f64;
                    let sy = ph as f64 / src_format.height as f64;
                    let l = if ar.left.is_finite() { ar.left * sx } else { 0.0 };
                    let t = if ar.top.is_finite() { ar.top * sy } else { 0.0 };
                    let w = if ar.width.is_finite() && ar.width > 0.0 {
                        ar.width * sx
                    } else {
                        pw as f64
                    };
                    let h = if ar.height.is_finite() && ar.height > 0.0 {
                        ar.height * sy
                    } else {
                        ph as f64
                    };
                    (l, t, w, h)
                }
                None => (0.0, 0.0, pw as f64, ph as f64),
            };

            let (shift_x, shift_y, filter) = if is_chroma && chroma_upsampled {
                let dst_sw = (1u32 << dst_format.subsample_w) as f64;
                let dst_sh = (1u32 << dst_format.subsample_h) as f64;
                let (dst_ox, dst_oy) = dst_format
                    .chroma_location
                    .offset_in_luma(dst_format.subsample_w, dst_format.subsample_h);
                let luma_scale_x = ar_w / dst_format.width as f64;
                let luma_scale_y = ar_h / dst_format.height as f64;
                let step_x = dst_sw * luma_scale_x;
                let step_y = dst_sh * luma_scale_y;
                let sx = ((dst_ox + 0.5) * luma_scale_x - 0.5) + 0.5 - 0.5 * step_x;
                let sy = ((dst_oy + 0.5) * luma_scale_y - 0.5) + 0.5 - 0.5 * step_y;
                (ar_left + sx, ar_top + sy, params.resample_filter_uv)
            } else if is_chroma {
                let src_sw = (1u32 << src_format.subsample_w) as f64;
                let src_sh = (1u32 << src_format.subsample_h) as f64;
                let dst_sw = (1u32 << dst_format.subsample_w) as f64;
                let dst_sh = (1u32 << dst_format.subsample_h) as f64;
                let (src_ox, src_oy) = src_format
                    .chroma_location
                    .offset_in_luma(src_format.subsample_w, src_format.subsample_h);
                let (dst_ox, dst_oy) = dst_format
                    .chroma_location
                    .offset_in_luma(dst_format.subsample_w, dst_format.subsample_h);
                let luma_scale_x = ar_w * src_sw / dst_format.width as f64;
                let luma_scale_y = ar_h * src_sh / dst_format.height as f64;
                let step_x = (dst_sw / src_sw) * luma_scale_x;
                let step_y = (dst_sh / src_sh) * luma_scale_y;
                let sx =
                    ((dst_ox + 0.5) * luma_scale_x - 0.5 - src_ox) / src_sw + 0.5 - 0.5 * step_x;
                let sy =
                    ((dst_oy + 0.5) * luma_scale_y - 0.5 - src_oy) / src_sh + 0.5 - 0.5 * step_y;
                (ar_left + sx, ar_top + sy, params.resample_filter_uv)
            } else {
                (ar_left, ar_top, params.resample_filter)
            };

            let weights_x =
                if pw == dst_w && shift_x == 0.0 && (ar_w - pw as f64).abs() < 1e-9 {
                    None
                } else {
                    Some(FilterWeights::build_with_bicubic(
                        filter,
                        pw,
                        dst_w,
                        shift_x,
                        ar_w,
                        params.lanczos_taps,
                        params.bicubic_b,
                        params.bicubic_c,
                    ))
                };
            let weights_y =
                if ph == dst_h && shift_y == 0.0 && (ar_h - ph as f64).abs() < 1e-9 {
                    None
                } else {
                    Some(FilterWeights::build_with_bicubic(
                        filter,
                        ph,
                        dst_h,
                        shift_y,
                        ar_h,
                        params.lanczos_taps,
                        params.bicubic_b,
                        params.bicubic_c,
                    ))
                };

            plane_plans.push(PlaneResamplePlan {
                weights_x,
                weights_y,
            });
        }

        let (src_lut, dst_lut) = if need_linear {
            let mut sl = Box::new([0.0f64; TRANSFER_LUT_SIZE + 1]);
            let mut dl = Box::new([0.0f64; TRANSFER_LUT_SIZE + 1]);
            for i in 0..=TRANSFER_LUT_SIZE {
                let x = i as f64 / TRANSFER_LUT_SIZE as f64;
                sl[i] = if display_referred && is_rec709_curve(src_format.transfer_characteristics)
                {
                    x.powf(2.4)
                } else {
                    to_linear(
                        x,
                        src_format.transfer_characteristics,
                        src_format.nominal_peak_luminance,
                    )
                };
                dl[i] = if display_referred && is_rec709_curve(dst_format.transfer_characteristics)
                {
                    x.powf(1.0 / 2.4)
                } else {
                    from_linear(
                        x,
                        dst_format.transfer_characteristics,
                        dst_format.nominal_peak_luminance,
                    )
                };
            }
            (Some(sl), Some(dl))
        } else {
            (None, None)
        };

        Ok(Self {
            src_format,
            dst_format,
            params,
            chroma_upsampled,
            upsample_x,
            upsample_y,
            need_colorspace,
            need_matrix,
            need_linear,
            display_referred,
            gamut,
            peak_scale,
            src_lut,
            dst_lut,
            plane_plans,
        })
    }

    fn unpack_into(
        src: &[u8],
        dst: &mut PlaneF32,
        width: usize,
        height: usize,
        pixel_type: PixelType,
        depth: u32,
        range: PixelRange,
        is_chroma: bool,
    ) -> Result<()> {
        let count = width * height;
        let expected = count * pixel_type.byte_size();
        if src.len() < expected {
            return Err(Error::BufferTooSmall {
                expected,
                actual: src.len(),
            });
        }
        dst.width = width;
        dst.height = height;
        if dst.data.len() < count {
            dst.data.resize(count, 0.0);
        }
        let out_slice = &mut dst.data[..count];
        match pixel_type {
            PixelType::Byte => {
                let (offset, scale) = range_params(depth, range, is_chroma);
                let mask = (1u32 << depth) - 1;
                for (out, &raw) in out_slice.iter_mut().zip(src[..count].iter()) {
                    *out = ((((raw as u32) & mask) as f64 - offset) * scale) as f32;
                }
            }
            PixelType::Word => {
                let (offset, scale) = range_params(depth, range, is_chroma);
                let mask = (1u32 << depth) - 1;
                for (out, chunk) in out_slice.iter_mut().zip(src[..expected].chunks_exact(2)) {
                    let raw = u16::from_ne_bytes([chunk[0], chunk[1]]) as u32;
                    *out = (((raw & mask) as f64 - offset) * scale) as f32;
                }
            }
            PixelType::Half => {
                for (out, chunk) in out_slice.iter_mut().zip(src[..expected].chunks_exact(2)) {
                    *out = f16_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]]));
                }
            }
            PixelType::Float => {
                for (out, chunk) in out_slice.iter_mut().zip(src[..expected].chunks_exact(4)) {
                    *out = f32::from_bits(u32::from_ne_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ]));
                }
            }
        }
        Ok(())
    }

    fn resample_h_into(src: &PlaneF32, weights: &FilterWeights, dst: &mut PlaneF32) {
        let src_w = src.width;
        let dst_w = weights.dst_len;
        let h = src.height;
        dst.width = dst_w;
        dst.height = h;
        let needed = dst_w * h;
        if dst.data.len() < needed {
            dst.data.resize(needed, 0.0);
        }
        let rows = &weights.rows;
        for y in 0..h {
            let srow = &src.data[y * src_w..(y + 1) * src_w];
            let drow = &mut dst.data[y * dst_w..(y + 1) * dst_w];
            for (d, row) in drow.iter_mut().zip(rows.iter()) {
                let wslice = row.weights.as_slice();
                let sslice = &srow[row.left..row.left + wslice.len()];
                // 4-way unrolled accumulation for clean auto-vectorization
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let sc = sslice.chunks_exact(4);
                let wc = wslice.chunks_exact(4);
                let sr = sc.remainder();
                let wr = wc.remainder();
                for (s4, w4) in sc.zip(wc) {
                    a0 += s4[0] * w4[0];
                    a1 += s4[1] * w4[1];
                    a2 += s4[2] * w4[2];
                    a3 += s4[3] * w4[3];
                }
                let mut sum = (a0 + a1) + (a2 + a3);
                for (&s, &w) in sr.iter().zip(wr.iter()) {
                    sum += s * w;
                }
                *d = sum;
            }
        }
    }

    fn resample_v_into(src: &PlaneF32, weights: &FilterWeights, dst: &mut PlaneF32) {
        let w = src.width;
        let dst_h = weights.dst_len;
        dst.width = w;
        dst.height = dst_h;
        let needed = w * dst_h;
        if dst.data.len() < needed {
            dst.data.resize(needed, 0.0);
        }
        let rem_start = (w / 4) * 4;
        for (y, row) in weights.rows.iter().enumerate() {
            let drow = &mut dst.data[y * w..(y + 1) * w];
            let mut iter = row.weights.iter().enumerate();
            if let Some((k0, &w0)) = iter.next() {
                let sr = row.left + k0;
                let srow = &src.data[sr * w..(sr + 1) * w];
                for (d4, s4) in drow.chunks_exact_mut(4).zip(srow.chunks_exact(4)) {
                    d4[0] = s4[0] * w0;
                    d4[1] = s4[1] * w0;
                    d4[2] = s4[2] * w0;
                    d4[3] = s4[3] * w0;
                }
                for (d, &s) in drow[rem_start..].iter_mut().zip(srow[rem_start..].iter()) {
                    *d = s * w0;
                }
                for (k, &weight) in iter {
                    let sr = row.left + k;
                    let srow = &src.data[sr * w..(sr + 1) * w];
                    for (d4, s4) in drow.chunks_exact_mut(4).zip(srow.chunks_exact(4)) {
                        d4[0] += s4[0] * weight;
                        d4[1] += s4[1] * weight;
                        d4[2] += s4[2] * weight;
                        d4[3] += s4[3] * weight;
                    }
                    for (d, &s) in drow[rem_start..].iter_mut().zip(srow[rem_start..].iter()) {
                        *d += s * weight;
                    }
                }
            } else {
                drow.fill(0.0);
            }
        }
    }

    fn pack_no_dither_into(
        src: &PlaneF32,
        dst: &mut Vec<u8>,
        pixel_type: PixelType,
        depth: u32,
        range: PixelRange,
        is_chroma: bool,
    ) {
        let count = src.width * src.height;
        let expected = count * pixel_type.byte_size();
        dst.clear();
        if dst.capacity() < expected {
            dst.reserve(expected - dst.capacity());
        }
        match pixel_type {
            PixelType::Byte => {
                let (offset, scale) = range_params(depth, range, is_chroma);
                let inv_scale = 1.0 / scale;
                let max_val = ((1u32 << depth) - 1) as i32;
                for &v in &src.data[..count] {
                    dst.push(float_to_quant(v, offset, inv_scale, max_val) as u8);
                }
            }
            PixelType::Word => {
                let (offset, scale) = range_params(depth, range, is_chroma);
                let inv_scale = 1.0 / scale;
                let max_val = ((1u32 << depth) - 1) as i32;
                for &v in &src.data[..count] {
                    let q = float_to_quant(v, offset, inv_scale, max_val) as u16;
                    dst.extend_from_slice(&q.to_ne_bytes());
                }
            }
            PixelType::Half => {
                for &v in &src.data[..count] {
                    dst.extend_from_slice(&f32_to_f16(v).to_ne_bytes());
                }
            }
            PixelType::Float => {
                for &v in &src.data[..count] {
                    dst.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
    }

    /// Processes a tightly packed planar frame into `scratch.out_planes` using
    /// precomputed weights and zero steady-state allocations.
    pub fn process_into_scratch<'a>(
        &self,
        src_planes: &[&[u8]],
        scratch: &'a mut ScratchPool,
    ) -> Result<&'a [Vec<u8>]> {
        let src_count = self.src_format.color_family.plane_count();
        if src_planes.len() != src_count {
            return Err(Error::PlaneCountMismatch {
                expected: src_count,
                actual: src_planes.len(),
            });
        }

        // 1. Unpack into scratch.planes
        while scratch.planes.len() < src_count {
            scratch.planes.push(PlaneF32::new(0, 0));
        }
        for (p, buf) in src_planes.iter().enumerate() {
            let (pw, ph) = self.src_format.plane_dimensions(p);
            Self::unpack_into(
                buf,
                &mut scratch.planes[p],
                pw,
                ph,
                self.src_format.pixel_type,
                self.src_format.depth,
                self.src_format.pixel_range,
                self.src_format.is_chroma_plane(p),
            )?;
        }

        // 2. Upsample chroma using precomputed weights
        if self.chroma_upsampled {
            let up_tmp =
                ScratchPool::ensure_plane(&mut scratch.upsample_tmp, self.src_format.width, self.src_format.height);
            for p in 1..3 {
                let target = if p == 1 {
                    ScratchPool::ensure_plane(&mut scratch.upsampled_u, self.src_format.width, self.src_format.height)
                } else {
                    ScratchPool::ensure_plane(&mut scratch.upsampled_v, self.src_format.width, self.src_format.height)
                };
                match (&self.upsample_x, &self.upsample_y) {
                    (Some(wx), Some(wy)) => {
                        Self::resample_h_into(&scratch.planes[p], wx, up_tmp);
                        Self::resample_v_into(up_tmp, wy, target);
                    }
                    (Some(wx), None) => Self::resample_h_into(&scratch.planes[p], wx, target),
                    (None, Some(wy)) => Self::resample_v_into(&scratch.planes[p], wy, target),
                    (None, None) => {
                        let n = scratch.planes[p].width * scratch.planes[p].height;
                        target.width = scratch.planes[p].width;
                        target.height = scratch.planes[p].height;
                        target.data[..n].copy_from_slice(&scratch.planes[p].data[..n]);
                    }
                }
                std::mem::swap(&mut scratch.planes[p], target);
            }
        }

        // 3. Colorspace conversion in-place
        if self.src_format.color_family != ColorFamily::Grey
            && self.dst_format.color_family != ColorFamily::Grey
            && self.need_colorspace
        {
            const HLG_GAMMA: f64 = 1.2;
            const HLG_PEAK_NITS: f64 = 1000.0;
            let n = self.src_format.width * self.src_format.height;
            let (left, right) = scratch.planes.split_at_mut(1);
            let (mid, tail) = right.split_at_mut(1);
            let p0 = &mut left[0].data[..n];
            let p1 = &mut mid[0].data[..n];
            let p2 = &mut tail[0].data[..n];

            for i in 0..n {
                let mut c = [p0[i] as f64, p1[i] as f64, p2[i] as f64];
                if self.src_format.color_family == ColorFamily::Yuv
                    && (self.need_matrix || self.need_linear)
                {
                    c = yuv_to_rgb(c[0], c[1], c[2], self.src_format.matrix_coefficients);
                }
                if self.need_linear {
                    let src_lut_ref = self.src_lut.as_deref();
                    if self.display_referred
                        && is_rec709_curve(self.src_format.transfer_characteristics)
                    {
                        for ch in &mut c {
                            *ch = src_lut_ref
                                .and_then(|lut| eval_lut(lut, *ch))
                                .unwrap_or_else(|| ch.max(0.0).powf(2.4));
                        }
                    } else {
                        for ch in &mut c {
                            *ch = src_lut_ref
                                .and_then(|lut| eval_lut(lut, *ch))
                                .unwrap_or_else(|| {
                                    to_linear(
                                        *ch,
                                        self.src_format.transfer_characteristics,
                                        self.src_format.nominal_peak_luminance,
                                    )
                                });
                        }
                        if self.display_referred
                            && self.src_format.transfer_characteristics
                                == TransferCharacteristics::StdB67
                        {
                            c = apply_ootf(c, self.src_format.color_primaries, HLG_GAMMA);
                            let s = HLG_PEAK_NITS / self.src_format.nominal_peak_luminance;
                            c[0] *= s;
                            c[1] *= s;
                            c[2] *= s;
                        }
                    }
                    if self.src_format.color_primaries != self.dst_format.color_primaries {
                        c = mul3x3_vec(&self.gamut, c);
                    }
                    if self.peak_scale != 1.0 {
                        c[0] *= self.peak_scale;
                        c[1] *= self.peak_scale;
                        c[2] *= self.peak_scale;
                    }
                    let dst_lut_ref = self.dst_lut.as_deref();
                    if self.display_referred
                        && is_rec709_curve(self.dst_format.transfer_characteristics)
                    {
                        for ch in &mut c {
                            *ch = dst_lut_ref
                                .and_then(|lut| eval_lut(lut, *ch))
                                .unwrap_or_else(|| ch.max(0.0).powf(1.0 / 2.4));
                        }
                    } else {
                        if self.display_referred
                            && self.dst_format.transfer_characteristics
                                == TransferCharacteristics::StdB67
                        {
                            // zimg applies per-channel inverse OOTF for arib-std-b67 (BT.2100 gamma 1.2)
                            let s = self.dst_format.nominal_peak_luminance / HLG_PEAK_NITS;
                            for ch in &mut c {
                                *ch = (*ch * s).max(0.0).powf(1.0 / HLG_GAMMA);
                            }
                        }
                        for ch in &mut c {
                            *ch = dst_lut_ref
                                .and_then(|lut| eval_lut(lut, *ch))
                                .unwrap_or_else(|| {
                                    from_linear(
                                        *ch,
                                        self.dst_format.transfer_characteristics,
                                        self.dst_format.nominal_peak_luminance,
                                    )
                                });
                        }
                    }
                }
                if self.dst_format.color_family == ColorFamily::Yuv
                    && (self.need_matrix || self.need_linear)
                {
                    c = rgb_to_yuv(c[0], c[1], c[2], self.dst_format.matrix_coefficients);
                }
                p0[i] = c[0] as f32;
                p1[i] = c[1] as f32;
                p2[i] = c[2] as f32;
            }
        } else if self.src_format.color_family == ColorFamily::Grey
            && self.dst_format.color_family != ColorFamily::Grey
        {
            while scratch.planes.len() < 3 {
                scratch.planes.push(PlaneF32::new(0, 0));
            }
            let n = self.src_format.width * self.src_format.height;
            let (left, right) = scratch.planes.split_at_mut(1);
            let (mid, tail) = right.split_at_mut(1);
            mid[0].width = self.src_format.width;
            mid[0].height = self.src_format.height;
            tail[0].width = self.src_format.width;
            tail[0].height = self.src_format.height;
            if mid[0].data.len() < n {
                mid[0].data.resize(n, 0.0);
            }
            if tail[0].data.len() < n {
                tail[0].data.resize(n, 0.0);
            }
            if self.dst_format.color_family == ColorFamily::Rgb {
                mid[0].data[..n].copy_from_slice(&left[0].data[..n]);
                tail[0].data[..n].copy_from_slice(&left[0].data[..n]);
            } else {
                mid[0].data[..n].fill(0.0);
                tail[0].data[..n].fill(0.0);
            }
        }

        // 4. Resample & pack into scratch.out_planes
        let dst_count = self.dst_format.color_family.plane_count();
        while scratch.out_planes.len() < dst_count {
            scratch.out_planes.push(Vec::new());
        }
        scratch.out_planes.truncate(dst_count);

        for p in 0..dst_count {
            let (dst_w, dst_h) = self.dst_format.plane_dimensions(p);
            let is_chroma = self.dst_format.is_chroma_plane(p);
            let plan = &self.plane_plans[p];

            let src_ref: &PlaneF32 = match (&plan.weights_x, &plan.weights_y) {
                (None, None) => &scratch.planes[p],
                (Some(wx), None) => {
                    let out = ScratchPool::ensure_plane(&mut scratch.resampled, dst_w, dst_h);
                    Self::resample_h_into(&scratch.planes[p], wx, out);
                    out
                }
                (None, Some(wy)) => {
                    let out = ScratchPool::ensure_plane(&mut scratch.resampled, dst_w, dst_h);
                    Self::resample_v_into(&scratch.planes[p], wy, out);
                    out
                }
                (Some(wx), Some(wy)) => {
                    let tmp = ScratchPool::ensure_plane(&mut scratch.tmp_plane, dst_w, scratch.planes[p].height);
                    Self::resample_h_into(&scratch.planes[p], wx, tmp);
                    let out = ScratchPool::ensure_plane(&mut scratch.resampled, dst_w, dst_h);
                    Self::resample_v_into(tmp, wy, out);
                    out
                }
            };

            if !self.dst_format.pixel_type.is_integer()
                || self.params.dither_type == DitherType::None
            {
                Self::pack_no_dither_into(
                    src_ref,
                    &mut scratch.out_planes[p],
                    self.dst_format.pixel_type,
                    self.dst_format.depth,
                    self.dst_format.pixel_range,
                    is_chroma,
                );
            } else {
                pack_plane_dithered_into(
                    &src_ref.data,
                    src_ref.width,
                    src_ref.height,
                    self.dst_format.pixel_type,
                    self.dst_format.depth,
                    self.dst_format.pixel_range,
                    is_chroma,
                    self.params.dither_type,
                    (p as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9),
                    &mut scratch.out_planes[p],
                );
            }
        }

        Ok(&scratch.out_planes[..dst_count])
    }

    /// Convenience helper returning an owned `PackedImage`.
    pub fn process(&self, src: &PackedImage, scratch: &mut ScratchPool) -> Result<PackedImage> {
        let refs: Vec<&[u8]> = src.planes.iter().map(|v| v.as_slice()).collect();
        let out = self.process_into_scratch(&refs, scratch)?;
        Ok(PackedImage {
            format: self.dst_format.clone(),
            planes: out.to_vec(),
        })
    }
}

/// Silence unused import warning for ResampleFilter when checking docs.
#[allow(dead_code)]
const _: Option<ResampleFilter> = None;
