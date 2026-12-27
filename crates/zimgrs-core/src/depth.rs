//! Pixel depth unpacking/packing and IEEE 754 `f16` (half-precision) conversions.

use crate::format::{Error, PixelRange, PixelType, PlaneF32, Result};

/// Converts an IEEE 754 binary16 (`u16` bits) to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half -> normalize
            let mut m = mant as u32;
            let mut e = 127u32 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        // Inf or NaN
        sign | 0x7F80_0000 | ((mant as u32) << 13)
    } else {
        // Normal
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | ((mant as u32) << 13)
    };

    f32::from_bits(f32_bits)
}

/// Converts an `f32` to IEEE 754 binary16 (`u16` bits) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        let nan_mant = if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
        return sign | 0x7C00 | nan_mant;
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1F {
        // Overflow -> Inf
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        // Subnormal
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_mant = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half_way = 1u32 << (shift - 1);
        let round = if rem > half_way || (rem == half_way && (half_mant & 1) != 0) {
            1
        } else {
            0
        };
        return sign | ((half_mant + round) as u16);
    }

    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let round = if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        1
    } else {
        0
    };
    let res = ((half_exp as u32) << 10) + half_mant + round;
    sign | (res as u16)
}

/// Computes `(offset, scale)` such that `normalized = (raw - offset) * scale`.
///
/// For luma / RGB, normalized range is `[0.0, 1.0]`.
/// For chroma (U/V), normalized range is `[-0.5, 0.5]`.
#[inline]
pub fn range_params(depth: u32, range: PixelRange, is_chroma: bool) -> (f64, f64) {
    debug_assert!((1..=16).contains(&depth));
    let shift = depth.saturating_sub(8);
    let max_val = ((1u32 << depth) - 1) as f64;
    match (range, is_chroma) {
        (PixelRange::Full, false) => (0.0, 1.0 / max_val),
        (PixelRange::Full, true) => ((1u32 << (depth - 1)) as f64, 1.0 / max_val),
        (PixelRange::Limited, false) => {
            let offset = (16u32 << shift) as f64;
            let span = (219u32 << shift) as f64;
            (offset, 1.0 / span)
        }
        (PixelRange::Limited, true) => {
            let offset = (128u32 << shift) as f64;
            let span = (224u32 << shift) as f64;
            (offset, 1.0 / span)
        }
    }
}

/// Unpacks a tightly packed plane byte slice into a normalized `PlaneF32`.
pub fn unpack_plane(
    src: &[u8],
    width: usize,
    height: usize,
    pixel_type: PixelType,
    depth: u32,
    range: PixelRange,
    is_chroma: bool,
) -> Result<PlaneF32> {
    let count = width * height;
    let bps = pixel_type.byte_size();
    let expected = count * bps;
    if src.len() < expected {
        return Err(Error::BufferTooSmall {
            expected,
            actual: src.len(),
        });
    }

    let mut dst = PlaneF32::new(width, height);
    match pixel_type {
        PixelType::Byte => {
            let (offset, scale) = range_params(depth, range, is_chroma);
            let mask = (1u32 << depth) - 1;
            for (out, &raw) in dst.data.iter_mut().zip(src[..count].iter()) {
                let v = ((raw as u32) & mask) as f64;
                *out = ((v - offset) * scale) as f32;
            }
        }
        PixelType::Word => {
            let (offset, scale) = range_params(depth, range, is_chroma);
            let mask = (1u32 << depth) - 1;
            for (out, chunk) in dst.data.iter_mut().zip(src[..expected].chunks_exact(2)) {
                let raw = u16::from_ne_bytes([chunk[0], chunk[1]]) as u32;
                let v = (raw & mask) as f64;
                *out = ((v - offset) * scale) as f32;
            }
        }
        PixelType::Half => {
            for (out, chunk) in dst.data.iter_mut().zip(src[..expected].chunks_exact(2)) {
                let bits = u16::from_ne_bytes([chunk[0], chunk[1]]);
                *out = f16_to_f32(bits);
            }
        }
        PixelType::Float => {
            for (out, chunk) in dst.data.iter_mut().zip(src[..expected].chunks_exact(4)) {
                let bits = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                *out = f32::from_bits(bits);
            }
        }
    }
    Ok(dst)
}

/// Converts a normalized float sample to a clamped integer sample given `(offset, scale, max_val)`.
#[inline]
pub fn float_to_quant(val: f32, offset: f64, inv_scale: f64, max_val: i32) -> i32 {
    let q = (val as f64 * inv_scale + offset).round() as i32;
    q.clamp(0, max_val)
}

/// Packs a normalized `PlaneF32` directly (no dithering) into bytes.
pub fn pack_plane(
    src: &PlaneF32,
    pixel_type: PixelType,
    depth: u32,
    range: PixelRange,
    is_chroma: bool,
) -> Vec<u8> {
    let count = src.width * src.height;
    let bps = pixel_type.byte_size();
    let mut dst = Vec::with_capacity(count * bps);

    match pixel_type {
        PixelType::Byte => {
            let (offset, scale) = range_params(depth, range, is_chroma);
            let inv_scale = 1.0 / scale;
            let max_val = ((1u32 << depth) - 1) as i32;
            for &v in &src.data {
                dst.push(float_to_quant(v, offset, inv_scale, max_val) as u8);
            }
        }
        PixelType::Word => {
            let (offset, scale) = range_params(depth, range, is_chroma);
            let inv_scale = 1.0 / scale;
            let max_val = ((1u32 << depth) - 1) as i32;
            for &v in &src.data {
                let q = float_to_quant(v, offset, inv_scale, max_val) as u16;
                dst.extend_from_slice(&q.to_ne_bytes());
            }
        }
        PixelType::Half => {
            for &v in &src.data {
                dst.extend_from_slice(&f32_to_f16(v).to_ne_bytes());
            }
        }
        PixelType::Float => {
            for &v in &src.data {
                dst.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    dst
}
