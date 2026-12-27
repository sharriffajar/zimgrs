//! Precision dithering (`none`, `ordered` 8x8 Bayer, `random`, and Floyd-Steinberg `error_diffusion`).

use crate::depth::{pack_plane, range_params};
use crate::format::{DitherType, PixelRange, PixelType, PlaneF32};

/// Standard 8x8 Bayer threshold matrix (values in `0..64`).
const BAYER_8X8: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

/// Deterministic xorshift64* PRNG for reproducible random dithering (zero external deps).
#[derive(Debug, Clone)]
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_f64_signed(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        // Map top 53 bits to [-0.5, 0.5)
        ((v >> 11) as f64) * (1.0 / (1u64 << 53) as f64) - 0.5
    }
}

/// Packs a `PlaneF32` into bytes using the specified dithering algorithm.
///
/// For floating-point destination types (`Half`, `Float`), dithering is a no-op.
pub fn pack_plane_dithered(
    src: &PlaneF32,
    pixel_type: PixelType,
    depth: u32,
    range: PixelRange,
    is_chroma: bool,
    dither: DitherType,
    plane_seed: u64,
) -> Vec<u8> {
    let mut dst = Vec::new();
    pack_plane_dithered_into(
        &src.data,
        src.width,
        src.height,
        pixel_type,
        depth,
        range,
        is_chroma,
        dither,
        plane_seed,
        &mut dst,
    );
    dst
}

/// Zero-allocation variant of [`pack_plane_dithered`] writing into a reusable `Vec<u8>`.
#[allow(clippy::too_many_arguments)]
pub fn pack_plane_dithered_into(
    src_data: &[f32],
    width: usize,
    height: usize,
    pixel_type: PixelType,
    depth: u32,
    range: PixelRange,
    is_chroma: bool,
    dither: DitherType,
    plane_seed: u64,
    dst: &mut Vec<u8>,
) {
    let w = width;
    let h = height;
    let count = w * h;
    let src_slice = &src_data[..count];

    if !pixel_type.is_integer() || dither == DitherType::None {
        let view = PlaneF32 {
            width: w,
            height: h,
            data: src_slice.to_vec(),
        };
        let packed = pack_plane(&view, pixel_type, depth, range, is_chroma);
        dst.clear();
        dst.extend_from_slice(&packed);
        return;
    }

    let (offset, scale) = range_params(depth, range, is_chroma);
    let inv_scale = 1.0 / scale;
    let max_val = ((1u32 << depth) - 1) as i32;
    let bps = pixel_type.byte_size();
    let needed = count * bps;
    dst.clear();
    if dst.capacity() < needed {
        dst.reserve(needed - dst.capacity());
    }

    match dither {
        DitherType::None => unreachable!(),
        DitherType::Ordered => {
            for y in 0..h {
                let row = &src_slice[y * w..(y + 1) * w];
                let bayer_row = &BAYER_8X8[y & 7];
                for x in 0..w {
                    let threshold = (bayer_row[x & 7] as f64 + 0.5) / 64.0 - 0.5;
                    let q = ((row[x] as f64 * inv_scale + offset + threshold).round() as i32)
                        .clamp(0, max_val);
                    match pixel_type {
                        PixelType::Byte => dst.push(q as u8),
                        PixelType::Word => dst.extend_from_slice(&(q as u16).to_ne_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
        }
        DitherType::Random => {
            let mut rng = XorShift64::new(plane_seed ^ 0xD174_E120_0000_0001);
            for y in 0..h {
                let row = &src_slice[y * w..(y + 1) * w];
                for x in 0..w {
                    let noise = rng.next_f64_signed();
                    let q = ((row[x] as f64 * inv_scale + offset + noise).round() as i32)
                        .clamp(0, max_val);
                    match pixel_type {
                        PixelType::Byte => dst.push(q as u8),
                        PixelType::Word => dst.extend_from_slice(&(q as u16).to_ne_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
        }
        DitherType::ErrorDiffusion => {
            let mut err_curr = vec![0.0f64; w + 2];
            let mut err_next = vec![0.0f64; w + 2];
            let mut row_q = vec![0u16; w];

            for y in 0..h {
                let row = &src_slice[y * w..(y + 1) * w];
                err_next.fill(0.0);
                let left_to_right = (y & 1) == 0;

                if left_to_right {
                    for x in 0..w {
                        let ex = x + 1;
                        let ideal = row[x] as f64 * inv_scale + offset + err_curr[ex];
                        let q = ideal.round().clamp(0.0, max_val as f64);
                        let err = ideal - q;
                        row_q[x] = q as u16;
                        err_curr[ex + 1] += err * (7.0 / 16.0);
                        err_next[ex - 1] += err * (3.0 / 16.0);
                        err_next[ex] += err * (5.0 / 16.0);
                        err_next[ex + 1] += err * (1.0 / 16.0);
                    }
                } else {
                    for x in (0..w).rev() {
                        let ex = x + 1;
                        let ideal = row[x] as f64 * inv_scale + offset + err_curr[ex];
                        let q = ideal.round().clamp(0.0, max_val as f64);
                        let err = ideal - q;
                        row_q[x] = q as u16;
                        err_curr[ex - 1] += err * (7.0 / 16.0);
                        err_next[ex + 1] += err * (3.0 / 16.0);
                        err_next[ex] += err * (5.0 / 16.0);
                        err_next[ex - 1] += err * (1.0 / 16.0);
                    }
                }
                match pixel_type {
                    PixelType::Byte => {
                        for &q in &row_q {
                            dst.push(q as u8);
                        }
                    }
                    PixelType::Word => {
                        for &q in &row_q {
                            dst.extend_from_slice(&q.to_ne_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
                std::mem::swap(&mut err_curr, &mut err_next);
            }
        }
    }
}
