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
    if !pixel_type.is_integer() || dither == DitherType::None {
        return pack_plane(src, pixel_type, depth, range, is_chroma);
    }

    let (offset, scale) = range_params(depth, range, is_chroma);
    let inv_scale = 1.0 / scale;
    let max_val = ((1u32 << depth) - 1) as i32;
    let w = src.width;
    let h = src.height;
    let mut quantized = vec![0u16; w * h];

    match dither {
        DitherType::None => unreachable!(),
        DitherType::Ordered => {
            for y in 0..h {
                let row = src.row(y);
                let bayer_row = &BAYER_8X8[y & 7];
                for x in 0..w {
                    let threshold = (bayer_row[x & 7] as f64 + 0.5) / 64.0 - 0.5;
                    let q = (row[x] as f64 * inv_scale + offset + threshold).round() as i32;
                    quantized[y * w + x] = q.clamp(0, max_val) as u16;
                }
            }
        }
        DitherType::Random => {
            let mut rng = XorShift64::new(plane_seed ^ 0xD174_E120_0000_0001);
            for y in 0..h {
                let row = src.row(y);
                for x in 0..w {
                    let noise = rng.next_f64_signed();
                    let q = (row[x] as f64 * inv_scale + offset + noise).round() as i32;
                    quantized[y * w + x] = q.clamp(0, max_val) as u16;
                }
            }
        }
        DitherType::ErrorDiffusion => {
            // Floyd-Steinberg with serpentine scan
            let mut err_curr = vec![0.0f64; w + 2];
            let mut err_next = vec![0.0f64; w + 2];

            for y in 0..h {
                let row = src.row(y);
                err_next.fill(0.0);
                let left_to_right = (y & 1) == 0;

                if left_to_right {
                    for x in 0..w {
                        let ex = x + 1;
                        let ideal = row[x] as f64 * inv_scale + offset + err_curr[ex];
                        let q = ideal.round().clamp(0.0, max_val as f64);
                        let err = ideal - q;
                        quantized[y * w + x] = q as u16;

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
                        quantized[y * w + x] = q as u16;

                        err_curr[ex - 1] += err * (7.0 / 16.0);
                        err_next[ex + 1] += err * (3.0 / 16.0);
                        err_next[ex] += err * (5.0 / 16.0);
                        err_next[ex - 1] += err * (1.0 / 16.0);
                    }
                }
                std::mem::swap(&mut err_curr, &mut err_next);
            }
        }
    }

    match pixel_type {
        PixelType::Byte => quantized.into_iter().map(|v| v as u8).collect(),
        PixelType::Word => {
            let mut out = Vec::with_capacity(w * h * 2);
            for v in quantized {
                out.extend_from_slice(&v.to_ne_bytes());
            }
            out
        }
        PixelType::Half | PixelType::Float => unreachable!(),
    }
}
