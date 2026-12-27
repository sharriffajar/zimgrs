//! HDR & SDR transfer functions (PQ, HLG, BT.709, sRGB, BT.2020), YCbCr matrices, and gamut conversion.

use crate::format::{
    ColorFamily, ColorPrimaries, MatrixCoefficients, PlaneF32, TransferCharacteristics,
};

// Rec. ITU-R BT.709 / BT.2020 piecewise constants
const REC709_ALPHA: f64 = 1.09929682680944;
const REC709_BETA: f64 = 0.018053968510807;

// SMPTE ST 2084 (PQ) constants
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = (2523.0 / 4096.0) * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = (2413.0 / 4096.0) * 32.0;
const PQ_C3: f64 = (2392.0 / 4096.0) * 32.0;

// ARIB STD-B67 (HLG) constants
const HLG_A: f64 = 0.17883277;
const HLG_B: f64 = 1.0 - 4.0 * HLG_A;
const HLG_C: f64 = 0.55991073; // 0.5 - a * ln(4a)

/// Evaluates the inverse OETF / EOTF: converts encoded signal `v` to scene/display linear light.
///
/// Linear light is scaled relative to `nominal_peak_luminance` (cd/m^2) for PQ (`St2084`),
/// i.e. `1.0` equals `nominal_peak_luminance` nits.
pub fn to_linear(x: f64, tf: TransferCharacteristics, nominal_peak_luminance: f64) -> f64 {
    match tf {
        TransferCharacteristics::Linear | TransferCharacteristics::Unspecified => x,
        TransferCharacteristics::Bt709
        | TransferCharacteristics::Bt601
        | TransferCharacteristics::Bt2020_10
        | TransferCharacteristics::Bt2020_12 => {
            if x < 4.5 * REC709_BETA {
                x / 4.5
            } else {
                ((x + (REC709_ALPHA - 1.0)) / REC709_ALPHA).powf(1.0 / 0.45)
            }
        }
        TransferCharacteristics::Smpte240m => {
            if x < 4.0 * 0.0228 {
                x / 4.0
            } else {
                ((x + 0.1115) / 1.1115).powf(1.0 / 0.45)
            }
        }
        TransferCharacteristics::Iec61966_2_1 => {
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        }
        TransferCharacteristics::Bt470m => x.max(0.0).powf(2.2),
        TransferCharacteristics::Bt470bg => x.max(0.0).powf(2.8),
        TransferCharacteristics::St2084 => {
            let v = x.max(0.0);
            let vp = v.powf(1.0 / PQ_M2);
            let num = (vp - PQ_C1).max(0.0);
            let den = PQ_C2 - PQ_C3 * vp;
            let nits = if den > 0.0 {
                10000.0 * (num / den).powf(1.0 / PQ_M1)
            } else {
                10000.0
            };
            nits / nominal_peak_luminance
        }
        TransferCharacteristics::StdB67 => {
            let v = x.max(0.0);
            if v <= 0.5 {
                (v * v) / 3.0
            } else {
                (((v - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
            }
        }
    }
}

/// Evaluates the OETF / inverse EOTF: converts linear light `x` to encoded signal.
pub fn from_linear(x: f64, tf: TransferCharacteristics, nominal_peak_luminance: f64) -> f64 {
    match tf {
        TransferCharacteristics::Linear | TransferCharacteristics::Unspecified => x,
        TransferCharacteristics::Bt709
        | TransferCharacteristics::Bt601
        | TransferCharacteristics::Bt2020_10
        | TransferCharacteristics::Bt2020_12 => {
            if x < REC709_BETA {
                4.5 * x
            } else {
                REC709_ALPHA * x.powf(0.45) - (REC709_ALPHA - 1.0)
            }
        }
        TransferCharacteristics::Smpte240m => {
            if x < 0.0228 {
                4.0 * x
            } else {
                1.1115 * x.powf(0.45) - 0.1115
            }
        }
        TransferCharacteristics::Iec61966_2_1 => {
            if x <= 0.0031308 {
                12.92 * x
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            }
        }
        TransferCharacteristics::Bt470m => x.max(0.0).powf(1.0 / 2.2),
        TransferCharacteristics::Bt470bg => x.max(0.0).powf(1.0 / 2.8),
        TransferCharacteristics::St2084 => {
            let y = ((x * nominal_peak_luminance) / 10000.0).clamp(0.0, 1.0);
            let ym1 = y.powf(PQ_M1);
            let num = PQ_C1 + PQ_C2 * ym1;
            let den = 1.0 + PQ_C3 * ym1;
            (num / den).powf(PQ_M2)
        }
        TransferCharacteristics::StdB67 => {
            let e = x.max(0.0);
            if e <= 1.0 / 12.0 {
                (3.0 * e).sqrt()
            } else {
                HLG_A * (12.0 * e - HLG_B).ln() + HLG_C
            }
        }
    }
}

/// Returns `(kr, kb)` luma coefficients for standard YCbCr matrices.
fn ycbcr_kr_kb(matrix: MatrixCoefficients) -> Option<(f64, f64)> {
    match matrix {
        MatrixCoefficients::Bt709 | MatrixCoefficients::Unspecified => Some((0.2126, 0.0722)),
        MatrixCoefficients::Bt470bg | MatrixCoefficients::Smpte170m => Some((0.299, 0.114)),
        MatrixCoefficients::Bt2020Ncl | MatrixCoefficients::Bt2020Cl => Some((0.2627, 0.0593)),
        _ => None,
    }
}

/// 3x3 row-major matrix multiplication helper.
#[inline]
pub fn mul3x3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mul3x3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn invert3x3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let inv_det = 1.0 / det;
    [
        [
            c00 * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            c01 * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            c02 * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ]
}

/// Returns CIE xy primaries `(r, g, b, white)` for a given `ColorPrimaries`.
fn primaries_xy(p: ColorPrimaries) -> ([f64; 2], [f64; 2], [f64; 2], [f64; 2]) {
    const D65: [f64; 2] = [0.3127, 0.3290];
    const D65_P3: [f64; 2] = [0.3127, 0.3290];
    const DCI_WHITE: [f64; 2] = [0.3140, 0.3510];
    match p {
        ColorPrimaries::Bt709 | ColorPrimaries::Unspecified => {
            ([0.64, 0.33], [0.30, 0.60], [0.15, 0.06], D65)
        }
        ColorPrimaries::Bt470m => ([0.67, 0.33], [0.21, 0.71], [0.14, 0.08], [0.310, 0.316]),
        ColorPrimaries::Bt470bg => ([0.64, 0.33], [0.29, 0.60], [0.15, 0.06], D65),
        ColorPrimaries::Smpte170m | ColorPrimaries::Smpte240m => {
            ([0.630, 0.340], [0.310, 0.595], [0.155, 0.070], D65)
        }
        ColorPrimaries::Bt2020 => ([0.708, 0.292], [0.170, 0.797], [0.131, 0.046], D65),
        ColorPrimaries::St431_2 => ([0.680, 0.320], [0.265, 0.690], [0.150, 0.060], DCI_WHITE),
        ColorPrimaries::St432_1 => ([0.680, 0.320], [0.265, 0.690], [0.150, 0.060], D65_P3),
    }
}

/// Computes the 3x3 linear RGB -> XYZ matrix for the given primaries.
pub fn rgb_to_xyz_matrix(p: ColorPrimaries) -> [[f64; 3]; 3] {
    let (r, g, b, w) = primaries_xy(p);
    let m = [
        [r[0] / r[1], g[0] / g[1], b[0] / b[1]],
        [1.0, 1.0, 1.0],
        [
            (1.0 - r[0] - r[1]) / r[1],
            (1.0 - g[0] - g[1]) / g[1],
            (1.0 - b[0] - b[1]) / b[1],
        ],
    ];
    let w_xyz = [w[0] / w[1], 1.0, (1.0 - w[0] - w[1]) / w[1]];
    let s = mul3x3_vec(&invert3x3(&m), w_xyz);
    [
        [m[0][0] * s[0], m[0][1] * s[1], m[0][2] * s[2]],
        [m[1][0] * s[0], m[1][1] * s[1], m[1][2] * s[2]],
        [m[2][0] * s[0], m[2][1] * s[1], m[2][2] * s[2]],
    ]
}

/// Computes the 3x3 linear gamut conversion matrix `src -> dst`.
pub fn gamut_matrix(src: ColorPrimaries, dst: ColorPrimaries) -> [[f64; 3]; 3] {
    if src == dst {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let to_xyz = rgb_to_xyz_matrix(src);
    let from_xyz = invert3x3(&rgb_to_xyz_matrix(dst));
    mul3x3(&from_xyz, &to_xyz)
}

/// Converts a single YCbCr/YCgCo/ICtCp pixel to RGB (all in normalized ranges:
/// Y in `[0, 1]`, Cb/Cr in `[-0.5, 0.5]`, R/G/B in `[0, 1]`).
#[inline]
pub fn yuv_to_rgb(c0: f64, c1: f64, c2: f64, matrix: MatrixCoefficients) -> [f64; 3] {
    if let Some((kr, kb)) = ycbcr_kr_kb(matrix) {
        let kg = 1.0 - kr - kb;
        let r = c0 + (2.0 * (1.0 - kr)) * c2;
        let b = c0 + (2.0 * (1.0 - kb)) * c1;
        let g = c0 - (2.0 * kb * (1.0 - kb) / kg) * c1 - (2.0 * kr * (1.0 - kr) / kg) * c2;
        [r, g, b]
    } else if matrix == MatrixCoefficients::Ycgco {
        let t = c0 - c1;
        let r = t + c2;
        let g = c0 + c1;
        let b = t - c2;
        [r, g, b]
    } else if matrix == MatrixCoefficients::Ictcp {
        // Inverse ICtCp (BT.2100, PQ-encoded LMS)
        let l_p = c0 + 0.0086090370379328 * c1 + 0.1110296250030260 * c2;
        let m_p = c0 - 0.0086090370379328 * c1 - 0.1110296250030260 * c2;
        let s_p = c0 + 0.5600313357106791 * c1 - 0.3206271749873188 * c2;
        let l = to_linear(l_p, TransferCharacteristics::St2084, 10000.0);
        let m = to_linear(m_p, TransferCharacteristics::St2084, 10000.0);
        let s = to_linear(s_p, TransferCharacteristics::St2084, 10000.0);
        let r_lin = 3.436606694333079 * l - 2.506452118656271 * m + 0.069845424323192 * s;
        let g_lin = -0.791329555598929 * l + 1.983600451792291 * m - 0.192270896193362 * s;
        let b_lin = -0.025949899690593 * l - 0.098913714711727 * m + 1.124863614402319 * s;
        [
            from_linear(r_lin, TransferCharacteristics::St2084, 10000.0),
            from_linear(g_lin, TransferCharacteristics::St2084, 10000.0),
            from_linear(b_lin, TransferCharacteristics::St2084, 10000.0),
        ]
    } else {
        [c0, c1, c2]
    }
}

/// Converts a single RGB pixel (`[0, 1]`) to YCbCr/YCgCo/ICtCp (Y in `[0, 1]`, Cb/Cr in `[-0.5, 0.5]`).
#[inline]
pub fn rgb_to_yuv(r: f64, g: f64, b: f64, matrix: MatrixCoefficients) -> [f64; 3] {
    if let Some((kr, kb)) = ycbcr_kr_kb(matrix) {
        let kg = 1.0 - kr - kb;
        let y = kr * r + kg * g + kb * b;
        let cb = (b - y) / (2.0 * (1.0 - kb));
        let cr = (r - y) / (2.0 * (1.0 - kr));
        [y, cb, cr]
    } else if matrix == MatrixCoefficients::Ycgco {
        let y = 0.25 * r + 0.5 * g + 0.25 * b;
        let cg = -0.25 * r + 0.5 * g - 0.25 * b;
        let co = 0.5 * r - 0.5 * b;
        [y, cg, co]
    } else if matrix == MatrixCoefficients::Ictcp {
        let rl = to_linear(r, TransferCharacteristics::St2084, 10000.0);
        let gl = to_linear(g, TransferCharacteristics::St2084, 10000.0);
        let bl = to_linear(b, TransferCharacteristics::St2084, 10000.0);
        let l = (1688.0 * rl + 2146.0 * gl + 262.0 * bl) / 4096.0;
        let m = (683.0 * rl + 2951.0 * gl + 462.0 * bl) / 4096.0;
        let s = (99.0 * rl + 309.0 * gl + 3688.0 * bl) / 4096.0;
        let lp = from_linear(l, TransferCharacteristics::St2084, 10000.0);
        let mp = from_linear(m, TransferCharacteristics::St2084, 10000.0);
        let sp = from_linear(s, TransferCharacteristics::St2084, 10000.0);
        let i = 0.5 * lp + 0.5 * mp;
        let ct = (6610.0 * lp - 13613.0 * mp + 7003.0 * sp) / 4096.0;
        let cp = (17933.0 * lp - 17390.0 * mp - 543.0 * sp) / 4096.0;
        [i, ct, cp]
    } else {
        [r, g, b]
    }
}

/// Colorspace conversion descriptor.
#[derive(Debug, Clone, Copy)]
pub struct ColorspaceParams {
    pub family: ColorFamily,
    pub matrix: MatrixCoefficients,
    pub transfer: TransferCharacteristics,
    pub primaries: ColorPrimaries,
    pub nominal_peak_luminance: f64,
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

/// Applies the ITU-R BT.2100 / BT.2087 forward OOTF (`scene -> display`) with exponent `gamma`.
#[inline]
fn apply_ootf(c: [f64; 3], primaries: ColorPrimaries, gamma: f64) -> [f64; 3] {
    let (kr, kb) = match primaries {
        ColorPrimaries::Bt2020 => (0.2627, 0.0593),
        ColorPrimaries::Smpte170m | ColorPrimaries::Smpte240m | ColorPrimaries::Bt470bg => {
            (0.299, 0.114)
        }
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

/// Converts 3 equal-sized `PlaneF32` planes in place from `src` colorspace to `dst` colorspace.
pub fn convert_colorspace(
    p0: &mut PlaneF32,
    p1: &mut PlaneF32,
    p2: &mut PlaneF32,
    src: ColorspaceParams,
    dst: ColorspaceParams,
) {
    let need_matrix = src.family != dst.family || src.matrix != dst.matrix;
    let need_linear = src.transfer != dst.transfer
        || src.primaries != dst.primaries
        || (src.transfer == TransferCharacteristics::St2084
            && (src.nominal_peak_luminance - dst.nominal_peak_luminance).abs() > 1e-6);

    if !need_matrix && !need_linear {
        return;
    }

    let gamut = gamut_matrix(src.primaries, dst.primaries);
    let src_is_hdr = is_hdr_transfer(src.transfer);
    let dst_is_hdr = is_hdr_transfer(dst.transfer);
    let display_referred = src_is_hdr || dst_is_hdr;
    let peak_scale = if (src.nominal_peak_luminance - dst.nominal_peak_luminance).abs() > 1e-6 {
        src.nominal_peak_luminance / dst.nominal_peak_luminance
    } else {
        1.0
    };
    // BT.2100 HLG system gamma for 1000 nits reference display
    const HLG_GAMMA: f64 = 1.2;
    const HLG_PEAK_NITS: f64 = 1000.0;
    let len = p0.data.len();

    for i in 0..len {
        let mut c = [p0.data[i] as f64, p1.data[i] as f64, p2.data[i] as f64];

        if src.family == ColorFamily::Yuv && (need_matrix || need_linear) {
            c = yuv_to_rgb(c[0], c[1], c[2], src.matrix);
        }

        if need_linear {
            if display_referred && is_rec709_curve(src.transfer) {
                // ITU-R BT.1886 / zimg display-referred EOTF for Rec.709/601/2020 (gamma = 2.4)
                c[0] = c[0].max(0.0).powf(2.4);
                c[1] = c[1].max(0.0).powf(2.4);
                c[2] = c[2].max(0.0).powf(2.4);
            } else {
                c[0] = to_linear(c[0], src.transfer, src.nominal_peak_luminance);
                c[1] = to_linear(c[1], src.transfer, src.nominal_peak_luminance);
                c[2] = to_linear(c[2], src.transfer, src.nominal_peak_luminance);

                if display_referred && src.transfer == TransferCharacteristics::StdB67 {
                    // HLG scene -> display (1000 nits peak)
                    c = apply_ootf(c, src.primaries, HLG_GAMMA);
                    let s = HLG_PEAK_NITS / src.nominal_peak_luminance;
                    c[0] *= s;
                    c[1] *= s;
                    c[2] *= s;
                }
            }

            if src.primaries != dst.primaries {
                c = mul3x3_vec(&gamut, c);
            }

            if peak_scale != 1.0 {
                c[0] *= peak_scale;
                c[1] *= peak_scale;
                c[2] *= peak_scale;
            }

            if display_referred && is_rec709_curve(dst.transfer) {
                c[0] = c[0].max(0.0).powf(1.0 / 2.4);
                c[1] = c[1].max(0.0).powf(1.0 / 2.4);
                c[2] = c[2].max(0.0).powf(1.0 / 2.4);
            } else {
                if display_referred && dst.transfer == TransferCharacteristics::StdB67 {
                    // zimg applies per-channel inverse OOTF for arib-std-b67 (BT.2100 gamma 1.2)
                    let s = dst.nominal_peak_luminance / HLG_PEAK_NITS;
                    c[0] = (c[0] * s).max(0.0).powf(1.0 / HLG_GAMMA);
                    c[1] = (c[1] * s).max(0.0).powf(1.0 / HLG_GAMMA);
                    c[2] = (c[2] * s).max(0.0).powf(1.0 / HLG_GAMMA);
                }

                c[0] = from_linear(c[0], dst.transfer, dst.nominal_peak_luminance);
                c[1] = from_linear(c[1], dst.transfer, dst.nominal_peak_luminance);
                c[2] = from_linear(c[2], dst.transfer, dst.nominal_peak_luminance);
            }
        }

        if dst.family == ColorFamily::Yuv && (need_matrix || need_linear) {
            c = rgb_to_yuv(c[0], c[1], c[2], dst.matrix);
        }

        p0.data[i] = c[0] as f32;
        p1.data[i] = c[1] as f32;
        p2.data[i] = c[2] as f32;
    }
}
