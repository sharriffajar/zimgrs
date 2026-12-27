#![forbid(unsafe_code)]

//! WebAssembly HDR Color Studio powered by pure-Rust `zimgrs-core`.

use wasm_bindgen::prelude::*;
use zimgrs_core::{
    from_linear, process_image, ColorPrimaries, DitherType, ImageFormat, PackedImage,
    PipelineParams, PixelRange, PixelType, ResampleFilter, TransferCharacteristics,
};

fn map_filter(id: u32) -> ResampleFilter {
    match id {
        0 => ResampleFilter::Point,
        1 => ResampleFilter::Bilinear,
        2 => ResampleFilter::Bicubic,
        3 => ResampleFilter::Spline16,
        4 => ResampleFilter::Spline36,
        5 => ResampleFilter::Lanczos,
        6 => ResampleFilter::Spline64,
        _ => ResampleFilter::Lanczos,
    }
}

fn map_transfer(id: u32) -> TransferCharacteristics {
    match id {
        0 => TransferCharacteristics::Linear,
        1 => TransferCharacteristics::Bt709,
        2 => TransferCharacteristics::Iec61966_2_1,
        3 => TransferCharacteristics::St2084,
        4 => TransferCharacteristics::StdB67,
        _ => TransferCharacteristics::Bt709,
    }
}

fn map_dither(id: u32) -> DitherType {
    match id {
        1 => DitherType::Ordered,
        2 => DitherType::Random,
        3 => DitherType::ErrorDiffusion,
        _ => DitherType::None,
    }
}

/// Returns the `zimgrs-core` crate version.
#[wasm_bindgen]
pub fn version() -> String {
    zimgrs_core::VERSION.to_string()
}

/// Evaluates `samples` points along the selected transfer curve OETF on `[0.0, 1.0]`.
#[wasm_bindgen]
pub fn transfer_curve_points(transfer_id: u32, peak_nits: f64, samples: u32) -> Vec<f32> {
    let tf = map_transfer(transfer_id);
    let n = samples.max(2) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 / (n - 1) as f64;
        out.push(from_linear(x, tf, peak_nits.max(10.0)) as f32);
    }
    out
}

/// Renders an interactive HDR ramp + sharp color-bar/zone-plate test frame through
/// `zimgrs_core::process_image` and returns packed RGBA8 bytes (`width * height * 4`).
#[wasm_bindgen]
pub fn render_demo_rgba(
    width: u32,
    height: u32,
    filter_id: u32,
    transfer_id: u32,
    dither_id: u32,
    peak_nits: f64,
) -> Vec<u8> {
    let dw = width.clamp(32, 1280) as usize;
    let dh = height.clamp(32, 720) as usize;
    // Generate source at half resolution so resampling kernels clearly show sharpness/ringing
    let sw = (dw / 2).max(16);
    let sh = (dh / 2).max(16);

    let mut src_fmt = ImageFormat::new_rgb(sw, sh, PixelType::Byte);
    src_fmt.transfer_characteristics = TransferCharacteristics::Linear;
    src_fmt.color_primaries = ColorPrimaries::Bt709;
    src_fmt.nominal_peak_luminance = 100.0;

    let mut src = PackedImage::new(src_fmt).expect("valid src format");
    let bars: [[u8; 3]; 7] = [
        [255, 255, 255],
        [255, 230, 0],
        [0, 235, 255],
        [0, 230, 60],
        [255, 40, 220],
        [255, 40, 40],
        [40, 80, 255],
    ];

    for y in 0..sh {
        let fy = y as f32 / sh as f32;
        for x in 0..sw {
            let fx = x as f32 / sw as f32;
            let idx = y * sw + x;
            let (r, g, b) = if fy < 0.42 {
                // Smooth HDR-style gradient ramp
                let v = (fx * 255.0) as u8;
                (
                    v,
                    ((fx * (1.0 - fy * 0.6)) * 255.0) as u8,
                    (((1.0 - fx) * 0.5 + fx * 0.5) * 255.0) as u8,
                )
            } else if fy < 0.72 {
                // High-contrast color bars to highlight Lanczos/Spline edges
                let bi = ((fx * bars.len() as f32) as usize).min(bars.len() - 1);
                (bars[bi][0], bars[bi][1], bars[bi][2])
            } else {
                // Subtle zone plate / checkerboard to expose ringing & dithering
                let cx = fx - 0.5;
                let cy = (fy - 0.86) * 2.5;
                let r2 = (cx * cx + cy * cy) * 900.0;
                let w = ((r2.sin() * 0.5 + 0.5) * 255.0) as u8;
                (w, w, w)
            };
            src.planes[0][idx] = r;
            src.planes[1][idx] = g;
            src.planes[2][idx] = b;
        }
    }

    let mut dst_fmt = ImageFormat::new_rgb(dw, dh, PixelType::Byte);
    dst_fmt.pixel_range = PixelRange::Full;
    dst_fmt.transfer_characteristics = map_transfer(transfer_id);
    dst_fmt.color_primaries = if matches!(transfer_id, 3 | 4) {
        ColorPrimaries::Bt2020
    } else {
        ColorPrimaries::Bt709
    };
    dst_fmt.nominal_peak_luminance = peak_nits.max(10.0);

    let params = PipelineParams {
        resample_filter: map_filter(filter_id),
        resample_filter_uv: map_filter(filter_id),
        dither_type: map_dither(dither_id),
        lanczos_taps: 3,
        bicubic_b: 0.0,
        bicubic_c: 0.5,
        active_region: None,
    };

    let dst = process_image(&src, &dst_fmt, &params).expect("process_image succeeds");
    let count = dw * dh;
    let mut rgba = Vec::with_capacity(count * 4);
    for i in 0..count {
        rgba.push(dst.planes[0][i]);
        rgba.push(dst.planes[1][i]);
        rgba.push(dst.planes[2][i]);
        rgba.push(255);
    }
    rgba
}
