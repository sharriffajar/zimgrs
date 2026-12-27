use std::time::Instant;

use zimgrs_core::{
    convert_colorspace, resample_plane_2d, ColorFamily, ColorPrimaries, ColorspaceParams,
    MatrixCoefficients, PlaneF32, ResampleFilter, TransferCharacteristics,
};
use zimgrs_gpu::GpuContext;

fn make_gradient(w: usize, h: usize, phase: f32) -> PlaneF32 {
    let mut p = PlaneF32::new(w, h);
    for y in 0..h {
        let row = p.row_mut(y);
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            row[x] = (0.5 + 0.45 * ((fx * 6.28318 + phase).sin() * (fy * 3.14159).cos()))
                .clamp(0.0, 1.0);
        }
    }
    p
}

fn max_abs_and_psnr(a: &[f32], b: &[f32]) -> (f32, f64) {
    let mut maxd = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > maxd {
            maxd = d;
        }
        sum_sq += (d as f64) * (d as f64);
    }
    let mse = sum_sq / a.len() as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    };
    (maxd, psnr)
}

fn main() {
    let ctx = GpuContext::new().expect("failed to initialize wgpu context");
    println!(
        "GPU adapter: {} ({:?}, backend={:?})",
        ctx.adapter_info.name, ctx.adapter_info.device_type, ctx.adapter_info.backend
    );

    // 1. Resample benchmark: 1080p -> 4K Lanczos-3
    let (sw, sh, dw, dh) = (1920, 1080, 3840, 2160);
    let src = make_gradient(sw, sh, 0.0);

    // Warm up GPU
    let _ = ctx
        .resample_plane_2d(&src, dw, dh, ResampleFilter::Lanczos, 3, 1)
        .expect("gpu resample warmup");

    let (gpu_out, gpu_ms) = ctx
        .resample_plane_2d(&src, dw, dh, ResampleFilter::Lanczos, 3, 20)
        .expect("gpu resample");

    let t0 = Instant::now();
    let cpu_out = resample_plane_2d(&src, dw, dh, ResampleFilter::Lanczos, 0.0, 0.0, 3);
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (maxd, psnr) = max_abs_and_psnr(&cpu_out.data, &gpu_out.data);
    println!(
        "Lanczos 1080p->4K: CPU={cpu_ms:7.2} ms  GPU={gpu_ms:6.2} ms  speedup={:5.1}x  max_err={maxd:.6}  PSNR={psnr:.2} dB",
        cpu_ms / gpu_ms
    );

    // 2. HDR colorspace benchmark: 4K BT.709 -> PQ BT.2020
    let p0 = make_gradient(dw, dh, 0.0);
    let p1 = make_gradient(dw, dh, 2.0);
    let p2 = make_gradient(dw, dh, 4.0);
    let cs_src = ColorspaceParams {
        family: ColorFamily::Rgb,
        matrix: MatrixCoefficients::Rgb,
        transfer: TransferCharacteristics::Bt709,
        primaries: ColorPrimaries::Bt709,
        nominal_peak_luminance: 100.0,
    };
    let cs_dst = ColorspaceParams {
        family: ColorFamily::Yuv,
        matrix: MatrixCoefficients::Bt2020Ncl,
        transfer: TransferCharacteristics::St2084,
        primaries: ColorPrimaries::Bt2020,
        nominal_peak_luminance: 100.0,
    };

    let (gp0, gp1, gp2, cs_gpu_ms) = ctx
        .convert_colorspace(&p0, &p1, &p2, cs_src, cs_dst, 20)
        .expect("gpu colorspace");

    let mut cp0 = p0.clone();
    let mut cp1 = p1.clone();
    let mut cp2 = p2.clone();
    let t1 = Instant::now();
    convert_colorspace(&mut cp0, &mut cp1, &mut cp2, cs_src, cs_dst);
    let cs_cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let (m0, ps0) = max_abs_and_psnr(&cp0.data, &gp0.data);
    let (m1, _) = max_abs_and_psnr(&cp1.data, &gp1.data);
    let (m2, _) = max_abs_and_psnr(&cp2.data, &gp2.data);
    println!(
        "HDR 4K BT.709->PQ BT.2020: CPU={cs_cpu_ms:7.2} ms  GPU={cs_gpu_ms:6.2} ms  speedup={:5.1}x  max_err=({m0:.5},{m1:.5},{m2:.5})  PSNR(Y)={ps0:.2} dB",
        cs_cpu_ms / cs_gpu_ms
    );
}
