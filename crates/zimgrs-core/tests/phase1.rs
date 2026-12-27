use zimgrs_core::*;

#[test]
fn f16_roundtrip_special_and_normal_values() {
    let values = [
        0.0f32, -0.0, 1.0, -1.0, 0.5, 65504.0, 0.00006103515625, // min normal
        0.0000059604645, // subnormal
    ];
    for &v in &values {
        let h = f32_to_f16(v);
        let back = f16_to_f32(h);
        assert!(
            (v - back).abs() <= v.abs() * 1e-3 + 1e-6,
            "v={v}, back={back}, bits={h:#06x}"
        );
    }
    assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
}

#[test]
fn unpack_pack_roundtrip_all_depths_and_ranges() {
    for &(pixel_type, depth) in &[
        (PixelType::Byte, 8),
        (PixelType::Word, 10),
        (PixelType::Word, 12),
        (PixelType::Word, 14),
        (PixelType::Word, 16),
    ] {
        for &range in &[PixelRange::Limited, PixelRange::Full] {
            for &is_chroma in &[false, true] {
                let (offset, scale) = range_params(depth, range, is_chroma);
                let mut plane = PlaneF32::new(8, 2);
                for (i, v) in plane.data.iter_mut().enumerate() {
                    let raw = if range == PixelRange::Limited {
                        if is_chroma {
                            let shift = depth - 8;
                            ((16 + (i * 14) % 224) << shift) as f64
                        } else {
                            let shift = depth - 8;
                            ((16 + (i * 13) % 219) << shift) as f64
                        }
                    } else {
                        ((i * 17) % (1usize << depth)) as f64
                    };
                    *v = ((raw - offset) * scale) as f32;
                }
                let packed = pack_plane(&plane, pixel_type, depth, range, is_chroma);
                let unpacked = unpack_plane(&packed, 8, 2, pixel_type, depth, range, is_chroma)
                    .expect("unpack succeeds");
                for (a, b) in plane.data.iter().zip(unpacked.data.iter()) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "mismatch for {pixel_type:?}/{depth} {range:?} chroma={is_chroma}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn all_resamplers_preserve_constant_field() {
    let mut src = PlaneF32::new(16, 12);
    src.data.fill(0.42);
    let filters = [
        ResampleFilter::Point,
        ResampleFilter::Bilinear,
        ResampleFilter::Bicubic,
        ResampleFilter::Spline16,
        ResampleFilter::Spline36,
        ResampleFilter::Spline64,
        ResampleFilter::Lanczos,
    ];
    for &f in &filters {
        let out = resample_plane_2d(&src, 27, 19, f, 0.0, 0.0, 3);
        assert_eq!((out.width, out.height), (27, 19));
        for &v in &out.data {
            assert!(
                (v - 0.42).abs() < 1e-4,
                "filter {f:?} drifted constant field to {v}"
            );
        }
        let down = resample_plane_2d(&src, 9, 7, f, 0.25, 0.5, 3);
        assert_eq!((down.width, down.height), (9, 7));
        for &v in &down.data {
            assert!(
                (v - 0.42).abs() < 1e-4,
                "downscale filter {f:?} drifted constant field to {v}"
            );
        }
    }
}

#[test]
fn chroma_siting_offsets_match_spec() {
    assert_eq!(ChromaLocation::Left.offset_in_luma(1, 1), (0.0, 0.5));
    assert_eq!(ChromaLocation::Center.offset_in_luma(1, 1), (0.5, 0.5));
    assert_eq!(ChromaLocation::TopLeft.offset_in_luma(1, 1), (0.0, 0.0));
    assert_eq!(ChromaLocation::Top.offset_in_luma(1, 1), (0.5, 0.0));
    assert_eq!(ChromaLocation::BottomLeft.offset_in_luma(1, 1), (0.0, 1.0));
    assert_eq!(ChromaLocation::Bottom.offset_in_luma(1, 1), (0.5, 1.0));
    assert_eq!(ChromaLocation::Center.offset_in_luma(0, 0), (0.0, 0.0));
}

#[test]
fn transfer_functions_roundtrip() {
    let tfs = [
        (TransferCharacteristics::Linear, 100.0),
        (TransferCharacteristics::Bt709, 100.0),
        (TransferCharacteristics::Bt601, 100.0),
        (TransferCharacteristics::Bt2020_10, 100.0),
        (TransferCharacteristics::Iec61966_2_1, 100.0),
        (TransferCharacteristics::Bt470m, 100.0),
        (TransferCharacteristics::Bt470bg, 100.0),
        (TransferCharacteristics::St2084, 100.0),
        (TransferCharacteristics::St2084, 1000.0),
        (TransferCharacteristics::StdB67, 1000.0),
    ];
    for &(tf, peak) in &tfs {
        for &x in &[0.0, 0.01, 0.05, 0.18, 0.5, 0.85, 1.0] {
            let lin = to_linear(x, tf, peak);
            let back = from_linear(lin, tf, peak);
            assert!(
                (x - back).abs() < 1e-6,
                "tf={tf:?} peak={peak}: x={x} -> lin={lin} -> back={back}"
            );
        }
    }
}

#[test]
fn matrices_and_gamut_roundtrip() {
    let matrices = [
        MatrixCoefficients::Bt709,
        MatrixCoefficients::Bt470bg,
        MatrixCoefficients::Smpte170m,
        MatrixCoefficients::Bt2020Ncl,
        MatrixCoefficients::Ycgco,
        MatrixCoefficients::Ictcp,
    ];
    let samples = [[0.2, 0.5, 0.8], [0.9, 0.1, 0.3], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    for &m in &matrices {
        for &[r, g, b] in &samples {
            let yuv = rgb_to_yuv(r, g, b, m);
            let rgb = yuv_to_rgb(yuv[0], yuv[1], yuv[2], m);
            for c in 0..3 {
                assert!(
                    (rgb[c] - [r, g, b][c]).abs() < 1e-3,
                    "matrix {m:?} channel {c}: expected {r},{g},{b} got {rgb:?}"
                );
            }
        }
    }

    let m = gamut_matrix(ColorPrimaries::Bt2020, ColorPrimaries::Bt709);
    let m_inv = gamut_matrix(ColorPrimaries::Bt709, ColorPrimaries::Bt2020);
    let v = [0.25, 0.55, 0.15];
    let tmp = [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ];
    let back = [
        m_inv[0][0] * tmp[0] + m_inv[0][1] * tmp[1] + m_inv[0][2] * tmp[2],
        m_inv[1][0] * tmp[0] + m_inv[1][1] * tmp[1] + m_inv[1][2] * tmp[2],
        m_inv[2][0] * tmp[0] + m_inv[2][1] * tmp[1] + m_inv[2][2] * tmp[2],
    ];
    for c in 0..3 {
        assert!((back[c] - v[c]).abs() < 1e-12);
    }
}

#[test]
fn dithering_preserves_mean_and_is_deterministic() {
    let mut plane = PlaneF32::new(64, 64);
    for (i, v) in plane.data.iter_mut().enumerate() {
        *v = (i as f32) / (64.0 * 64.0);
    }
    let orig_mean = plane.data.iter().map(|&v| v as f64).sum::<f64>() / plane.data.len() as f64;

    for &dither in &[
        DitherType::None,
        DitherType::Ordered,
        DitherType::Random,
        DitherType::ErrorDiffusion,
    ] {
        let out1 = pack_plane_dithered(&plane, PixelType::Byte, 8, PixelRange::Full, false, dither, 42);
        let out2 = pack_plane_dithered(&plane, PixelType::Byte, 8, PixelRange::Full, false, dither, 42);
        assert_eq!(out1, out2, "dither {dither:?} must be deterministic");

        let mean = out1.iter().map(|&b| b as f64 / 255.0).sum::<f64>() / out1.len() as f64;
        assert!(
            (mean - orig_mean).abs() < 0.01,
            "dither {dither:?} shifted mean from {orig_mean} to {mean}"
        );
    }
}

#[test]
fn end_to_end_hdr_420_to_rgb_lanczos_dithered() {
    let mut src_fmt = ImageFormat::new(32, 24, PixelType::Word);
    src_fmt.depth = 10;
    src_fmt.subsample_w = 1;
    src_fmt.subsample_h = 1;
    src_fmt.chroma_location = ChromaLocation::TopLeft;
    src_fmt.matrix_coefficients = MatrixCoefficients::Bt2020Ncl;
    src_fmt.transfer_characteristics = TransferCharacteristics::St2084;
    src_fmt.color_primaries = ColorPrimaries::Bt2020;
    src_fmt.nominal_peak_luminance = 1000.0;

    let mut src = PackedImage::new(src_fmt).expect("valid src format");
    // Fill flat mid-gray PQ sample
    let (y_off, y_scale) = range_params(10, PixelRange::Limited, false);
    let y_raw = (y_off + 0.5 / y_scale).round() as u16;
    for chunk in src.planes[0].chunks_exact_mut(2) {
        chunk.copy_from_slice(&y_raw.to_ne_bytes());
    }
    let c_raw = 512u16; // neutral chroma
    for p in 1..3 {
        for chunk in src.planes[p].chunks_exact_mut(2) {
            chunk.copy_from_slice(&c_raw.to_ne_bytes());
        }
    }

    let mut dst_fmt = ImageFormat::new_rgb(64, 48, PixelType::Byte);
    dst_fmt.transfer_characteristics = TransferCharacteristics::Iec61966_2_1;
    dst_fmt.color_primaries = ColorPrimaries::Bt709;
    dst_fmt.nominal_peak_luminance = 100.0;

    let params = PipelineParams {
        resample_filter: ResampleFilter::Lanczos,
        resample_filter_uv: ResampleFilter::Spline36,
        dither_type: DitherType::ErrorDiffusion,
        lanczos_taps: 3,
        bicubic_b: 0.0,
        bicubic_c: 0.5,
        active_region: None,
    };

    let dst = process_image(&src, &dst_fmt, &params).expect("pipeline succeeds");
    assert_eq!(dst.planes.len(), 3);
    assert_eq!(dst.planes[0].len(), 64 * 48);
    // Neutral grey input should produce matching R, G, B averages
    let r_avg: f64 = dst.planes[0].iter().map(|&v| v as f64).sum::<f64>() / (64.0 * 48.0);
    let g_avg: f64 = dst.planes[1].iter().map(|&v| v as f64).sum::<f64>() / (64.0 * 48.0);
    let b_avg: f64 = dst.planes[2].iter().map(|&v| v as f64).sum::<f64>() / (64.0 * 48.0);
    assert!((r_avg - g_avg).abs() < 2.0 && (g_avg - b_avg).abs() < 2.0);
    assert!(r_avg > 100.0 && r_avg < 255.0);
}
