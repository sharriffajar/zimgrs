# Desain Arsitektur `zimgrs`: Pure-Rust Drop-In `libzimg.so.2`

Status: **Draft Awal (2026-12-27)**
Target SONAME: **`libzimg.so.2`**
Konsumen utama: FFmpeg (`libavfilter/vf_zscale.c`, `--enable-libzimg`), VapourSynth, dan Av1an.

## 1. Tujuan & Nilai Strategis

`libzimg.so.2` adalah salah satu **blindspot terbesar** di peta ekosistem Rust multimedia: pustaka kecil dengan **hanya 13 simbol C ABI**, namun memegang peran kunci untuk:

- Scaling presisi tinggi (Lanczos, Spline16/36/64, Bicubic) dengan **chroma siting** yang benar.
- Pipeline warna **HDR linear-light** (BT.2020 <-> BT.709, PQ / ST 2084, HLG / ARIB STD-B67).
- Dithering presisi (`ordered`, `random`, `error_diffusion`).

`zimgrs` bertujuan menggantikan `libzimg.so.2` C++ secara drop-in (`LD_PRELOAD`) sekaligus membuang ketergantungan `libstdc++.so.6`.

## 2. Struktur Workspace (4 Crate)

| Crate | Trust Boundary | Tanggung Jawab |
| --- | --- | --- |
| `crates/zimgrs` | `#![forbid(unsafe_code)]` | Facade publik Rust. |
| `crates/zimgrs-core` | `#![forbid(unsafe_code)]` | Planar pixel representation, resampler kernels, colorspace/transfer graph, dithering, dan tile/scratch engine. |
| `crates/zimgrs-capi` | `unsafe` terkarantina | `cdylib` + `rlib` (`SONAME libzimg.so.2`), seluruh 13 simbol `zimg_*`, struct `#[repr(C)]`, dan thread-local error state (`zimg_get_last_error`). |
| `crates/zimgrs-diff-test` | Dev-only CLI | Differential parity harness melawan `/lib/x86_64-linux-gnu/libzimg.so.2` + `report.html`. |

## 3. Kontrak ABI & 13 Simbol Terkunci

Audit langsung `/lib/x86_64-linux-gnu/libzimg.so.2` di VPS menghasilkan tepat **13 simbol `zimg_*`** (`DT_NEEDED`: `[libstdc++.so.6, libm.so.6, libc.so.6, ld-linux-x86-64.so.2, libgcc_s.so.1]`):

1. **Info & Error (4):** `zimg_get_api_version`, `zimg_get_version_info`, `zimg_get_last_error`, `zimg_clear_last_error`
2. **Defaults & Buffer Mask (3):** `zimg_image_format_default`, `zimg_graph_builder_params_default`, `zimg_select_buffer_mask`
3. **Graph Lifecycle & Execution (6):** `zimg_filter_graph_build`, `zimg_filter_graph_get_tmp_size`, `zimg_filter_graph_get_input_buffering`, `zimg_filter_graph_get_output_buffering`, `zimg_filter_graph_process`, `zimg_filter_graph_free`

## 4. Arsitektur Graph Pipeline

Seperti `zimg` C++, setiap panggilan `zimg_filter_graph_build(src_format, dst_format, params)` mengkompilasi DAG linear dari stage berikut:

1. **Depth Unpack & Range Expand** (`BYTE`/`WORD`/`HALF` -> `f32` linear range)
2. **Chroma Resampling (Luma-Aligned)** sesuai `chroma_location` sumber
3. **Colorspace Transform** (`YCbCr -> RGB -> Linear -> Gamut Matrix -> Transfer -> YCbCr`)
   - Mendukung `BT.709`, `BT.601`, `BT.2020 NCL`, `sRGB`, `ST 2084 (PQ)`, `ARIB STD-B67 (HLG)`, dan `nominal_peak_luminance`.
4. **Horizontal & Vertical Resizing** (separable convolution dengan filter `point`, `bilinear`, `bicubic`, `spline16`, `spline36`, `spline64`, `lanczos`)
5. **Chroma Subsampling** sesuai `chroma_location` tujuan
6. **Dither & Depth Pack** (`none`, `ordered`, `random`, `error_diffusion` -> `BYTE`/`WORD`/`HALF`)

## 5. Verifikasi Parity & Smoke Test FFmpeg

```bash
LD_PRELOAD=./target/release/libzimg.so.2 ffmpeg -y -f lavfi -i testsrc2=size=640x360:rate=24 \
  -frames:v 4 -vf "zscale=w=1280:h=720:f=lanczos:m=709:t=709:p=709" -f rawvideo /tmp/zimgrs.yuv
```

Bandingkan bit-per-bit / PSNR / max_delta terhadap output FFmpeg dengan `libzimg.so.2` C++ sistem.
