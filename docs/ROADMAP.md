# Roadmap zimgrs

Status per 2026-12-27. Versi workspace target awal `0.1.0` (pra-rilis).

Legenda:

- `[x]` selesai dan sudah diverifikasi
- `[ ]` belum selesai atau sengaja ditunda

## Fase 0: Fondasi, Kontrak ABI & Differential Test Harness

- [x] **Audit simbol sistem `libzimg.so.2`** : seluruh **13 simbol `zimg_*`** dari `/lib/x86_64-linux-gnu/libzimg.so.2` dikunci di [abi_symbols_lock.txt](abi_symbols_lock.txt). FFmpeg lokal terkonfirmasi built dengan `--enable-libzimg`.
- [x] **Dokumen arsitektur & desain** : [zimg_pure_rust_engine.md](designs/zimg_pure_rust_engine.md) memetakan trust boundary, kontrak `#[repr(C)]`, pipeline HDR linear-light, chroma siting, dithering, dan strategi `wgpu`.
- [x] **Skeleton workspace 4 crate inti** : `zimgrs-core` (`#![forbid(unsafe_code)]`), `zimgrs-capi` (`cdylib` + `rlib`, target `SONAME libzimg.so.2`), `zimgrs-diff-test`, dan facade `zimgrs`.
- [x] **Verifikasi layout `#[repr(C)]` & probe `dlopen`** : ukuran/offset `zimg_image_format` (96B), `zimg_graph_builder_params` (72B), dan `zimg_image_buffer[_const]` (104B) diverifikasi langsung terhadap `/lib/x86_64-linux-gnu/libzimg.so.2` (API 2.4 / v3.0.5) + [scripts/dlopen_probe.c](../scripts/dlopen_probe.c) (`/proc/self/maps`, nol `libstdc++.so.6`).

## Fase 1: Pipeline Warna, Scaling & Dithering Inti (`zimgrs-core`)

- [x] **Pixel format & unpacking/packing** : `BYTE`, `WORD` (10/12/14/16-bit), `HALF` (f16), `FLOAT` (f32), subsampling `4:2:0` / `4:2:2` / `4:4:4` / `4:0:0`, limited/full range.
- [x] **Chroma siting & resampling separable** : `point`, `bilinear`, `bicubic`, `spline16`, `spline36`, `spline64`, `lanczos` dengan posisi chroma exact (`left`, `center`, `top_left`, `top`, `bottom_left`, `bottom`).
- [x] **Transfer functions & colorspace HDR** : `BT.709`, `sRGB`, `ST 2084 (PQ)`, `ARIB STD-B67 (HLG)`, `BT.2020 NCL/CL`, `ICtCp`, matriks RGB <-> YCbCr & gamut conversion (`BT.2020 <-> BT.709`) dengan `nominal_peak_luminance`.
- [x] **Dithering presisi** : `none`, `ordered` (Bayer), `random`, dan `error_diffusion` (Floyd-Steinberg).

## Fase 2: Drop-In `libzimg.so.2` & Validasi FFmpeg `LD_PRELOAD`

- [x] **Ekspor penuh 13 simbol terkunci** di `crates/zimgrs-capi` (`SONAME libzimg.so.2`, zero `libstdc++.so.6`, seluruh `unsafe` terkarantina).
- [x] **Corpus parity (`zimgrs-diff-test`)** : **15/15 PASS** (seluruhnya **58.39 dB – inf dB**, **96.67% – 100.00% exact** melawan `/lib/x86_64-linux-gnu/libzimg.so.2`). **Identity inf dB (100.00%)**, **YUV420P→RGB24 inf dB (100.00%)**, **HDR PQ 79.25 dB (99.70%)**, **HDR HLG 75.50 dB (99.76%)**, **YUV444P Spline36 74.01 dB (99.74%)**, **Bicubic 71.63 dB (99.65%)**, **Spline16 71.20 dB (99.84%)**, **Chroma Center Bilinear 70.47 dB (99.42%)**, **Bilinear 69.14 dB (99.21%)**, **YUV422P Lanczos 68.70 dB (99.67%)**, **Spline36 67.48 dB (99.70%)**, **Matrix BT.709→BT.2020 66.98 dB (99.97%)**, **Lanczos 65.48 dB (99.66%)**, **10-bit Lanczos 65.44 dB (96.67%)**, **Downscale Lanczos 58.39 dB (98.92%)**.
- [x] **Laporan diff HTML & JSON** : `zimgrs-diff-test` menghasilkan `report.json` + `report.html` self-contained dengan tabel PSNR, exact match %, max diff, dan status badge.
- [x] **Smoke test live FFmpeg `LD_PRELOAD`** : terverifikasi multi-threaded `zscale` (`active_region` + exact chroma siting + `filter_param_a/b` bicubic + BT.1886/BT.2100 OOTF) pada `testsrc2` tanpa `libstdc++.so.6`.
- [x] **Hardening C ABI (`crates/zimgrs-capi/tests/hardening.rs`)** : null pointer di seluruh simbol `zimg_*`, error/clear round-trip, `select_buffer_mask`, format invalid/ganjil, stride negatif (flip vertikal), dan callback abort tanpa panic/OOM.

## Fase 3: Performa CPU & Backend GPU (`zimgrs-gpu`, opsional)

- [x] **Precomputed graph weights & `ScratchPool`** : `CompiledGraph` di `crates/zimgrs-core/src/graph.rs` mem-precompute seluruh `FilterWeights`, matriks gamut, dan shift chroma saat `zimg_filter_graph_build`, lalu memakai `ScratchPool` (plus `src_packed` di `zimgrs-capi`) tanpa alokasi ulang antar frame di *steady state*.
- [x] **`zimgrs-gpu` (`#![forbid(unsafe_code)]`, `wgpu` 24)** : WGSL compute shader untuk separable Lanczos/Spline scaling (`resample.wgsl`), PQ/HLG transfer + gamut mapping (`colorspace.wgsl`), dan ordered Bayer dithering (`dither.wgsl`). Diverifikasi langsung pada **Colab NVIDIA Tesla T4 (`DiscreteGpu`, Vulkan)**:
  - **Lanczos 1080p→4K:** CPU `106.37 ms` vs GPU **`1.15 ms`** (**`92.8×` speedup**), `max_err = 0.000000`, **`PSNR = 148.04 dB`**.
  - **HDR 4K BT.709→PQ BT.2020:** CPU `2626.23 ms` vs GPU **`1.31 ms`** (**`2000.6×` speedup**), `max_err = (0.00001, 0.00000, 0.00000)`, **`PSNR(Y) = 116.66 dB`**.

## Opsional & Rilis (`crates.io` / `nvm.web.id`)

- [x] **WASM HDR Color Studio (`crates/zimgrs-web`, `web/`)** : `#![forbid(unsafe_code)]`, compiled ke `wasm32-unknown-unknown` (**`83 KB`** `.wasm` via `wasm-bindgen`) dengan preview live scaling 7 filter, transfer HDR PQ/HLG/BT.709/sRGB + grafik SVG, peak luminance slider, dan 4 mode dithering.
- [ ] **CI & rilis lintas platform** : GitHub Actions, `cargo-deny`, biner prebuilt `libzimg.so.2`, publikasi **crates.io**.
- [ ] **Integrasi ke ekosistem NVM** : halaman `nvm.web.id/zimgrs/` dan pembaruan node `sws-zimg` di `/notes/ffmpeg-rust-rewrite-map/` dari *True Blindspot* ke *NVM Lab Shipped [C-ABI Drop-In]*.
