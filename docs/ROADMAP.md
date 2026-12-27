# Roadmap zimgrs

Status per 2026-12-27. Versi workspace target awal `0.1.0` (pra-rilis).

Legenda:

- `[x]` selesai dan sudah diverifikasi
- `[ ]` belum selesai atau sengaja ditunda

## Fase 0: Fondasi, Kontrak ABI & Differential Test Harness

- [x] **Audit simbol sistem `libzimg.so.2`** : seluruh **13 simbol `zimg_*`** dari `/lib/x86_64-linux-gnu/libzimg.so.2` dikunci di [abi_symbols_lock.txt](abi_symbols_lock.txt). FFmpeg lokal terkonfirmasi built dengan `--enable-libzimg`.
- [x] **Dokumen arsitektur & desain** : [zimg_pure_rust_engine.md](designs/zimg_pure_rust_engine.md) memetakan trust boundary, kontrak `#[repr(C)]`, pipeline HDR linear-light, chroma siting, dithering, dan strategi `wgpu`.
- [x] **Skeleton workspace 4 crate inti** : `zimgrs-core` (`#![forbid(unsafe_code)]`), `zimgrs-capi` (`cdylib` + `rlib`, target `SONAME libzimg.so.2`), `zimgrs-diff-test`, dan facade `zimgrs`.
- [ ] **Verifikasi layout `#[repr(C)]` & probe `dlopen`** : kunci ukuran/offset `zimg_image_format`, `zimg_image_buffer[_const]`, dan `zimg_graph_builder_params` terhadap `zimg.h` + `scripts/dlopen_probe.c` (`/proc/self/maps`, tanpa `libstdc++.so.6`).

## Fase 1: Pipeline Warna, Scaling & Dithering Inti (`zimgrs-core`)

- [ ] **Pixel format & unpacking/packing** : `BYTE`, `WORD` (10/12/14/16-bit), `HALF` (f16), `FLOAT` (f32), subsampling `4:2:0` / `4:2:2` / `4:4:4` / `4:0:0`, limited/full range.
- [ ] **Chroma siting & resampling separable** : `point`, `bilinear`, `bicubic`, `spline16`, `spline36`, `spline64`, `lanczos` dengan posisi chroma exact (`left`, `center`, `top_left`, `top`, `bottom_left`, `bottom`).
- [ ] **Transfer functions & colorspace HDR** : `BT.709`, `sRGB`, `ST 2084 (PQ)`, `ARIB STD-B67 (HLG)`, `BT.2020 NCL/CL`, `ICtCp`, matriks RGB <-> YCbCr & gamut conversion (`BT.2020 <-> BT.709`) dengan `nominal_peak_luminance`.
- [ ] **Dithering presisi** : `none`, `ordered` (Bayer), `random`, dan `error_diffusion` (Floyd-Steinberg).

## Fase 2: Drop-In `libzimg.so.2` & Validasi FFmpeg `LD_PRELOAD`

- [ ] **Ekspor penuh 13 simbol terkunci** di `crates/zimgrs-capi` (`SONAME libzimg.so.2`, zero `libstdc++.so.6`, seluruh `unsafe` terkarantina).
- [ ] **Corpus parity (`zimgrs-diff-test`)** : 8-bit/10-bit/16-bit/f32 gradients, zone plates, PQ/HLG HDR ramps, chroma siting edge cases. Target: PSNR >= 55 dB (f32) / max_diff <= 1 LSB (integer) terhadap `/lib/x86_64-linux-gnu/libzimg.so.2`.
- [ ] **Laporan diff HTML interaktif** : `report.json` + `report.html` menampilkan tabel PSNR/SSIM/max_delta dan heatmap visual kesalahan piksel.
- [ ] **Smoke test live FFmpeg `LD_PRELOAD`** : `LD_PRELOAD=./target/release/libzimg.so.2 ffmpeg -i in.mp4 -vf "zscale=w=1280:h=720:f=lanczos:m=709:t=709:p=709" out.mp4` cocok terhadap `libzimg` C++.
- [ ] **Hardening & fuzzing** : dimensi ganjil/ekstrem, stride negatif/tidak sejajar, `active_region`, null pointer, tanpa panic/OOM.

## Fase 3: Performa CPU & Backend GPU (`zimgrs-gpu`, opsional)

- [ ] **Tiled cache-friendly separable passes & `ScratchPool`** tanpa alokasi ulang antar frame.
- [ ] **`zimgrs-gpu` (`#![forbid(unsafe_code)]`, `wgpu`)** : WGSL compute shader untuk separable Lanczos/Spline scaling, PQ/HLG transfer + gamut mapping, dan error-diffusion/ordered dithering (target >= 10x CPU pada 4K HDR).

## Opsional & Rilis (`crates.io` / `nvm.web.id`)

- [ ] **WASM HDR Color Studio (`crates/zimgrs-web`, `web/`)** : preview live scaling & HDR transfer ramp di `https://nvm.web.id/zimgrs/studio/`.
- [ ] **CI & rilis lintas platform** : GitHub Actions, `cargo-deny`, biner prebuilt `libzimg.so.2`, publikasi **crates.io**.
- [ ] **Integrasi ke ekosistem NVM** : halaman `nvm.web.id/zimgrs/` dan pembaruan node `sws-zimg` di `/notes/ffmpeg-rust-rewrite-map/` dari *True Blindspot* ke *NVM Lab Shipped [C-ABI Drop-In]*.
