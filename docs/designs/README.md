# Design Docs

Index dokumen desain untuk `zimgrs` (pure-Rust drop-in `libzimg.so.2` HDR color & precision scaling engine):

- [zimg_pure_rust_engine.md](zimg_pure_rust_engine.md): Arsitektur workspace 4 crate (`zimgrs-core`, `zimgrs-capi`, `zimgrs-diff-test`, facade `zimgrs`), pemetaan penuh 13 simbol `libzimg.so.2`, pipeline colorspace/transfer/matrix/resampling HDR (BT.709/BT.2020/PQ/HLG), chroma siting, error-diffusion dithering, rencana `zimgrs-gpu` (`wgpu`), dan `LD_PRELOAD` ke FFmpeg `vf_zscale`.
