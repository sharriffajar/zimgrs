# zimgrs

**Pure-Rust HDR color pipeline and precision scaling engine** targeting drop-in `libzimg.so.2` C ABI compatibility for FFmpeg (`zscale`), VapourSynth, and Av1an, with zero C++ (`libstdc++.so.6`) dependencies.

- **Design Doc:** [docs/designs/zimg_pure_rust_engine.md](docs/designs/zimg_pure_rust_engine.md)
- **Roadmap:** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Locked ABI Symbols:** [docs/abi_symbols_lock.txt](docs/abi_symbols_lock.txt) (13 `zimg_*` symbols audited from `/lib/x86_64-linux-gnu/libzimg.so.2`)
- **License:** Dual-licensed under MIT or Apache-2.0.

## Workspace Structure

- **`crates/zimgrs`**: Public facade crate (`#![forbid(unsafe_code)]`).
- **`crates/zimgrs-core`**: Pure-Rust colorspace, transfer (PQ/HLG/BT.709/BT.2020), chroma siting, scaling, and dithering engine (`#![forbid(unsafe_code)]`).
- **`crates/zimgrs-capi`**: Drop-in `libzimg.so.2` C ABI layer (`cdylib` + `rlib`, `SONAME libzimg.so.2`). All `unsafe` code is isolated here.
- **`crates/zimgrs-diff-test`**: Dev-only differential test harness comparing `zimgrs` against system `libzimg.so.2`.
