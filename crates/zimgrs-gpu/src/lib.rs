#![forbid(unsafe_code)]

//! Pure-Rust `wgpu` compute backend for `zimgrs` (separable Lanczos/Spline scaling,
//! HDR PQ/HLG colorspace conversion, and Bayer ordered dithering).

use std::fmt;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use zimgrs_core::{
    gamut_matrix, ColorFamily, ColorspaceParams, FilterWeights, MatrixCoefficients, PlaneF32,
    ResampleFilter, TransferCharacteristics,
};

pub const SHADER_RESAMPLE: &str = include_str!("shaders/resample.wgsl");
pub const SHADER_COLORSPACE: &str = include_str!("shaders/colorspace.wgsl");
pub const SHADER_DITHER: &str = include_str!("shaders/dither.wgsl");

#[derive(Debug)]
pub enum GpuError {
    NoAdapter,
    RequestDevice(wgpu::RequestDeviceError),
    BufferMap(wgpu::BufferAsyncError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter => write!(f, "no compatible wgpu adapter found"),
            GpuError::RequestDevice(e) => write!(f, "request_device failed: {e}"),
            GpuError::BufferMap(e) => write!(f, "buffer map failed: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

pub type Result<T> = std::result::Result<T, GpuError>;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResampleParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    horizontal: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WeightEntry {
    left: u32,
    offset: u32,
    count: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorspaceUniform {
    count: u32,
    src_family: u32,
    dst_family: u32,
    src_transfer: u32,
    dst_transfer: u32,
    src_matrix: u32,
    dst_matrix: u32,
    display_ref: u32,
    src_peak: f32,
    dst_peak: f32,
    _pad0: f32,
    _pad1: f32,
    gamut_row0: [f32; 4],
    gamut_row1: [f32; 4],
    gamut_row2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DitherUniform {
    width: u32,
    height: u32,
    offset: f32,
    inv_scale: f32,
    max_val: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Manages the `wgpu` device, queue, and compiled compute pipelines.
pub struct GpuContext {
    pub adapter_info: wgpu::AdapterInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    resample_pipeline: wgpu::ComputePipeline,
    colorspace_pipeline: wgpu::ComputePipeline,
    dither_pipeline: wgpu::ComputePipeline,
}

impl GpuContext {
    /// Initializes a high-performance `wgpu` compute context synchronously.
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    /// Initializes a high-performance `wgpu` compute context asynchronously.
    pub async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;

        let adapter_info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("zimgrs-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(GpuError::RequestDevice)?;

        let resample_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zimgrs_resample"),
            source: wgpu::ShaderSource::Wgsl(SHADER_RESAMPLE.into()),
        });
        let resample_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zimgrs_resample_pipeline"),
            layout: None,
            module: &resample_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let colorspace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zimgrs_colorspace"),
            source: wgpu::ShaderSource::Wgsl(SHADER_COLORSPACE.into()),
        });
        let colorspace_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("zimgrs_colorspace_pipeline"),
                layout: None,
                module: &colorspace_shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let dither_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zimgrs_dither"),
            source: wgpu::ShaderSource::Wgsl(SHADER_DITHER.into()),
        });
        let dither_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zimgrs_dither_pipeline"),
            layout: None,
            module: &dither_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            adapter_info,
            device,
            queue,
            resample_pipeline,
            colorspace_pipeline,
            dither_pipeline,
        })
    }

    fn flatten_weights(fw: &FilterWeights) -> (Vec<WeightEntry>, Vec<f32>) {
        let mut entries = Vec::with_capacity(fw.rows.len());
        let mut flat = Vec::new();
        for row in &fw.rows {
            entries.push(WeightEntry {
                left: row.left as u32,
                offset: flat.len() as u32,
                count: row.weights.len() as u32,
                _pad: 0,
            });
            flat.extend_from_slice(&row.weights);
        }
        (entries, flat)
    }

    fn readback_f32(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<f32>> {
        let byte_len = (count * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .unwrap()
            .map_err(GpuError::BufferMap)?;

        let view = slice.get_mapped_range();
        let data: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(data)
    }

    /// Runs separable 2D resampling on the GPU and returns `(result_plane, compute_only_ms)`.
    pub fn resample_plane_2d(
        &self,
        src: &PlaneF32,
        dst_w: usize,
        dst_h: usize,
        filter: ResampleFilter,
        lanczos_taps: u32,
        iterations: usize,
    ) -> Result<(PlaneF32, f64)> {
        let wx = FilterWeights::build_with_bicubic(
            filter,
            src.width,
            dst_w,
            0.0,
            src.width as f64,
            lanczos_taps,
            0.0,
            0.5,
        );
        let wy = FilterWeights::build_with_bicubic(
            filter,
            src.height,
            dst_h,
            0.0,
            src.height as f64,
            lanczos_taps,
            0.0,
            0.5,
        );
        let (ex, fx) = Self::flatten_weights(&wx);
        let (ey, fy) = Self::flatten_weights(&wy);

        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("src_plane"),
                contents: bytemuck::cast_slice(&src.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let tmp_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tmp_plane"),
            size: (dst_w * src.height * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dst_plane"),
            size: (dst_w * dst_h * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let ex_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("entries_x"),
                contents: bytemuck::cast_slice(&ex),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let fx_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("weights_x"),
                contents: bytemuck::cast_slice(&fx),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ey_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("entries_y"),
                contents: bytemuck::cast_slice(&ey),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let fy_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("weights_y"),
                contents: bytemuck::cast_slice(&fy),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let ph_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params_h"),
                contents: bytemuck::bytes_of(&ResampleParams {
                    src_w: src.width as u32,
                    src_h: src.height as u32,
                    dst_w: dst_w as u32,
                    dst_h: src.height as u32,
                    horizontal: 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let pv_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params_v"),
                contents: bytemuck::bytes_of(&ResampleParams {
                    src_w: dst_w as u32,
                    src_h: src.height as u32,
                    dst_w: dst_w as u32,
                    dst_h: dst_h as u32,
                    horizontal: 0,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bgl = self.resample_pipeline.get_bind_group_layout(0);
        let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_h"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ph_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tmp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ex_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: fx_buf.as_entire_binding(),
                },
            ],
        });
        let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_v"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pv_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tmp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ey_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: fy_buf.as_entire_binding(),
                },
            ],
        });

        let iters = iterations.max(1);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("resample_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.resample_pipeline);
                pass.set_bind_group(0, &bg_h, &[]);
                pass.dispatch_workgroups(
                    (dst_w as u32).div_ceil(16),
                    (src.height as u32).div_ceil(16),
                    1,
                );
                pass.set_bind_group(0, &bg_v, &[]);
                pass.dispatch_workgroups(
                    (dst_w as u32).div_ceil(16),
                    (dst_h as u32).div_ceil(16),
                    1,
                );
            }
            self.queue.submit(Some(enc.finish()));
        }
        self.device.poll(wgpu::Maintain::Wait);
        let ms_per_iter = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let data = self.readback_f32(&dst_buf, dst_w * dst_h)?;
        Ok((
            PlaneF32 {
                width: dst_w,
                height: dst_h,
                data,
            },
            ms_per_iter,
        ))
    }

    /// Runs GPU HDR/SDR colorspace conversion on 3 equal-sized `PlaneF32` planes.
    /// Returns `(out0, out1, out2, compute_only_ms)`.
    pub fn convert_colorspace(
        &self,
        p0: &PlaneF32,
        p1: &PlaneF32,
        p2: &PlaneF32,
        src: ColorspaceParams,
        dst: ColorspaceParams,
        iterations: usize,
    ) -> Result<(PlaneF32, PlaneF32, PlaneF32, f64)> {
        let count = p0.data.len();
        let g = gamut_matrix(src.primaries, dst.primaries);
        let map_fam = |f: ColorFamily| match f {
            ColorFamily::Grey => 0,
            ColorFamily::Rgb => 1,
            ColorFamily::Yuv => 2,
        };
        let map_tf = |t: TransferCharacteristics| match t {
            TransferCharacteristics::Linear => 0,
            TransferCharacteristics::Bt709
            | TransferCharacteristics::Bt601
            | TransferCharacteristics::Bt2020_10
            | TransferCharacteristics::Bt2020_12 => 1,
            TransferCharacteristics::Iec61966_2_1 => 2,
            TransferCharacteristics::St2084 => 3,
            TransferCharacteristics::StdB67 => 4,
            _ => 0,
        };
        let map_m = |m: MatrixCoefficients| match m {
            MatrixCoefficients::Rgb => 0,
            MatrixCoefficients::Bt709 | MatrixCoefficients::Unspecified => 1,
            MatrixCoefficients::Bt470bg | MatrixCoefficients::Smpte170m => 2,
            MatrixCoefficients::Bt2020Ncl | MatrixCoefficients::Bt2020Cl => 3,
            _ => 1,
        };
        let display_ref = matches!(
            src.transfer,
            TransferCharacteristics::St2084 | TransferCharacteristics::StdB67
        ) || matches!(
            dst.transfer,
            TransferCharacteristics::St2084 | TransferCharacteristics::StdB67
        );

        let uniform = ColorspaceUniform {
            count: count as u32,
            src_family: map_fam(src.family),
            dst_family: map_fam(dst.family),
            src_transfer: map_tf(src.transfer),
            dst_transfer: map_tf(dst.transfer),
            src_matrix: map_m(src.matrix),
            dst_matrix: map_m(dst.matrix),
            display_ref: display_ref as u32,
            src_peak: src.nominal_peak_luminance as f32,
            dst_peak: dst.nominal_peak_luminance as f32,
            _pad0: 0.0,
            _pad1: 0.0,
            gamut_row0: [g[0][0] as f32, g[0][1] as f32, g[0][2] as f32, 0.0],
            gamut_row1: [g[1][0] as f32, g[1][1] as f32, g[1][2] as f32, 0.0],
            gamut_row2: [g[2][0] as f32, g[2][1] as f32, g[2][2] as f32, 0.0],
        };

        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cs_params"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let byte_len = (count * 4) as u64;
        let s0 = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("src0"),
                contents: bytemuck::cast_slice(&p0.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let s1 = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("src1"),
                contents: bytemuck::cast_slice(&p1.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let s2 = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("src2"),
                contents: bytemuck::cast_slice(&p2.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let b0 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dst0"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let b1 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dst1"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let b2 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dst2"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bgl = self.colorspace_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cs_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: s0.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: s1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: s2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b0.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: b1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: b2.as_entire_binding(),
                },
            ],
        });

        let iters = iterations.max(1);
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("colorspace_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.colorspace_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups((count as u32).div_ceil(256), 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
        }
        self.device.poll(wgpu::Maintain::Wait);
        let ms_per_iter = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let d0 = self.readback_f32(&b0, count)?;
        let d1 = self.readback_f32(&b1, count)?;
        let d2 = self.readback_f32(&b2, count)?;
        Ok((
            PlaneF32 {
                width: p0.width,
                height: p0.height,
                data: d0,
            },
            PlaneF32 {
                width: p1.width,
                height: p1.height,
                data: d1,
            },
            PlaneF32 {
                width: p2.width,
                height: p2.height,
                data: d2,
            },
            ms_per_iter,
        ))
    }

    /// Runs GPU 8x8 Bayer ordered dithering + quantization on a `PlaneF32`.
    /// Returns quantized float values clamped to `[0, (1 << depth) - 1]`.
    pub fn dither_plane(
        &self,
        src: &PlaneF32,
        depth: u32,
        range: zimgrs_core::PixelRange,
        is_chroma: bool,
    ) -> Result<PlaneF32> {
        let (offset, scale) = zimgrs_core::range_params(depth, range, is_chroma);
        let inv_scale = 1.0 / scale;
        let max_val = ((1u32 << depth) - 1) as f32;
        let count = src.width * src.height;

        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dither_params"),
                contents: bytemuck::bytes_of(&DitherUniform {
                    width: src.width as u32,
                    height: src.height as u32,
                    offset: offset as f32,
                    inv_scale: inv_scale as f32,
                    max_val,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dither_src"),
                contents: bytemuck::cast_slice(&src.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dither_dst"),
            size: (count * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bgl = self.dither_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dither_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dither_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dither_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                (src.width as u32).div_ceil(16),
                (src.height as u32).div_ceil(16),
                1,
            );
        }
        self.queue.submit(Some(enc.finish()));

        let data = self.readback_f32(&dst_buf, count)?;
        Ok(PlaneF32 {
            width: src.width,
            height: src.height,
            data,
        })
    }

    /// Fused single-encoder GPU pipeline: runs HDR/SDR `colorspace.wgsl` followed by
    /// Bayer 8x8 `dither.wgsl` on all 3 planes with **zero intermediate PCIe readbacks**.
    #[allow(clippy::too_many_arguments)]
    pub fn convert_and_dither_fused(
        &self,
        p0: &PlaneF32,
        p1: &PlaneF32,
        p2: &PlaneF32,
        src: ColorspaceParams,
        dst: ColorspaceParams,
        depth: u32,
        range: zimgrs_core::PixelRange,
    ) -> Result<(PlaneF32, PlaneF32, PlaneF32, f64)> {
        let count = p0.data.len();
        let byte_len = (count * 4) as u64;
        let g = gamut_matrix(src.primaries, dst.primaries);
        let map_fam = |f: ColorFamily| match f {
            ColorFamily::Grey => 0,
            ColorFamily::Rgb => 1,
            ColorFamily::Yuv => 2,
        };
        let map_tf = |t: TransferCharacteristics| match t {
            TransferCharacteristics::Linear => 0,
            TransferCharacteristics::Bt709
            | TransferCharacteristics::Bt601
            | TransferCharacteristics::Bt2020_10
            | TransferCharacteristics::Bt2020_12 => 1,
            TransferCharacteristics::Iec61966_2_1 => 2,
            TransferCharacteristics::St2084 => 3,
            TransferCharacteristics::StdB67 => 4,
            _ => 0,
        };
        let map_m = |m: MatrixCoefficients| match m {
            MatrixCoefficients::Rgb => 0,
            MatrixCoefficients::Bt709 | MatrixCoefficients::Unspecified => 1,
            MatrixCoefficients::Bt470bg | MatrixCoefficients::Smpte170m => 2,
            MatrixCoefficients::Bt2020Ncl | MatrixCoefficients::Bt2020Cl => 3,
            _ => 1,
        };
        let display_ref = matches!(
            src.transfer,
            TransferCharacteristics::St2084 | TransferCharacteristics::StdB67
        ) || matches!(
            dst.transfer,
            TransferCharacteristics::St2084 | TransferCharacteristics::StdB67
        );

        let cs_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fused_cs_params"),
                contents: bytemuck::bytes_of(&ColorspaceUniform {
                    count: count as u32,
                    src_family: map_fam(src.family),
                    dst_family: map_fam(dst.family),
                    src_transfer: map_tf(src.transfer),
                    dst_transfer: map_tf(dst.transfer),
                    src_matrix: map_m(src.matrix),
                    dst_matrix: map_m(dst.matrix),
                    display_ref: display_ref as u32,
                    src_peak: src.nominal_peak_luminance as f32,
                    dst_peak: dst.nominal_peak_luminance as f32,
                    _pad0: 0.0,
                    _pad1: 0.0,
                    gamut_row0: [g[0][0] as f32, g[0][1] as f32, g[0][2] as f32, 0.0],
                    gamut_row1: [g[1][0] as f32, g[1][1] as f32, g[1][2] as f32, 0.0],
                    gamut_row2: [g[2][0] as f32, g[2][1] as f32, g[2][2] as f32, 0.0],
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let s0 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_s0"),
            contents: bytemuck::cast_slice(&p0.data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let s1 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_s1"),
            contents: bytemuck::cast_slice(&p1.data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let s2 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_s2"),
            contents: bytemuck::cast_slice(&p2.data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let mid = [0, 1, 2].map(|_| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fused_mid"),
                size: byte_len,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let out = [0, 1, 2].map(|_| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fused_out"),
                size: byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });

        let cs_bgl = self.colorspace_pipeline.get_bind_group_layout(0);
        let cs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused_cs_bg"),
            layout: &cs_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: s0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: s1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: s2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: mid[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mid[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: mid[2].as_entire_binding() },
            ],
        });

        let d_bgl = self.dither_pipeline.get_bind_group_layout(0);
        let max_val = ((1u32 << depth) - 1) as f32;
        let d_bgs: Vec<wgpu::BindGroup> = (0..3)
            .map(|p| {
                let is_chroma = dst.family == ColorFamily::Yuv && p > 0;
                let (offset, scale) = zimgrs_core::range_params(depth, range, is_chroma);
                let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("fused_dither_params"),
                    contents: bytemuck::bytes_of(&DitherUniform {
                        width: p0.width as u32,
                        height: p0.height as u32,
                        offset: offset as f32,
                        inv_scale: (1.0 / scale) as f32,
                        max_val,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fused_dither_bg"),
                    layout: &d_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: mid[p].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: out[p].as_entire_binding() },
                    ],
                })
            })
            .collect();

        let t0 = std::time::Instant::now();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fused_pipeline"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.colorspace_pipeline);
            pass.set_bind_group(0, &cs_bg, &[]);
            pass.dispatch_workgroups((count as u32).div_ceil(256), 1, 1);

            pass.set_pipeline(&self.dither_pipeline);
            let gx = (p0.width as u32).div_ceil(16);
            let gy = (p0.height as u32).div_ceil(16);
            for bg in &d_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let d0 = self.readback_f32(&out[0], count)?;
        let d1 = self.readback_f32(&out[1], count)?;
        let d2 = self.readback_f32(&out[2], count)?;
        Ok((
            PlaneF32 { width: p0.width, height: p0.height, data: d0 },
            PlaneF32 { width: p1.width, height: p1.height, data: d1 },
            PlaneF32 { width: p2.width, height: p2.height, data: d2 },
            ms,
        ))
    }
}
