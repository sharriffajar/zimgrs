//! Drop-in `libzimg.so.2` C ABI boundary for `zimgrs`.
//!
//! All `unsafe` code in the workspace is strictly isolated in this crate.
//! Exports all 13 locked `zimg_*` symbols from `docs/abi_symbols_lock.txt`.

#![allow(non_camel_case_types)]

use std::cell::RefCell;
use std::ffi::{c_char, c_double, c_int, c_uint, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::Mutex;

use zimgrs_core::{
    ActiveRegion, ChromaLocation, ColorFamily, ColorPrimaries, CompiledGraph, DitherType,
    ImageFormat, MatrixCoefficients, PixelRange, PixelType, PipelineParams, ResampleFilter,
    ScratchPool, TransferCharacteristics,
};

pub const ZIMG_API_VERSION_MAJOR: c_uint = 2;
pub const ZIMG_API_VERSION_MINOR: c_uint = 4;
pub const ZIMG_API_VERSION: c_uint = (ZIMG_API_VERSION_MAJOR << 8) | ZIMG_API_VERSION_MINOR;

pub const ZIMG_BUFFER_MAX: c_uint = u32::MAX;

// zimg_error_code_e
pub const ZIMG_ERROR_SUCCESS: c_int = 0;
pub const ZIMG_ERROR_OUT_OF_MEMORY: c_int = 1;
pub const ZIMG_ERROR_USER_CALLBACK_FAILED: c_int = 2;
pub const ZIMG_ERROR_LOGIC_ERROR: c_int = 1024;
pub const ZIMG_ERROR_ILLEGAL_ARGUMENT: c_int = 2048;
pub const ZIMG_ERROR_UNSUPPORTED_OPERATION: c_int = 3072;

// zimg_pixel_type_e
const ZIMG_PIXEL_BYTE: c_int = 0;
const ZIMG_PIXEL_WORD: c_int = 1;
const ZIMG_PIXEL_HALF: c_int = 2;
const ZIMG_PIXEL_FLOAT: c_int = 3;

// zimg_color_family_e
const ZIMG_COLOR_GREY: c_int = 0;
const ZIMG_COLOR_RGB: c_int = 1;
const ZIMG_COLOR_YUV: c_int = 2;

// zimg_pixel_range_e
const ZIMG_RANGE_LIMITED: c_int = 0;
const ZIMG_RANGE_FULL: c_int = 1;

// zimg_chroma_location_e
const ZIMG_CHROMA_LEFT: c_int = 0;
const ZIMG_CHROMA_CENTER: c_int = 1;
const ZIMG_CHROMA_TOP_LEFT: c_int = 2;
const ZIMG_CHROMA_TOP: c_int = 3;
const ZIMG_CHROMA_BOTTOM_LEFT: c_int = 4;
const ZIMG_CHROMA_BOTTOM: c_int = 5;

// zimg_resample_filter_e
const ZIMG_RESIZE_POINT: c_int = 0;
const ZIMG_RESIZE_BILINEAR: c_int = 1;
const ZIMG_RESIZE_BICUBIC: c_int = 2;
const ZIMG_RESIZE_SPLINE16: c_int = 3;
const ZIMG_RESIZE_SPLINE36: c_int = 4;
const ZIMG_RESIZE_SPLINE64: c_int = 5;
const ZIMG_RESIZE_LANCZOS: c_int = 6;

// zimg_dither_type_e
const ZIMG_DITHER_NONE: c_int = 0;
const ZIMG_DITHER_ORDERED: c_int = 1;
const ZIMG_DITHER_RANDOM: c_int = 2;
const ZIMG_DITHER_ERROR_DIFFUSION: c_int = 3;

// zimg_cpu_type_e
const ZIMG_CPU_AUTO: c_int = 1;

// zimg_matrix_coefficients_e
const ZIMG_MATRIX_RGB: c_int = 0;
const ZIMG_MATRIX_BT709: c_int = 1;
const ZIMG_MATRIX_UNSPECIFIED: c_int = 2;
const ZIMG_MATRIX_BT470_BG: c_int = 5;
const ZIMG_MATRIX_ST170_M: c_int = 6;
const ZIMG_MATRIX_YCGCO: c_int = 8;
const ZIMG_MATRIX_BT2020_NCL: c_int = 9;
const ZIMG_MATRIX_BT2020_CL: c_int = 10;
const ZIMG_MATRIX_ICTCP: c_int = 14;

// zimg_transfer_characteristics_e
const ZIMG_TRANSFER_BT709: c_int = 1;
const ZIMG_TRANSFER_UNSPECIFIED: c_int = 2;
const ZIMG_TRANSFER_BT470_M: c_int = 4;
const ZIMG_TRANSFER_BT470_BG: c_int = 5;
const ZIMG_TRANSFER_BT601: c_int = 6;
const ZIMG_TRANSFER_ST240_M: c_int = 7;
const ZIMG_TRANSFER_LINEAR: c_int = 8;
const ZIMG_TRANSFER_IEC_61966_2_1: c_int = 13;
const ZIMG_TRANSFER_BT2020_10: c_int = 14;
const ZIMG_TRANSFER_BT2020_12: c_int = 15;
const ZIMG_TRANSFER_ST2084: c_int = 16;
const ZIMG_TRANSFER_ARIB_B67: c_int = 18;

// zimg_color_primaries_e
const ZIMG_PRIMARIES_BT709: c_int = 1;
const ZIMG_PRIMARIES_UNSPECIFIED: c_int = 2;
const ZIMG_PRIMARIES_BT470_M: c_int = 4;
const ZIMG_PRIMARIES_BT470_BG: c_int = 5;
const ZIMG_PRIMARIES_ST170_M: c_int = 6;
const ZIMG_PRIMARIES_ST240_M: c_int = 7;
const ZIMG_PRIMARIES_BT2020: c_int = 9;
const ZIMG_PRIMARIES_ST431_2: c_int = 11;
const ZIMG_PRIMARIES_ST432_1: c_int = 12;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zimg_image_format_active_region {
    pub left: c_double,
    pub top: c_double,
    pub width: c_double,
    pub height: c_double,
}

/// Exact `#[repr(C)]` layout matching `/lib/x86_64-linux-gnu/libzimg.so.2` (API 2.4, 96 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zimg_image_format {
    pub version: c_uint,
    pub width: c_uint,
    pub height: c_uint,
    pub pixel_type: c_int,
    pub subsample_w: c_uint,
    pub subsample_h: c_uint,
    pub color_family: c_int,
    pub matrix_coefficients: c_int,
    pub transfer_characteristics: c_int,
    pub color_primaries: c_int,
    pub depth: c_uint,
    pub pixel_range: c_int,
    pub field_parity: c_int,
    pub chroma_location: c_int,
    pub active_region: zimg_image_format_active_region,
    pub alpha: c_int,
}

/// Exact `#[repr(C)]` layout matching `/lib/x86_64-linux-gnu/libzimg.so.2` (API 2.4, 72 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zimg_graph_builder_params {
    pub version: c_uint,
    pub resample_filter: c_int,
    pub filter_param_a: c_double,
    pub filter_param_b: c_double,
    pub resample_filter_uv: c_int,
    pub filter_param_a_uv: c_double,
    pub filter_param_b_uv: c_double,
    pub dither_type: c_int,
    pub cpu_type: c_int,
    pub nominal_peak_luminance: c_double,
    pub allow_approximate_gamma: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zimg_image_buffer_plane_const {
    pub data: *const c_void,
    pub stride: isize,
    pub mask: c_uint,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zimg_image_buffer_plane {
    pub data: *mut c_void,
    pub stride: isize,
    pub mask: c_uint,
}

/// Exact `#[repr(C)]` layout matching `zimg_image_buffer_const` (104 bytes on x86_64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zimg_image_buffer_const {
    pub version: c_uint,
    pub plane: [zimg_image_buffer_plane_const; 4],
}

/// Exact `#[repr(C)]` layout matching `zimg_image_buffer` (104 bytes on x86_64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct zimg_image_buffer {
    pub version: c_uint,
    pub plane: [zimg_image_buffer_plane; 4],
}

pub type zimg_filter_graph_callback =
    Option<unsafe extern "C" fn(user: *mut c_void, i: c_uint, left: c_uint, right: c_uint) -> c_int>;

struct GraphState {
    src_packed: Vec<Vec<u8>>,
    scratch: ScratchPool,
}

/// Opaque compiled filter graph handle.
pub struct zimg_filter_graph {
    compiled: CompiledGraph,
    state: Mutex<GraphState>,
}

#[derive(Default)]
struct LastError {
    code: c_int,
    msg: Vec<u8>, // NUL-terminated UTF-8
}

thread_local! {
    static LAST_ERROR: RefCell<LastError> = RefCell::new(LastError::default());
}

fn set_last_error(code: c_int, message: &str) {
    LAST_ERROR.with(|slot| {
        let mut err = slot.borrow_mut();
        err.code = code;
        err.msg.clear();
        err.msg.extend_from_slice(message.as_bytes());
        err.msg.push(0);
    });
}

fn map_pixel_type(v: c_int) -> Result<PixelType, (c_int, &'static str)> {
    match v {
        ZIMG_PIXEL_BYTE => Ok(PixelType::Byte),
        ZIMG_PIXEL_WORD => Ok(PixelType::Word),
        ZIMG_PIXEL_HALF => Ok(PixelType::Half),
        ZIMG_PIXEL_FLOAT => Ok(PixelType::Float),
        _ => Err((ZIMG_ERROR_ILLEGAL_ARGUMENT, "invalid pixel_type")),
    }
}

fn map_color_family(v: c_int) -> Result<ColorFamily, (c_int, &'static str)> {
    match v {
        ZIMG_COLOR_GREY => Ok(ColorFamily::Grey),
        ZIMG_COLOR_RGB => Ok(ColorFamily::Rgb),
        ZIMG_COLOR_YUV => Ok(ColorFamily::Yuv),
        _ => Err((ZIMG_ERROR_ILLEGAL_ARGUMENT, "invalid color_family")),
    }
}

fn map_pixel_range(v: c_int) -> Result<PixelRange, (c_int, &'static str)> {
    match v {
        ZIMG_RANGE_LIMITED => Ok(PixelRange::Limited),
        ZIMG_RANGE_FULL => Ok(PixelRange::Full),
        _ => Err((ZIMG_ERROR_ILLEGAL_ARGUMENT, "invalid pixel_range")),
    }
}

fn map_chroma_location(v: c_int) -> ChromaLocation {
    match v {
        ZIMG_CHROMA_CENTER => ChromaLocation::Center,
        ZIMG_CHROMA_TOP_LEFT => ChromaLocation::TopLeft,
        ZIMG_CHROMA_TOP => ChromaLocation::Top,
        ZIMG_CHROMA_BOTTOM_LEFT => ChromaLocation::BottomLeft,
        ZIMG_CHROMA_BOTTOM => ChromaLocation::Bottom,
        _ => ChromaLocation::Left,
    }
}

fn map_matrix(v: c_int) -> MatrixCoefficients {
    match v {
        ZIMG_MATRIX_RGB => MatrixCoefficients::Rgb,
        ZIMG_MATRIX_BT709 => MatrixCoefficients::Bt709,
        ZIMG_MATRIX_BT470_BG => MatrixCoefficients::Bt470bg,
        ZIMG_MATRIX_ST170_M => MatrixCoefficients::Smpte170m,
        ZIMG_MATRIX_YCGCO => MatrixCoefficients::Ycgco,
        ZIMG_MATRIX_BT2020_NCL => MatrixCoefficients::Bt2020Ncl,
        ZIMG_MATRIX_BT2020_CL => MatrixCoefficients::Bt2020Cl,
        ZIMG_MATRIX_ICTCP => MatrixCoefficients::Ictcp,
        _ => MatrixCoefficients::Unspecified,
    }
}

fn map_transfer(v: c_int) -> TransferCharacteristics {
    match v {
        ZIMG_TRANSFER_BT709 => TransferCharacteristics::Bt709,
        ZIMG_TRANSFER_BT470_M => TransferCharacteristics::Bt470m,
        ZIMG_TRANSFER_BT470_BG => TransferCharacteristics::Bt470bg,
        ZIMG_TRANSFER_BT601 => TransferCharacteristics::Bt601,
        ZIMG_TRANSFER_ST240_M => TransferCharacteristics::Smpte240m,
        ZIMG_TRANSFER_LINEAR => TransferCharacteristics::Linear,
        ZIMG_TRANSFER_IEC_61966_2_1 => TransferCharacteristics::Iec61966_2_1,
        ZIMG_TRANSFER_BT2020_10 => TransferCharacteristics::Bt2020_10,
        ZIMG_TRANSFER_BT2020_12 => TransferCharacteristics::Bt2020_12,
        ZIMG_TRANSFER_ST2084 => TransferCharacteristics::St2084,
        ZIMG_TRANSFER_ARIB_B67 => TransferCharacteristics::StdB67,
        _ => TransferCharacteristics::Unspecified,
    }
}

fn map_primaries(v: c_int) -> ColorPrimaries {
    match v {
        ZIMG_PRIMARIES_BT709 => ColorPrimaries::Bt709,
        ZIMG_PRIMARIES_BT470_M => ColorPrimaries::Bt470m,
        ZIMG_PRIMARIES_BT470_BG => ColorPrimaries::Bt470bg,
        ZIMG_PRIMARIES_ST170_M => ColorPrimaries::Smpte170m,
        ZIMG_PRIMARIES_ST240_M => ColorPrimaries::Smpte240m,
        ZIMG_PRIMARIES_BT2020 => ColorPrimaries::Bt2020,
        ZIMG_PRIMARIES_ST431_2 => ColorPrimaries::St431_2,
        ZIMG_PRIMARIES_ST432_1 => ColorPrimaries::St432_1,
        _ => ColorPrimaries::Unspecified,
    }
}

fn map_filter(v: c_int) -> ResampleFilter {
    match v {
        ZIMG_RESIZE_POINT => ResampleFilter::Point,
        ZIMG_RESIZE_BILINEAR => ResampleFilter::Bilinear,
        ZIMG_RESIZE_BICUBIC => ResampleFilter::Bicubic,
        ZIMG_RESIZE_SPLINE16 => ResampleFilter::Spline16,
        ZIMG_RESIZE_SPLINE36 => ResampleFilter::Spline36,
        ZIMG_RESIZE_SPLINE64 => ResampleFilter::Spline64,
        ZIMG_RESIZE_LANCZOS => ResampleFilter::Lanczos,
        _ => ResampleFilter::Bicubic,
    }
}

fn map_dither(v: c_int) -> DitherType {
    match v {
        ZIMG_DITHER_ORDERED => DitherType::Ordered,
        ZIMG_DITHER_RANDOM => DitherType::Random,
        ZIMG_DITHER_ERROR_DIFFUSION => DitherType::ErrorDiffusion,
        _ => DitherType::None,
    }
}

fn convert_format(
    raw: &zimg_image_format,
    peak_luminance: f64,
) -> Result<ImageFormat, (c_int, String)> {
    let pixel_type = map_pixel_type(raw.pixel_type).map_err(|(c, m)| (c, m.to_string()))?;
    let color_family = map_color_family(raw.color_family).map_err(|(c, m)| (c, m.to_string()))?;
    let pixel_range = if color_family == ColorFamily::Rgb {
        PixelRange::Full
    } else {
        map_pixel_range(raw.pixel_range).map_err(|(c, m)| (c, m.to_string()))?
    };
    let depth = if raw.depth == 0 {
        pixel_type.default_depth()
    } else {
        raw.depth
    };
    let fmt = ImageFormat {
        width: raw.width as usize,
        height: raw.height as usize,
        pixel_type,
        depth,
        pixel_range,
        color_family,
        subsample_w: raw.subsample_w,
        subsample_h: raw.subsample_h,
        chroma_location: map_chroma_location(raw.chroma_location),
        matrix_coefficients: if color_family == ColorFamily::Rgb {
            MatrixCoefficients::Rgb
        } else {
            map_matrix(raw.matrix_coefficients)
        },
        transfer_characteristics: map_transfer(raw.transfer_characteristics),
        color_primaries: map_primaries(raw.color_primaries),
        nominal_peak_luminance: peak_luminance,
    };
    fmt.validate()
        .map_err(|e| (ZIMG_ERROR_ILLEGAL_ARGUMENT, e.to_string()))?;
    Ok(fmt)
}

// ---------------------------------------------------------------------------
// 1. Version & error reporting (4 symbols)
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn zimg_get_api_version(major: *mut c_uint, minor: *mut c_uint) {
    if !major.is_null() {
        *major = ZIMG_API_VERSION_MAJOR;
    }
    if !minor.is_null() {
        *minor = ZIMG_API_VERSION_MINOR;
    }
}

#[no_mangle]
pub unsafe extern "C" fn zimg_get_version_info(
    major: *mut c_uint,
    minor: *mut c_uint,
    micro: *mut c_uint,
) {
    if !major.is_null() {
        *major = 3;
    }
    if !minor.is_null() {
        *minor = 0;
    }
    if !micro.is_null() {
        *micro = 5;
    }
}

#[no_mangle]
pub unsafe extern "C" fn zimg_get_last_error(err_msg: *mut c_char, n: usize) -> c_int {
    LAST_ERROR.with(|slot| {
        let err = slot.borrow();
        if !err_msg.is_null() && n > 0 {
            if err.msg.is_empty() {
                *err_msg = 0;
            } else {
                let copy_len = err.msg.len().min(n);
                ptr::copy_nonoverlapping(err.msg.as_ptr() as *const c_char, err_msg, copy_len);
                *err_msg.add(n - 1) = 0;
            }
        }
        err.code
    })
}

#[no_mangle]
pub extern "C" fn zimg_clear_last_error() {
    LAST_ERROR.with(|slot| {
        let mut err = slot.borrow_mut();
        err.code = ZIMG_ERROR_SUCCESS;
        err.msg.clear();
    });
}

// ---------------------------------------------------------------------------
// 2. Format & builder defaults (3 symbols)
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn zimg_image_format_default(ptr: *mut zimg_image_format, version: c_uint) {
    if ptr.is_null() {
        return;
    }
    let fmt = &mut *ptr;
    fmt.version = version;
    fmt.width = 0;
    fmt.height = 0;
    fmt.pixel_type = -1;
    fmt.subsample_w = 0;
    fmt.subsample_h = 0;
    fmt.color_family = ZIMG_COLOR_GREY;
    fmt.matrix_coefficients = ZIMG_MATRIX_UNSPECIFIED;
    fmt.transfer_characteristics = ZIMG_TRANSFER_UNSPECIFIED;
    fmt.color_primaries = ZIMG_PRIMARIES_UNSPECIFIED;
    fmt.depth = 0;
    fmt.pixel_range = ZIMG_RANGE_LIMITED;
    fmt.field_parity = 0;
    fmt.chroma_location = ZIMG_CHROMA_LEFT;
    fmt.active_region = zimg_image_format_active_region {
        left: f64::NAN,
        top: f64::NAN,
        width: f64::NAN,
        height: f64::NAN,
    };
    if version >= ZIMG_API_VERSION {
        fmt.alpha = 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn zimg_graph_builder_params_default(
    ptr: *mut zimg_graph_builder_params,
    version: c_uint,
) {
    if ptr.is_null() {
        return;
    }
    let p = &mut *ptr;
    p.version = version;
    p.resample_filter = ZIMG_RESIZE_BICUBIC;
    p.filter_param_a = f64::NAN;
    p.filter_param_b = f64::NAN;
    p.resample_filter_uv = ZIMG_RESIZE_BILINEAR;
    p.filter_param_a_uv = f64::NAN;
    p.filter_param_b_uv = f64::NAN;
    p.dither_type = ZIMG_DITHER_NONE;
    p.cpu_type = ZIMG_CPU_AUTO;
    p.nominal_peak_luminance = f64::NAN;
    if version >= ((2 << 8) | 3) {
        p.allow_approximate_gamma = 0;
    }
}

#[no_mangle]
pub extern "C" fn zimg_select_buffer_mask(count: c_uint) -> c_uint {
    if count == 0 {
        0
    } else if count >= 32 {
        ZIMG_BUFFER_MAX
    } else {
        let p2 = count.next_power_of_two();
        p2.wrapping_sub(1)
    }
}

// ---------------------------------------------------------------------------
// 3. Filter graph lifecycle & execution (6 symbols)
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn zimg_filter_graph_build(
    src_format: *const zimg_image_format,
    dst_format: *const zimg_image_format,
    params: *const zimg_graph_builder_params,
) -> *mut zimg_filter_graph {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if src_format.is_null() || dst_format.is_null() {
            set_last_error(
                ZIMG_ERROR_ILLEGAL_ARGUMENT,
                "src_format and dst_format must be non-null",
            );
            return ptr::null_mut();
        }

        let src_raw = &*src_format;
        let dst_raw = &*dst_format;

        let mut pipe_params = PipelineParams::default();
        if src_raw.active_region.left.is_finite()
            || src_raw.active_region.top.is_finite()
            || src_raw.active_region.width.is_finite()
            || src_raw.active_region.height.is_finite()
        {
            pipe_params.active_region = Some(ActiveRegion {
                left: src_raw.active_region.left,
                top: src_raw.active_region.top,
                width: src_raw.active_region.width,
                height: src_raw.active_region.height,
            });
        }
        let mut peak_lum = 100.0;
        if !params.is_null() {
            let p = &*params;
            pipe_params.resample_filter = map_filter(p.resample_filter);
            pipe_params.resample_filter_uv = map_filter(p.resample_filter_uv);
            pipe_params.dither_type = map_dither(p.dither_type);
            if p.resample_filter == ZIMG_RESIZE_LANCZOS && p.filter_param_a.is_finite() {
                pipe_params.lanczos_taps = (p.filter_param_a.round() as i32).max(1) as u32;
            }
            if p.resample_filter == ZIMG_RESIZE_BICUBIC {
                if p.filter_param_a.is_finite() {
                    pipe_params.bicubic_b = p.filter_param_a;
                }
                if p.filter_param_b.is_finite() {
                    pipe_params.bicubic_c = p.filter_param_b;
                }
            }
            if p.nominal_peak_luminance.is_finite() && p.nominal_peak_luminance > 0.0 {
                peak_lum = p.nominal_peak_luminance;
            }
        }

        let src_fmt = match convert_format(src_raw, peak_lum) {
            Ok(f) => f,
            Err((code, msg)) => {
                set_last_error(code, &msg);
                return ptr::null_mut();
            }
        };
        let dst_fmt = match convert_format(dst_raw, peak_lum) {
            Ok(f) => f,
            Err((code, msg)) => {
                set_last_error(code, &msg);
                return ptr::null_mut();
            }
        };

        let src_count = src_fmt.color_family.plane_count();
        let src_bps = src_fmt.pixel_type.byte_size();
        let mut src_packed = Vec::with_capacity(src_count);
        for p in 0..src_count {
            let (pw, ph) = src_fmt.plane_dimensions(p);
            src_packed.push(vec![0u8; pw * ph * src_bps]);
        }
        let compiled = match CompiledGraph::compile(src_fmt, dst_fmt, pipe_params) {
            Ok(c) => c,
            Err(e) => {
                set_last_error(ZIMG_ERROR_ILLEGAL_ARGUMENT, &e.to_string());
                return ptr::null_mut();
            }
        };

        let graph = Box::new(zimg_filter_graph {
            compiled,
            state: Mutex::new(GraphState {
                src_packed,
                scratch: ScratchPool::new(),
            }),
        });
        Box::into_raw(graph)
    }));

    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error(ZIMG_ERROR_LOGIC_ERROR, "panic in zimg_filter_graph_build");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zimg_filter_graph_get_tmp_size(
    graph: *const zimg_filter_graph,
    out: *mut usize,
) -> c_int {
    if graph.is_null() || out.is_null() {
        set_last_error(ZIMG_ERROR_ILLEGAL_ARGUMENT, "null argument");
        return ZIMG_ERROR_ILLEGAL_ARGUMENT;
    }
    // We process in internal Rust heap buffers; advertise 0 required caller scratch.
    *out = 0;
    ZIMG_ERROR_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn zimg_filter_graph_get_input_buffering(
    graph: *const zimg_filter_graph,
    out: *mut c_uint,
) -> c_int {
    if graph.is_null() || out.is_null() {
        set_last_error(ZIMG_ERROR_ILLEGAL_ARGUMENT, "null argument");
        return ZIMG_ERROR_ILLEGAL_ARGUMENT;
    }
    let g = &*graph;
    *out = g.compiled.src_format.height as c_uint;
    ZIMG_ERROR_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn zimg_filter_graph_get_output_buffering(
    graph: *const zimg_filter_graph,
    out: *mut c_uint,
) -> c_int {
    if graph.is_null() || out.is_null() {
        set_last_error(ZIMG_ERROR_ILLEGAL_ARGUMENT, "null argument");
        return ZIMG_ERROR_ILLEGAL_ARGUMENT;
    }
    let g = &*graph;
    *out = g.compiled.dst_format.height as c_uint;
    ZIMG_ERROR_SUCCESS
}

#[no_mangle]
pub unsafe extern "C" fn zimg_filter_graph_process(
    graph: *const zimg_filter_graph,
    src: *const zimg_image_buffer_const,
    dst: *const zimg_image_buffer,
    _tmp: *mut c_void,
    unpack_cb: zimg_filter_graph_callback,
    unpack_user: *mut c_void,
    pack_cb: zimg_filter_graph_callback,
    pack_user: *mut c_void,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if graph.is_null() || src.is_null() || dst.is_null() {
            set_last_error(ZIMG_ERROR_ILLEGAL_ARGUMENT, "null argument");
            return ZIMG_ERROR_ILLEGAL_ARGUMENT;
        }
        let g = &*graph;
        let src_buf = &*src;
        let dst_buf = &*dst;

        let src_count = g.compiled.src_format.color_family.plane_count();
        let dst_count = g.compiled.dst_format.color_family.plane_count();

        if let Some(cb) = unpack_cb {
            let ret = cb(unpack_user, 0, 0, g.compiled.src_format.height as c_uint);
            if ret != 0 {
                set_last_error(ZIMG_ERROR_USER_CALLBACK_FAILED, "unpack callback failed");
                return ZIMG_ERROR_USER_CALLBACK_FAILED;
            }
        }

        let mut guard = match g.state.lock() {
            Ok(s) => s,
            Err(poisoned) => poisoned.into_inner(),
        };
        let state = &mut *guard;

        // Copy strided caller input planes into preallocated scratch input planes
        let src_bps = g.compiled.src_format.pixel_type.byte_size();
        for p in 0..src_count {
            let plane_desc = &src_buf.plane[p];
            if plane_desc.data.is_null() {
                set_last_error(ZIMG_ERROR_ILLEGAL_ARGUMENT, "null source plane pointer");
                return ZIMG_ERROR_ILLEGAL_ARGUMENT;
            }
            let (w, h) = g.compiled.src_format.plane_dimensions(p);
            let row_bytes = w * src_bps;
            let base = plane_desc.data as *const u8;
            let stride = plane_desc.stride;
            let mask = plane_desc.mask;
            let dst_packed = &mut state.src_packed[p];
            for y in 0..h {
                let my = if mask == ZIMG_BUFFER_MAX {
                    y
                } else {
                    y & (mask as usize)
                };
                let src_row = base.offset(my as isize * stride);
                let dst_start = y * row_bytes;
                ptr::copy_nonoverlapping(
                    src_row,
                    dst_packed[dst_start..dst_start + row_bytes].as_mut_ptr(),
                    row_bytes,
                );
            }
        }

        let out_planes = {
            let refs: Vec<&[u8]> = state.src_packed.iter().map(|v| v.as_slice()).collect();
            match g.compiled.process_into_scratch(&refs, &mut state.scratch) {
                Ok(out) => out,
                Err(e) => {
                    set_last_error(ZIMG_ERROR_LOGIC_ERROR, &e.to_string());
                    return ZIMG_ERROR_LOGIC_ERROR;
                }
            }
        };

        // Write tightly packed output planes back to caller's strided destination buffers
        let dst_bps = g.compiled.dst_format.pixel_type.byte_size();
        for p in 0..dst_count {
            let plane_desc = &dst_buf.plane[p];
            if plane_desc.data.is_null() {
                set_last_error(ZIMG_ERROR_ILLEGAL_ARGUMENT, "null destination plane pointer");
                return ZIMG_ERROR_ILLEGAL_ARGUMENT;
            }
            let (w, h) = g.compiled.dst_format.plane_dimensions(p);
            let row_bytes = w * dst_bps;
            let base = plane_desc.data as *mut u8;
            let stride = plane_desc.stride;
            let mask = plane_desc.mask;
            let src_packed = &out_planes[p];
            for y in 0..h {
                let my = if mask == ZIMG_BUFFER_MAX {
                    y
                } else {
                    y & (mask as usize)
                };
                let dst_row = base.offset(my as isize * stride);
                let src_start = y * row_bytes;
                ptr::copy_nonoverlapping(
                    src_packed[src_start..src_start + row_bytes].as_ptr(),
                    dst_row,
                    row_bytes,
                );
            }
        }

        if let Some(cb) = pack_cb {
            let ret = cb(pack_user, 0, 0, g.compiled.dst_format.height as c_uint);
            if ret != 0 {
                set_last_error(ZIMG_ERROR_USER_CALLBACK_FAILED, "pack callback failed");
                return ZIMG_ERROR_USER_CALLBACK_FAILED;
            }
        }

        ZIMG_ERROR_SUCCESS
    }));

    match res {
        Ok(code) => code,
        Err(_) => {
            set_last_error(ZIMG_ERROR_LOGIC_ERROR, "panic in zimg_filter_graph_process");
            ZIMG_ERROR_LOGIC_ERROR
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn zimg_filter_graph_free(graph: *mut zimg_filter_graph) {
    if !graph.is_null() {
        drop(Box::from_raw(graph));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn abi_struct_sizes_match_system_libzimg() {
        assert_eq!(size_of::<zimg_image_format>(), 96);
        assert_eq!(align_of::<zimg_image_format>(), 8);
        assert_eq!(size_of::<zimg_graph_builder_params>(), 72);
        assert_eq!(align_of::<zimg_graph_builder_params>(), 8);
        assert_eq!(size_of::<zimg_image_buffer_const>(), 104);
        assert_eq!(size_of::<zimg_image_buffer>(), 104);
    }
}
