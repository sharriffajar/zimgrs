// 8x8 Bayer ordered dithering + quantization shader (outputs float quantized code values).

struct Params {
    width: u32,
    height: u32,
    offset: f32,
    inv_scale: f32,
    max_val: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<f32>;

const BAYER: array<u32, 64> = array<u32, 64>(
    0u, 32u, 8u, 40u, 2u, 34u, 10u, 42u,
    48u, 16u, 56u, 24u, 50u, 18u, 58u, 26u,
    12u, 44u, 4u, 36u, 14u, 46u, 6u, 38u,
    60u, 28u, 52u, 20u, 62u, 30u, 54u, 22u,
    3u, 35u, 11u, 43u, 1u, 33u, 9u, 41u,
    51u, 19u, 59u, 27u, 49u, 17u, 57u, 25u,
    15u, 47u, 7u, 39u, 13u, 45u, 5u, 37u,
    63u, 31u, 55u, 23u, 61u, 29u, 53u, 21u,
);

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let idx = y * params.width + x;
    let b = f32(BAYER[(y & 7u) * 8u + (x & 7u)]);
    let threshold = (b + 0.5) / 64.0 - 0.5;
    let q = round(src_buf[idx] * params.inv_scale + params.offset + threshold);
    dst_buf[idx] = clamp(q, 0.0, params.max_val);
}
