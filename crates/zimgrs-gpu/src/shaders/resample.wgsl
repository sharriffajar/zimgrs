// Separable 1D resampling compute shader (horizontal or vertical pass).
// Uses sparse normalized FilterWeights uploaded from zimgrs_core::FilterWeights.

struct Params {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    horizontal: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct WeightEntry {
    left: u32,
    offset: u32,
    count: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<f32>;
@group(0) @binding(3) var<storage, read> entries: array<WeightEntry>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.dst_w || y >= params.dst_h) {
        return;
    }

    if (params.horizontal != 0u) {
        let e = entries[x];
        let row_off = y * params.src_w;
        var sum = 0.0;
        for (var k = 0u; k < e.count; k = k + 1u) {
            sum = sum + src_buf[row_off + e.left + k] * weights[e.offset + k];
        }
        dst_buf[y * params.dst_w + x] = sum;
    } else {
        let e = entries[y];
        var sum = 0.0;
        for (var k = 0u; k < e.count; k = k + 1u) {
            sum = sum + src_buf[(e.left + k) * params.src_w + x] * weights[e.offset + k];
        }
        dst_buf[y * params.dst_w + x] = sum;
    }
}
