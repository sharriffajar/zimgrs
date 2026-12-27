// HDR/SDR colorspace conversion compute shader (YCbCr <-> RGB, BT.1886, PQ, HLG, gamut 3x3).

struct Params {
    count: u32,
    src_family: u32,    // 0=Grey, 1=RGB, 2=YUV
    dst_family: u32,
    src_transfer: u32,  // 0=Linear, 1=Rec709, 2=sRGB, 3=PQ, 4=HLG
    dst_transfer: u32,
    src_matrix: u32,    // 0=RGB, 1=BT709, 2=BT601, 3=BT2020
    dst_matrix: u32,
    display_ref: u32,
    src_peak: f32,
    dst_peak: f32,
    _pad0: f32,
    _pad1: f32,
    gamut_row0: vec4<f32>,
    gamut_row1: vec4<f32>,
    gamut_row2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src0: array<f32>;
@group(0) @binding(2) var<storage, read> src1: array<f32>;
@group(0) @binding(3) var<storage, read> src2: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst0: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst1: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst2: array<f32>;

const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

const HLG_A: f32 = 0.17883277;
const HLG_B: f32 = 0.28466892;
const HLG_C: f32 = 0.55991073;

fn kr_kb(m: u32) -> vec2<f32> {
    if (m == 1u) { return vec2<f32>(0.2126, 0.0722); }
    if (m == 2u) { return vec2<f32>(0.2990, 0.1140); }
    if (m == 3u) { return vec2<f32>(0.2627, 0.0593); }
    return vec2<f32>(0.2126, 0.0722);
}

fn yuv_to_rgb(c: vec3<f32>, m: u32) -> vec3<f32> {
    if (m == 0u) { return c; }
    let kk = kr_kb(m);
    let kr = kk.x;
    let kb = kk.y;
    let kg = 1.0 - kr - kb;
    let r = c.x + (2.0 * (1.0 - kr)) * c.z;
    let b = c.x + (2.0 * (1.0 - kb)) * c.y;
    let g = c.x - (2.0 * kb * (1.0 - kb) / kg) * c.y - (2.0 * kr * (1.0 - kr) / kg) * c.z;
    return vec3<f32>(r, g, b);
}

fn rgb_to_yuv(c: vec3<f32>, m: u32) -> vec3<f32> {
    if (m == 0u) { return c; }
    let kk = kr_kb(m);
    let kr = kk.x;
    let kb = kk.y;
    let kg = 1.0 - kr - kb;
    let y = kr * c.x + kg * c.y + kb * c.z;
    let cb = (c.z - y) / (2.0 * (1.0 - kb));
    let cr = (c.x - y) / (2.0 * (1.0 - kr));
    return vec3<f32>(y, cb, cr);
}

fn to_linear(x: f32, tf: u32, peak: f32) -> f32 {
    if (tf == 0u) { return x; }
    if (tf == 1u) {
        if (params.display_ref != 0u) { return pow(max(x, 0.0), 2.4); }
        if (x < 0.08124286) { return x / 4.5; }
        return pow((x + 0.09929682) / 1.09929682, 1.0 / 0.45);
    }
    if (tf == 2u) {
        if (x <= 0.04045) { return x / 12.92; }
        return pow((x + 0.055) / 1.055, 2.4);
    }
    if (tf == 3u) {
        let vp = pow(max(x, 0.0), 1.0 / PQ_M2);
        let num = max(vp - PQ_C1, 0.0);
        let den = PQ_C2 - PQ_C3 * vp;
        let nits = select(10000.0, 10000.0 * pow(num / den, 1.0 / PQ_M1), den > 0.0);
        return nits / peak;
    }
    if (tf == 4u) {
        let v = max(x, 0.0);
        if (v <= 0.5) { return (v * v) / 3.0; }
        return (exp((v - HLG_C) / HLG_A) + HLG_B) / 12.0;
    }
    return x;
}

fn from_linear(x: f32, tf: u32, peak: f32) -> f32 {
    if (tf == 0u) { return x; }
    if (tf == 1u) {
        if (params.display_ref != 0u) { return pow(max(x, 0.0), 1.0 / 2.4); }
        if (x < 0.01805397) { return 4.5 * x; }
        return 1.09929682 * pow(max(x, 0.0), 0.45) - 0.09929682;
    }
    if (tf == 2u) {
        if (x <= 0.0031308) { return 12.92 * x; }
        return 1.055 * pow(max(x, 0.0), 1.0 / 2.4) - 0.055;
    }
    if (tf == 3u) {
        let y = clamp((x * peak) / 10000.0, 0.0, 1.0);
        let ym1 = pow(y, PQ_M1);
        return pow((PQ_C1 + PQ_C2 * ym1) / (1.0 + PQ_C3 * ym1), PQ_M2);
    }
    if (tf == 4u) {
        let e = max(x, 0.0);
        if (e <= 0.08333333) { return sqrt(3.0 * e); }
        return HLG_A * log(12.0 * e - HLG_B) + HLG_C;
    }
    return x;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }

    var c = vec3<f32>(src0[i], src1[i], src2[i]);
    if (params.src_family == 2u) {
        c = yuv_to_rgb(c, params.src_matrix);
    }

    c = vec3<f32>(
        to_linear(c.x, params.src_transfer, params.src_peak),
        to_linear(c.y, params.src_transfer, params.src_peak),
        to_linear(c.z, params.src_transfer, params.src_peak),
    );

    c = vec3<f32>(
        dot(params.gamut_row0.xyz, c),
        dot(params.gamut_row1.xyz, c),
        dot(params.gamut_row2.xyz, c),
    );

    let peak_scale = params.src_peak / params.dst_peak;
    c = c * peak_scale;

    c = vec3<f32>(
        from_linear(c.x, params.dst_transfer, params.dst_peak),
        from_linear(c.y, params.dst_transfer, params.dst_peak),
        from_linear(c.z, params.dst_transfer, params.dst_peak),
    );

    if (params.dst_family == 2u) {
        c = rgb_to_yuv(c, params.dst_matrix);
    }

    dst0[i] = c.x;
    dst1[i] = c.y;
    dst2[i] = c.z;
}
