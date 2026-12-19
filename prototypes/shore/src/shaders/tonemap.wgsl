// HDR linéaire → exposition → ACES (ajustement de Narkowicz) → sRGB, tramage triangulaire anti-bandes.
struct Params {
    cam_pos: vec4<f32>,
    cam_fwd: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    sun_dir: vec4<f32>,
    misc: vec4<f32>,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var ldr_out: texture_storage_2d<rgba8unorm, write>;

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb(x: vec3<f32>) -> vec3<f32> {
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<u32>(u32(P.misc.y), u32(P.misc.z));
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let hdr = textureLoad(hdr_in, vec2<i32>(id.xy), 0).rgb;
    var c = srgb(aces(hdr * P.misc.x * 0.8));
    let r1 = f32(hash2(vec2<i32>(id.xy), 17u)) / 4294967296.0;
    let r2 = f32(hash2(vec2<i32>(id.xy), 29u)) / 4294967296.0;
    c += (r1 + r2 - 1.0) / 255.0;
    textureStore(ldr_out, vec2<i32>(id.xy), vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
