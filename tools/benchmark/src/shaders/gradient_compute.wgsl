struct GradientParams {
    time_seconds: f32,
    width: u32,
    height: u32,
    _padding: u32,
};

@group(0) @binding(0) var output_texture: texture_storage_2d<rgba16float, write>;
@group(0) @binding(1) var<uniform> params: GradientParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if invocation.x >= params.width || invocation.y >= params.height {
        return;
    }

    let uv = vec2<f32>(f32(invocation.x), f32(invocation.y))
        / vec2<f32>(f32(params.width), f32(params.height));
    let pulse = 0.5 + 0.5 * sin(params.time_seconds * 1.4);
    let color = vec3<f32>(
        0.12 + 0.68 * uv.x,
        0.08 + 0.72 * uv.y,
        0.2 + 0.55 * pulse
    );
    textureStore(
        output_texture,
        vec2<i32>(i32(invocation.x), i32(invocation.y)),
        vec4<f32>(color, 1.0)
    );
}
