// Texture filtrable (h, distance signée, dh/dx, dh/dz) pour le shading ; gradient de Sobel lissé.
@group(0) @binding(0) var<storage, read> height_dist: array<vec2<f32>>;
@group(0) @binding(1) var pack: texture_storage_2d<rgba16float, write>;

fn h_at(p: vec2<i32>) -> f32 {
    let c = clamp(p, vec2<i32>(0), vec2<i32>(i32(MAP) - 1));
    return height_dist[u32(c.y) * MAP + u32(c.x)].x;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= MAP || id.y >= MAP) {
        return;
    }
    let p = vec2<i32>(id.xy);
    let gx = (h_at(p + vec2<i32>(1, -1)) + 2.0 * h_at(p + vec2<i32>(1, 0)) + h_at(p + vec2<i32>(1, 1))
        - h_at(p + vec2<i32>(-1, -1)) - 2.0 * h_at(p + vec2<i32>(-1, 0)) - h_at(p + vec2<i32>(-1, 1))) / (8.0 * TEXEL_M);
    let gz = (h_at(p + vec2<i32>(-1, 1)) + 2.0 * h_at(p + vec2<i32>(0, 1)) + h_at(p + vec2<i32>(1, 1))
        - h_at(p + vec2<i32>(-1, -1)) - 2.0 * h_at(p + vec2<i32>(0, -1)) - h_at(p + vec2<i32>(1, -1))) / (8.0 * TEXEL_M);
    let hd = height_dist[id.y * MAP + id.x];
    textureStore(pack, p, vec4<f32>(hd.x, hd.y, gx, gz));
}
