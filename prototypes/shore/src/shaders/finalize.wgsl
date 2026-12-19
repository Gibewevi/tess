// Distance signée au rivage (m, > 0 en mer, < 0 à terre) et bourrelet clair « biscuit » sur la côte (§1.1).
@group(0) @binding(0) var<storage, read> heights: array<f32>;
@group(0) @binding(1) var<storage, read> seeds: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> height_dist: array<vec2<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= MAP || id.y >= MAP) {
        return;
    }
    let index = id.y * MAP + id.x;
    let h = heights[index];
    let seed = seeds[index];
    let dist = min(length(seed - vec2<f32>(id.xy)) * TEXEL_M, 4000.0);
    let land = h > 0.0;
    let signed_dist = select(dist, -dist, land);
    var h1 = h;
    if (land) {
        // Bourrelet nul au trait de côte (le rivage ne bouge pas), maximum vers 12 m à l'intérieur.
        let x = (dist - 12.0) / 8.0;
        h1 += 1.4 * exp(-x * x) * smoothstep(0.0, 5.0, dist);
    }
    height_dist[index] = vec2<f32>(h1, signed_dist);
}
