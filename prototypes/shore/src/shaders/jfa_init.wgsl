// Graines du jump flooding : passages à zéro de la heightmap, positionnés au sous-texel (interpolation linéaire
// le long des arêtes vers les 4 voisins). Coordonnées en texels (centre du texel i = i).
@group(0) @binding(0) var<storage, read> heights: array<f32>;
@group(0) @binding(1) var<storage, read_write> seeds: array<vec2<f32>>;

const NO_SEED: vec2<f32> = vec2<f32>(-1.0e6, -1.0e6);

fn height_at(p: vec2<i32>) -> f32 {
    let c = clamp(p, vec2<i32>(0), vec2<i32>(i32(MAP) - 1));
    return heights[u32(c.y) * MAP + u32(c.x)];
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= MAP || id.y >= MAP) {
        return;
    }
    let p = vec2<i32>(id.xy);
    let h0 = height_at(p);
    var best = NO_SEED;
    var best_d = 1.0e9;
    let offsets = array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1));
    for (var k = 0; k < 4; k++) {
        let h1 = height_at(p + offsets[k]);
        if ((h0 > 0.0) != (h1 > 0.0)) {
            let t = h0 / (h0 - h1);
            if (t < best_d) {
                best_d = t;
                best = vec2<f32>(p) + t * vec2<f32>(offsets[k]);
            }
        }
    }
    seeds[id.y * MAP + id.x] = best;
}
