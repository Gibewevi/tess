// Une passe de jump flooding : garde la graine la plus proche parmi les 9 voisins à distance `step`.
struct Step {
    step: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(0) var<uniform> params: Step;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= MAP || id.y >= MAP) {
        return;
    }
    let p = vec2<i32>(id.xy);
    let pf = vec2<f32>(p);
    let s = i32(params.step);
    var best = src[id.y * MAP + id.x];
    var best_d = dot(best - pf, best - pf);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = p + vec2<i32>(dx, dy) * s;
            if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(i32(MAP)))) {
                continue;
            }
            let seed = src[u32(q.y) * MAP + u32(q.x)];
            let d = dot(seed - pf, seed - pf);
            if (d < best_d) {
                best_d = d;
                best = seed;
            }
        }
    }
    dst[id.y * MAP + id.x] = best;
}
