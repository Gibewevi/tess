// Constantes et bruit déterministe partagés (PCG, bruit de gradient 2D, fbm).
const MAP: u32 = 1024u;
const TEXEL_M: f32 = 2.0;
const WORLD_M: f32 = 2048.0;
const SEED: u32 = 0x7E55u;
const PI: f32 = 3.14159265;

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash2(p: vec2<i32>, seed: u32) -> u32 {
    return pcg(bitcast<u32>(p.x) ^ pcg(bitcast<u32>(p.y) ^ seed));
}

fn grad(p: vec2<i32>, seed: u32) -> vec2<f32> {
    let angle = f32(hash2(p, seed)) * (2.0 * PI / 4294967296.0);
    return vec2<f32>(cos(angle), sin(angle));
}

// Bruit de gradient 2D, interpolation quintique, ~[-0.7, 0.7].
fn gnoise(p: vec2<f32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = dot(grad(i, seed), f);
    let b = dot(grad(i + vec2<i32>(1, 0), seed), f - vec2<f32>(1.0, 0.0));
    let c = dot(grad(i + vec2<i32>(0, 1), seed), f - vec2<f32>(0.0, 1.0));
    let d = dot(grad(i + vec2<i32>(1, 1), seed), f - vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p: vec2<f32>, octaves: i32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    for (var o = 0; o < octaves; o++) {
        sum += amp * gnoise(q, seed + u32(o) * 101u);
        q = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * q;
        amp *= 0.5;
    }
    return sum;
}

// fbm dont les octaves plus fines que `footprint` (même unité que p) s'éteignent : anti-scintillement.
fn fbm_filtered(p: vec2<f32>, octaves: i32, seed: u32, footprint: f32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    var wavelength = 1.0;
    for (var o = 0; o < octaves; o++) {
        let fade = 1.0 - smoothstep(0.25, 0.6, footprint / wavelength);
        sum += amp * fade * gnoise(q, seed + u32(o) * 101u);
        q = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * q;
        amp *= 0.5;
        wavelength *= 0.5;
    }
    return sum;
}

fn texel_world(texel: vec2<u32>) -> vec2<f32> {
    return (vec2<f32>(texel) + 0.5) * TEXEL_M - 0.5 * WORLD_M;
}

// Champ de forme de l'île (> 0 à terre), basses fréquences, déformé par domain warping.
fn island_field(w: vec2<f32>) -> f32 {
    let u = w / 620.0;
    let warp = vec2<f32>(fbm(u * 0.9 + 3.1, 3, SEED + 11u), fbm(u * 0.9 - 7.4, 3, SEED + 23u));
    let q = u + 0.7 * warp;
    var f = 0.95 - length(q * vec2<f32>(0.85, 1.2));
    f += 0.36 * fbm(q * 1.3, 2, SEED + 37u);
    // Baie arrondie au sud-est.
    f -= 0.55 * exp(-dot(u - vec2<f32>(0.42, 0.52), u - vec2<f32>(0.42, 0.52)) * 9.0);
    // Îlots satellites.
    f = max(f, 0.16 - length((u - vec2<f32>(1.05, -0.55)) * vec2<f32>(2.6, 3.6)));
    f = max(f, 0.09 - length((u - vec2<f32>(-1.0, 0.72)) * 4.2));
    // Fond marin profond garanti au bord de la carte.
    f -= smoothstep(1.2, 1.6, length(u)) * 1.2;
    return f;
}
