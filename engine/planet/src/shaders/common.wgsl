// tess-planet : uniformes planète, cube-sphère et relief provisoire (miroir de cube.rs / noise.rs / lod.rs).
// Fichier autonome (valide seul) ; les passes le concatènent après engine/render/src/shaders/frame.wgsl.

struct PlanetUniforms {
    // Caméra de sélection LOD (repère planète, f64 découpé en deux f32) : figée quand la sélection est figée.
    lod_camera_high: vec4<f32>,
    lod_camera_low: vec4<f32>,
    radius_m: f32,
    amplitude_m: f32,
    occluder_radius_m: f32,
    lod_factor: f32,
    base_frequency: f32,
    gain: f32,
    weight_sum: f32,
    morph_ratio: f32,
    seed: u32,
    octaves: u32,
    max_level: u32,
    node_capacity: u32,
    tile_capacity: u32,
    preview: u32,
    lipschitz: f32,
    _pad: u32,
};

@group(1) @binding(0)
var<uniform> planet: PlanetUniforms;

const TILE_QUADS: u32 = 64u;
const TILE_VERTICES: u32 = 65u;
// Miroir de lod.rs::MIN_CULL_LEVEL.
const MIN_CULL_LEVEL: u32 = 4u;
const FRAC_PI_4: f32 = 0.78539816;
const FRAC_PI_2: f32 = 1.5707964;

// Axes (normale, u, v) des faces, convention cubemap wgpu (+X, -X, +Y, -Y, +Z, -Z).
fn face_normal(face: u32) -> vec3<f32> {
    switch face {
        case 0u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, -1.0); }
    }
}

fn face_u_axis(face: u32) -> vec3<f32> {
    switch face {
        case 0u: { return vec3<f32>(0.0, 0.0, -1.0); }
        case 1u: { return vec3<f32>(0.0, 0.0, 1.0); }
        case 5u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        default: { return vec3<f32>(1.0, 0.0, 0.0); }
    }
}

fn face_v_axis(face: u32) -> vec3<f32> {
    switch face {
        case 2u: { return vec3<f32>(0.0, 0.0, 1.0); }
        case 3u: { return vec3<f32>(0.0, 0.0, -1.0); }
        default: { return vec3<f32>(0.0, -1.0, 0.0); }
    }
}

// tan(u·π/4) symétrique, exact en ±1 : les arêtes partagées entre faces sont identiques bit à bit.
fn tangent_adjust(u: f32) -> f32 {
    let a = abs(u);
    var t = 1.0;
    if a < 1.0 {
        t = tan(a * FRAC_PI_4);
    }
    return select(t, -t, u < 0.0);
}

fn face_uv_to_dir(face: u32, u: f32, v: f32) -> vec3<f32> {
    let a = tangent_adjust(u);
    let b = tangent_adjust(v);
    let p = face_normal(face) + face_u_axis(face) * a + face_v_axis(face) * b;
    return p * inverseSqrt(1.0 + (a * a + b * b));
}

// Coordonnée de face exacte d'un indice de sommet global (index < 2^24).
fn grid_coord(index: u32, level: u32) -> f32 {
    let scale = 2.0 / f32(TILE_QUADS << level);
    return f32(index) * scale - 1.0;
}

// Tuile : x = face | niveau << 8, y = tx, z = ty.
fn tile_dir(tile: vec4<u32>, i: u32, j: u32) -> vec3<f32> {
    let face = tile.x & 0xffu;
    let level = tile.x >> 8u;
    return face_uv_to_dir(face, grid_coord(tile.y * TILE_QUADS + i, level), grid_coord(tile.z * TILE_QUADS + j, level));
}

// ---- Bruit de gradient (miroir de noise.rs) ----

fn pcg_hash(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Hashes des 8 coins d'une cellule : pcg(pcg(pcg(seed ^ z) ^ y) ^ x), préfixes z et y partagés
// (14 appels au lieu de 24). Ordre : 000, 100, 010, 110, 001, 101, 011, 111.
struct CornerHashes {
    h000: u32, h100: u32, h010: u32, h110: u32,
    h001: u32, h101: u32, h011: u32, h111: u32,
};

fn corner_hashes(c: vec3<i32>, seed: u32) -> CornerHashes {
    let x0 = bitcast<u32>(c.x);
    let x1 = bitcast<u32>(c.x + 1);
    let y0 = bitcast<u32>(c.y);
    let y1 = bitcast<u32>(c.y + 1);
    let z0 = pcg_hash(seed ^ bitcast<u32>(c.z));
    let z1 = pcg_hash(seed ^ bitcast<u32>(c.z + 1));
    let y0z0 = pcg_hash(z0 ^ y0);
    let y1z0 = pcg_hash(z0 ^ y1);
    let y0z1 = pcg_hash(z1 ^ y0);
    let y1z1 = pcg_hash(z1 ^ y1);
    return CornerHashes(
        pcg_hash(y0z0 ^ x0), pcg_hash(y0z0 ^ x1), pcg_hash(y1z0 ^ x0), pcg_hash(y1z0 ^ x1),
        pcg_hash(y0z1 ^ x0), pcg_hash(y0z1 ^ x1), pcg_hash(y1z1 ^ x0), pcg_hash(y1z1 ^ x1),
    );
}

fn grad(hash: u32, p: vec3<f32>) -> f32 {
    let h = hash & 15u;
    let u = select(p.y, p.x, h < 8u);
    let v = select(select(p.z, p.x, h == 12u || h == 14u), p.y, h < 4u);
    return select(-u, u, (h & 1u) == 0u) + select(-v, v, (h & 2u) == 0u);
}

fn fade(t: vec3<f32>) -> vec3<f32> {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn gradient_noise(p: vec3<f32>, seed: u32) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let i = vec3<i32>(cell);
    let w = fade(f);
    let hs = corner_hashes(i, seed);
    let c000 = grad(hs.h000, f);
    let c100 = grad(hs.h100, f - vec3<f32>(1.0, 0.0, 0.0));
    let c010 = grad(hs.h010, f - vec3<f32>(0.0, 1.0, 0.0));
    let c110 = grad(hs.h110, f - vec3<f32>(1.0, 1.0, 0.0));
    let c001 = grad(hs.h001, f - vec3<f32>(0.0, 0.0, 1.0));
    let c101 = grad(hs.h101, f - vec3<f32>(1.0, 0.0, 1.0));
    let c011 = grad(hs.h011, f - vec3<f32>(0.0, 1.0, 1.0));
    let c111 = grad(hs.h111, f - vec3<f32>(1.0, 1.0, 1.0));
    let x00 = c000 + (c100 - c000) * w.x;
    let x10 = c010 + (c110 - c010) * w.x;
    let x01 = c001 + (c101 - c001) * w.x;
    let x11 = c011 + (c111 - c011) * w.x;
    let y0 = x00 + (x10 - x00) * w.y;
    let y1 = x01 + (x11 - x01) * w.y;
    return clamp(y0 + (y1 - y0) * w.z, -1.0, 1.0);
}

// Vecteur gradient correspondant à `grad` (pour les dérivées analytiques).
fn grad_vector(hash: u32) -> vec3<f32> {
    let h = hash & 15u;
    let ex = vec3<f32>(1.0, 0.0, 0.0);
    let ey = vec3<f32>(0.0, 1.0, 0.0);
    let ez = vec3<f32>(0.0, 0.0, 1.0);
    let u = select(ey, ex, h < 8u);
    let v = select(select(ez, ex, h == 12u || h == 14u), ey, h < 4u);
    return select(-u, u, (h & 1u) == 0u) + select(-v, v, (h & 2u) == 0u);
}

// Bruit de gradient et sa dérivée analytique (xyz = gradient, w = valeur), même valeur que gradient_noise
// aux arrondis près (non bornée : gradient nul hors de [-1, 1]).
fn gradient_noise_d(p: vec3<f32>, seed: u32) -> vec4<f32> {
    let cell = floor(p);
    let f = p - cell;
    let i = vec3<i32>(cell);
    let u = fade(f);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let hs = corner_hashes(i, seed);
    let ga = grad_vector(hs.h000);
    let gb = grad_vector(hs.h100);
    let gc = grad_vector(hs.h010);
    let gd = grad_vector(hs.h110);
    let ge = grad_vector(hs.h001);
    let gf = grad_vector(hs.h101);
    let gg = grad_vector(hs.h011);
    let gh = grad_vector(hs.h111);
    let va = dot(ga, f);
    let vb = dot(gb, f - vec3<f32>(1.0, 0.0, 0.0));
    let vc = dot(gc, f - vec3<f32>(0.0, 1.0, 0.0));
    let vd = dot(gd, f - vec3<f32>(1.0, 1.0, 0.0));
    let ve = dot(ge, f - vec3<f32>(0.0, 0.0, 1.0));
    let vf = dot(gf, f - vec3<f32>(1.0, 0.0, 1.0));
    let vg = dot(gg, f - vec3<f32>(0.0, 1.0, 1.0));
    let vh = dot(gh, f - vec3<f32>(1.0, 1.0, 1.0));
    let k0 = vb - va;
    let k1 = vc - va;
    let k2 = ve - va;
    let k3 = va - vb - vc + vd;
    let k4 = va - vc - ve + vg;
    let k5 = va - vb - ve + vf;
    let k6 = -va + vb + vc - vd + ve - vf - vg + vh;
    let value = va + u.x * k0 + u.y * k1 + u.z * k2 + u.x * u.y * k3 + u.y * u.z * k4 + u.z * u.x * k5
        + u.x * u.y * u.z * k6;
    var gradient = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.z * (ge - ga)
        + u.x * u.y * (ga - gb - gc + gd) + u.y * u.z * (ga - gc - ge + gg) + u.z * u.x * (ga - gb - ge + gf)
        + u.x * u.y * u.z * (-ga + gb + gc - gd + ge - gf - gg + gh);
    gradient += du * vec3<f32>(
        k0 + u.y * k3 + u.z * k5 + u.y * u.z * k6,
        k1 + u.z * k4 + u.x * k3 + u.z * u.x * k6,
        k2 + u.x * k5 + u.y * k4 + u.x * u.y * k6,
    );
    if abs(value) > 1.0 {
        return vec4<f32>(vec3<f32>(0.0), clamp(value, -1.0, 1.0));
    }
    return vec4<f32>(gradient, value);
}

// Altitude et gradient 3D (par unité de direction) : xyz = ∇h, w = h.
fn height_d(dir: vec3<f32>) -> vec4<f32> {
    var weight = 1.0;
    var frequency = planet.base_frequency;
    var sum = vec4<f32>(0.0);
    var seed = planet.seed;
    for (var octave = 0u; octave < planet.octaves; octave++) {
        let n = gradient_noise_d(dir * frequency, seed);
        sum += weight * vec4<f32>(n.xyz * frequency, n.w);
        weight *= planet.gain;
        frequency *= 2.0;
        seed += 0x9E3779B9u;
    }
    return planet.amplitude_m * sum / planet.weight_sum;
}

// Altitude (m) au-dessus du rayon nominal, direction unitaire.
fn height(dir: vec3<f32>) -> f32 {
    var weight = 1.0;
    var frequency = planet.base_frequency;
    var sum = 0.0;
    var seed = planet.seed;
    for (var octave = 0u; octave < planet.octaves; octave++) {
        sum += weight * gradient_noise(dir * frequency, seed);
        weight *= planet.gain;
        frequency *= 2.0;
        seed += 0x9E3779B9u;
    }
    return planet.amplitude_m * sum / planet.weight_sum;
}

// Majorant de |h(p) - h(q)| pour |p - q| <= chord.
fn variation_bound(chord: f32) -> f32 {
    let norm = planet.amplitude_m / planet.weight_sum;
    var weight = 1.0;
    var frequency = planet.base_frequency;
    var bound = 0.0;
    for (var octave = 0u; octave < planet.octaves; octave++) {
        bound += norm * weight * min(planet.lipschitz * frequency * chord, 2.0);
        weight *= planet.gain;
        frequency *= 2.0;
    }
    return bound;
}

// ---- LOD ----

fn level_size(level: u32) -> f32 {
    return planet.radius_m * FRAC_PI_2 / f32(1u << level);
}

fn lod_range(level: u32) -> f32 {
    return planet.lod_factor * level_size(level);
}

// Point d'ancrage d'une tuile (centre × rayon) relatif à une caméra donnée en f64 découpé (hi + lo).
// Produit exact par fma : anchor = dir·R = hi + lo.
fn anchor_relative(dir_center: vec3<f32>, camera_high: vec3<f32>, camera_low: vec3<f32>) -> vec3<f32> {
    let r = vec3<f32>(planet.radius_m);
    let hi = dir_center * r;
    let lo = fma(dir_center, r, -hi);
    return (hi - camera_high) + (lo - camera_low);
}

// Position locale d'un sommet (relative à l'ancrage de sa tuile).
fn local_position(dir: vec3<f32>, dir_center: vec3<f32>, h: f32) -> vec3<f32> {
    return planet.radius_m * (dir - dir_center) + dir * h;
}
