// tess-planet : uniformes planète, cube-sphère, bruit de gradient (miroir de cube.rs / noise.rs / terrain.rs).
// Fichier autonome (valide seul) ; les passes le concatènent (après engine/render/src/shaders/frame.wgsl pour les
// passes qui lisent la caméra).

struct PlanetUniforms {
    // Caméra de sélection LOD (repère planète, f64 découpé en deux f32) : figée quand la sélection est figée.
    lod_camera_high: vec4<f32>,
    lod_camera_low: vec4<f32>,
    // Palette ArtParams (linéaire) : eau profonde, eau côtière, sable, plaine, hautes terres, roche, neige, libre.
    palette: array<vec4<f32>, 8>,
    radius_m: f32,
    // R × exagération : altitude en mètres = fraction de R × height_scale_m.
    height_scale_m: f32,
    occluder_radius_m: f32,
    lod_factor: f32,
    morph_ratio: f32,
    max_level: u32,
    node_capacity: u32,
    tile_capacity: u32,
    _reserved: u32,
    hill_seed: u32,
    // 1 : la mer est rendue comme une surface plate au niveau 0 (en attendant l'océan, A5).
    flat_ocean: u32,
    eval_count: u32,
};

@group(1) @binding(0)
var<uniform> planet: PlanetUniforms;

const TILE_QUADS: u32 = 64u;
const TILE_VERTICES: u32 = 65u;
// Miroir de lod.rs::MIN_CULL_LEVEL.
const MIN_CULL_LEVEL: u32 = 4u;
const FRAC_PI_4: f32 = 0.78539816;
const FRAC_PI_2: f32 = 1.5707964;
// Cubemap d'altitude : 2048 cellules par arête de face, texels aux coins (2049², arêtes partagées).
const HEIGHT_CELLS: u32 = 2048u;
// Champs de surface (côte, frontière, montagne, humidité) : 1024 cellules (1025²).
const FIELDS_CELLS: u32 = 1024u;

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

struct FaceUv {
    face: u32,
    uv: vec2<f32>,
};

// Face canonique et (u, v) d'une direction (miroir de terrain.rs::dir_to_face_uv_f32) : fonction de la seule
// direction, donc identique pour deux sommets partagés.
fn dir_to_face_uv(dir: vec3<f32>) -> FaceUv {
    let a = abs(dir);
    var face: u32;
    if a.x >= a.y && a.x >= a.z {
        face = select(1u, 0u, dir.x >= 0.0);
    } else if a.y >= a.z {
        face = select(3u, 2u, dir.y >= 0.0);
    } else {
        face = select(5u, 4u, dir.z >= 0.0);
    }
    let major = dot(dir, face_normal(face));
    let k = 4.0 / 3.14159265;
    let u = atan(dot(dir, face_u_axis(face)) / major) * k;
    let v = atan(dot(dir, face_v_axis(face)) / major) * k;
    return FaceUv(face, vec2<f32>(u, v));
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

// ---- Altitude affichée ----

// Mer plate (en attendant l'océan) : les fonds sont rendus au niveau 0, leur profondeur colore l'eau.
fn displayed_height(h: f32) -> f32 {
    return select(h, max(h, 0.0), planet.flat_ocean != 0u);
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
