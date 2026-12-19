// Génération GPU des bruits tuilables (T1.5).
// - shape   128³ rgba8 : r = Perlin-Worley, g/b/a = FBM de Worley à fréquences croissantes.
// - detail   32³ rgba8 : r/g/b = FBM de Worley (érosion des bords).
// - coverage 512² rgba8 : r = couverture (cellules de cumulus), g = variation de hauteur par cellule.
// Tous les bruits sont périodiques sur [0, 1) (réseau modulo `period`) → aucun joint visible.

fn pcg3d(v_in: vec3<u32>) -> vec3<u32> {
    var v = v_in * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

fn hash33(c: vec3<i32>, seed: u32) -> vec3<f32> {
    let h = pcg3d(bitcast<vec3<u32>>(c) + vec3<u32>(seed, seed * 7u + 3u, seed * 13u + 11u));
    return vec3<f32>(h) * (1.0 / 4294967295.0);
}

fn wrap(c: vec3<i32>, period: i32) -> vec3<i32> {
    return ((c % period) + period) % period;
}

// Distance au point caractéristique le plus proche, normalisée en cellules, bornée à 1.
fn worley(p: vec3<f32>, cells: i32, seed: u32) -> f32 {
    let ps = p * f32(cells);
    let ci = vec3<i32>(floor(ps));
    let f = ps - floor(ps);
    var d = 1e9;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let o = vec3<i32>(x, y, z);
                let fp = vec3<f32>(o) + hash33(wrap(ci + o, cells), seed);
                let diff = fp - f;
                d = min(d, dot(diff, diff));
            }
        }
    }
    return clamp(sqrt(d), 0.0, 1.0);
}

fn gradient(c: vec3<i32>, period: i32, seed: u32) -> vec3<f32> {
    return normalize(hash33(wrap(c, period), seed) * 2.0 - 1.0 + vec3<f32>(1e-4));
}

// Bruit de gradient (Perlin) périodique, environ dans [-1, 1].
fn perlin(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    let ps = p * f32(period);
    let i = vec3<i32>(floor(ps));
    let f = ps - floor(ps);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var n: array<f32, 8>;
    for (var k = 0; k < 8; k++) {
        let o = vec3<i32>(k & 1, (k >> 1u) & 1, (k >> 2u) & 1);
        n[k] = dot(gradient(i + o, period, seed), f - vec3<f32>(o));
    }
    let x00 = mix(n[0], n[1], u.x);
    let x10 = mix(n[2], n[3], u.x);
    let x01 = mix(n[4], n[5], u.x);
    let x11 = mix(n[6], n[7], u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z) * 1.6;
}

fn perlin_fbm(p: vec3<f32>, base: i32, octaves: i32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 1.0;
    var norm = 0.0;
    var period = base;
    for (var o = 0; o < octaves; o++) {
        sum += perlin(p, period, seed + u32(o) * 101u) * amp;
        norm += amp;
        amp *= 0.5;
        period *= 2;
    }
    return clamp(sum / norm * 0.5 + 0.5, 0.0, 1.0);
}

fn remap(v: f32, lo: f32, hi: f32, nlo: f32, nhi: f32) -> f32 {
    return nlo + (v - lo) / (hi - lo) * (nhi - nlo);
}

@group(0) @binding(0) var shape_out: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(4, 4, 4)
fn gen_shape(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= vec3<u32>(128u)) {
        return;
    }
    let p = (vec3<f32>(id) + 0.5) / 128.0;
    let w0 = 1.0 - worley(p, 4, 17u);
    let w1 = 1.0 - worley(p, 8, 29u);
    let w2 = 1.0 - worley(p, 16, 43u);
    let w3 = 1.0 - worley(p, 32, 59u);
    let worley_fbm = w0 * 0.625 + w1 * 0.25 + w2 * 0.125;
    // Perlin « gonflé » (contraste accru) puis remappé par Worley : bosses arrondies en chou-fleur.
    let pn = clamp(remap(perlin_fbm(p, 4, 4, 7u), 0.2, 0.85, 0.0, 1.0), 0.0, 1.0);
    let perlin_worley = clamp(remap(pn, 0.0, 1.0, worley_fbm, 1.0), 0.0, 1.0);
    let fbm1 = w1 * 0.625 + w2 * 0.25 + w3 * 0.125;
    let fbm2 = w2 * 0.75 + w3 * 0.25;
    textureStore(shape_out, id, vec4<f32>(perlin_worley, worley_fbm, fbm1, fbm2));
}

@group(0) @binding(1) var detail_out: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(4, 4, 4)
fn gen_detail(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= vec3<u32>(32u)) {
        return;
    }
    let p = (vec3<f32>(id) + 0.5) / 32.0;
    let w0 = 1.0 - worley(p, 2, 71u);
    let w1 = 1.0 - worley(p, 4, 83u);
    let w2 = 1.0 - worley(p, 8, 97u);
    let w3 = 1.0 - worley(p, 16, 109u);
    let fbm0 = w0 * 0.625 + w1 * 0.25 + w2 * 0.125;
    let fbm1 = w1 * 0.625 + w2 * 0.25 + w3 * 0.125;
    let fbm2 = w2 * 0.75 + w3 * 0.25;
    textureStore(detail_out, id, vec4<f32>(fbm0, fbm1, fbm2, 1.0));
}

@group(0) @binding(2) var coverage_out: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn gen_coverage(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= vec2<u32>(512u)) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / 512.0;
    let p = vec3<f32>(uv, 0.5);
    // Cellules de Worley = un cumulus par cellule ; Perlin casse la régularité.
    let cells = 1.0 - worley(p, 10, 131u);
    let small = 1.0 - worley(p, 20, 151u);
    let n = perlin_fbm(p, 5, 3, 137u);
    let c = cells * 0.7 + small * 0.25 + (n - 0.5) * 0.5;
    let coverage = smoothstep(0.42, 0.85, c);
    // Champ « dôme » non saturé : monte doucement vers le cœur de la cellule (sommets arrondis).
    let dome = clamp((c - 0.38) / 0.62, 0.0, 1.0);
    let height_var = perlin_fbm(p, 3, 2, 173u);
    textureStore(coverage_out, vec2<i32>(id.xy), vec4<f32>(coverage, dome, height_var, 1.0));
}
