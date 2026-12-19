// Relief intérieur piloté par la distance au rivage : pente douce garantie au bord, dômes ronds à l'intérieur.
// La distance du JFA n'est que C0 sur son axe médian : on la floute (gaussienne ~50 m) avant de s'en servir,
// sinon les plis de l'axe médian deviennent des arêtes visibles dans l'éclairage.
@group(0) @binding(0) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<f32>>;

// Collines en dômes : un dôme lissé par cellule (rayon et hauteur pseudo-aléatoires), sommés puis plafonnés en douceur.
fn domes(w: vec2<f32>) -> f32 {
    let cell = 210.0;
    let c = vec2<i32>(floor(w / cell));
    var acc = 0.0;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let id = c + vec2<i32>(i, j);
            let r0 = f32(hash2(id, SEED + 81u)) / 4294967296.0;
            let r1 = f32(hash2(id, SEED + 83u)) / 4294967296.0;
            let r2 = f32(hash2(id, SEED + 89u)) / 4294967296.0;
            let center = (vec2<f32>(id) + 0.2 + 0.6 * vec2<f32>(r0, r1)) * cell;
            let radius = 95.0 + 125.0 * r2;
            let d = length(w - center) / radius;
            let bump = max(1.0 - d * d, 0.0);
            let height = 14.0 + 40.0 * fract(r0 * 7.31 + r1 * 3.17);
            // Somme quadratique douce : sommets ronds, cols arrondis.
            acc += height * bump * bump * (0.6 + 0.4 * bump);
        }
    }
    // Plafond doux (~100 m) : pas de pic.
    return 100.0 * (1.0 - exp(-acc / 100.0));
}

fn dist_at(p: vec2<i32>) -> f32 {
    let c = clamp(p, vec2<i32>(0), vec2<i32>(i32(MAP) - 1));
    return src[u32(c.y) * MAP + u32(c.x)].y;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= MAP || id.y >= MAP) {
        return;
    }
    let index = id.y * MAP + id.x;
    let hd = src[index];
    var h = hd.x;
    let land_dist = -hd.y;
    if (land_dist > 0.0) {
        let p = vec2<i32>(id.xy);
        var sum = 0.0;
        var weight = 0.0;
        for (var j = -4; j <= 4; j++) {
            for (var i = -4; i <= 4; i++) {
                let o = vec2<f32>(f32(i), f32(j));
                let wgt = exp(-dot(o, o) / 8.0);
                sum += wgt * dist_at(p + vec2<i32>(i, j) * 6);
                weight += wgt;
            }
        }
        let blurred = max(-sum / weight, 0.0);
        let w = texel_world(id.xy);
        let inland = smoothstep(10.0, 210.0, blurred) * smoothstep(0.0, 12.0, land_dist);
        let rounded = inland * inland * (3.0 - 2.0 * inland);
        h += rounded * (10.0 + domes(w) + 5.0 * fbm(w / 160.0, 2, SEED + 61u));
    }
    dst[index] = vec2<f32>(h, hd.y);
}
