// Heightmap de l'île test : formes basses fréquences, arrondies (cahier §1.3). Mètres, niveau de la mer = 0.
@group(0) @binding(0) var<storage, read_write> heights: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= MAP || id.y >= MAP) {
        return;
    }
    let w = texel_world(id.xy);
    let f = island_field(w);
    var h: f32;
    if (f > 0.0) {
        // Plage douce (~3 m sur ~40 m). Les collines sont ajoutées après le champ de distance (finalize.wgsl).
        h = 3.2 * (1.0 - exp(-f * 16.0));
    } else {
        // Lagon peu profond (~2,5 m) puis tombant vers le bleu profond.
        let g = -f;
        let shelf = 2.6 * (1.0 - exp(-g * 18.0));
        let drop = smoothstep(0.06, 0.32, g + 0.08 * fbm(w / 160.0, 3, SEED + 71u));
        let abyss = smoothstep(0.25, 0.9, g);
        h = -(shelf + 16.0 * drop * drop * (3.0 - 2.0 * drop) + 60.0 * abyss);
    }
    heights[id.y * MAP + id.x] = h;
}
