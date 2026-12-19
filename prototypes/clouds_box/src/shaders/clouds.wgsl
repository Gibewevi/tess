// Nuages T1.5 : un module, trois points d'entrée (march, denoise, composite). Chaque pipeline utilise une
// disposition automatique qui ne contient que les liaisons de son point d'entrée (numéros disjoints).
// Unités : distances en km, radiance HDR linéaire relative (soleil = `sun_color.rgb * sun_color.w`).

struct Params {
    cam_pos: vec4<f32>,      // xyz km, w = index d'image (jitter)
    cam_right: vec4<f32>,    // xyz, w = tan(fov_y/2) * aspect
    cam_up: vec4<f32>,       // xyz, w = tan(fov_y/2)
    cam_fwd: vec4<f32>,      // xyz, w = exposition
    sun_dir: vec4<f32>,      // xyz vers le soleil, w = rayon angulaire du disque (rad)
    sun_color: vec4<f32>,    // rgb, w = éclairement
    sky_zenith: vec4<f32>,   // rgb, w = couverture globale
    sky_horizon: vec4<f32>,  // rgb, w = densité (extinction max, 1/km)
    box_min: vec4<f32>,      // xyz km, w = échelle du bruit de forme (1/km)
    box_max: vec4<f32>,      // xyz km, w = échelle du bruit de détail (1/km)
    res: vec4<f32>,          // xy = résolution nuages, zw = résolution finale
    tuning: vec4<f32>,       // x = érosion, y = ambiance, z = force powder, w = pas fin de base (km)
}

@group(0) @binding(0) var<uniform> P: Params;

fn camera_ray(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return normalize(P.cam_fwd.xyz + ndc.x * P.cam_right.w * P.cam_right.xyz + ndc.y * P.cam_up.w * P.cam_up.xyz);
}

// Ciel stylisé : dégradé zénith → horizon, halo de Mie autour du soleil, sol brumeux sous l'horizon.
fn sky_color(dir: vec3<f32>, with_disk: bool) -> vec3<f32> {
    let y = dir.y;
    let up = clamp(y, 0.0, 1.0);
    var col = mix(P.sky_horizon.rgb, P.sky_zenith.rgb, 1.0 - exp(-up * 3.5));
    // Sous l'horizon : brume claire qui fonce doucement (pas de noir bouché, teinte bleutée).
    let below = clamp(-y, 0.0, 1.0);
    let ground = mix(P.sky_horizon.rgb, P.sky_zenith.rgb * 1.4, 0.7) * 0.8;
    col = mix(col, ground, 1.0 - exp(-below * 3.5));
    let mu = dot(dir, P.sun_dir.xyz);
    let sun = P.sun_color.rgb * P.sun_color.w;
    // Halo : deux lobes larges, intensité modeste (le ciel n'est pas un « halo uniforme »).
    let m = max(mu, 0.0);
    let halo = 0.05 * pow(m, 400.0) + 0.01 * pow(m, 40.0) + 0.0015 * pow(m, 4.0);
    col += sun * halo * (1.0 - 0.6 * below);
    if with_disk {
        let r = P.sun_dir.w;
        let d = acos(clamp(mu, -1.0, 1.0));
        col += sun * 4.0 * (1.0 - smoothstep(r * 0.6, r, d)) * step(-0.01, y);
    }
    return col;
}

// --- Passe 1 : ray march basse résolution ---
// Sortie rgba16f : rgb = radiance diffusée (prémultipliée), a = transmittance vue.

@group(0) @binding(1) var shape_tex: texture_3d<f32>;
@group(0) @binding(2) var detail_tex: texture_3d<f32>;
@group(0) @binding(3) var coverage_tex: texture_2d<f32>;
@group(0) @binding(4) var repeat_sampler: sampler;
@group(0) @binding(5) var cloud_out: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265;
const MAX_STEPS: i32 = 320;
const LIGHT_STEPS: i32 = 6;
const MS_OCTAVES: i32 = 4;

fn remap(v: f32, lo: f32, hi: f32, nlo: f32, nhi: f32) -> f32 {
    return nlo + (v - lo) / (hi - lo) * (nhi - nlo);
}

// Interleaved gradient noise (Jimenez 2014) : jitter quasi bleu, sans texture.
fn ign(pixel: vec2<f32>, frame: f32) -> f32 {
    let p = pixel + 5.588238 * frame;
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5));
}

// Double Henyey-Greenstein : lobe avant fort (liseré argenté) + lobe arrière doux (soleil de face).
fn phase(cos_theta: f32, ecc: f32) -> f32 {
    return mix(hg(cos_theta, -0.25 * ecc), hg(cos_theta, 0.8 * ecc), 0.7);
}

fn box_intersect(ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / rd;
    let t0 = (P.box_min.xyz - ro) * inv;
    let t1 = (P.box_max.xyz - ro) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    return vec2<f32>(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}

// Couverture et profil vertical, sans bruit 3D (sert aussi au saut d'espace vide).
// Retourne x = couverture × dôme, y = hauteur normalisée, z = rampe de base (bases plates).
fn coverage_profile(p: vec3<f32>) -> vec3<f32> {
    let size = P.box_max.xyz - P.box_min.xyz;
    let h = (p.y - P.box_min.y) / size.y;
    if h <= 0.0 || h >= 1.0 {
        return vec3<f32>(0.0, h, 0.0);
    }
    let uv = (p.xz - P.box_min.xz) / size.xz;
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let cov_sample = textureSampleLevel(coverage_tex, repeat_sampler, uv, 0.0);
    // Seuil bas : pas de miettes isolées là où la couverture est presque nulle.
    let cov_raw = cov_sample.r * smoothstep(0.0, 0.08, edge) * P.sky_zenith.w;
    let cov = clamp((cov_raw - 0.1) / 0.9, 0.0, 1.0) * 0.82;
    if cov <= 0.002 {
        return vec3<f32>(0.0, h, 0.0);
    }
    // Dôme : le sommet local monte avec la couverture (base plate, sommet arrondi).
    // Le champ g est conique (distance de Worley) : profil sphérique pour des sommets ronds, pas pointus.
    let cone = 1.0 - cov_sample.g;
    let rounded = sqrt(max(1.0 - cone * cone, 0.0));
    let top = mix(0.12, 1.0, rounded * rounded) * mix(0.7, 1.0, cov_sample.b);
    let base = smoothstep(0.0, 0.04, h);
    let x = clamp(h / top, 0.0, 1.0);
    let dome = sqrt(max(1.0 - x * x, 0.0));
    return vec3<f32>(cov * dome, h, base);
}

fn density(p: vec3<f32>, cheap: bool) -> f32 {
    let cp = coverage_profile(p);
    let cov = cp.x;
    if cov <= 0.0 {
        return 0.0;
    }
    let s = textureSampleLevel(shape_tex, repeat_sampler, p * P.box_min.w, 0.0);
    let low_fbm = s.g * 0.625 + s.b * 0.25 + s.a * 0.125;
    let base_cloud = remap(mix(s.r, low_fbm, 0.4), -(1.0 - low_fbm), 1.0, 0.0, 1.0);
    var d = clamp(remap(base_cloud, 1.0 - cov, 1.0, 0.0, 1.0), 0.0, 1.0) * cp.z;
    if cheap || d <= 0.0 {
        return smoothstep(0.0, 0.35, d);
    }
    // Érosion légère : bords en volutes vers le bas, bosses rebondies vers le haut.
    let dn = textureSampleLevel(detail_tex, repeat_sampler, p * P.box_max.w, 0.0);
    let hf = dn.r * 0.625 + dn.g * 0.25 + dn.b * 0.125;
    let hf_mod = mix(hf, 1.0 - hf, clamp(cp.y * 5.0, 0.0, 1.0));
    d = clamp(remap(d, hf_mod * P.tuning.x, 1.0, 0.0, 1.0), 0.0, 1.0);
    // Gonflement : l'intérieur sature vite (dômes lisibles), le bord garde une rampe douce.
    return smoothstep(0.0, 0.35, d);
}

// Profondeur optique vers le soleil : 6 pas à longueur croissante (×1,8).
fn sun_optical_depth(p: vec3<f32>, jitter: f32) -> f32 {
    var ds = 0.035;
    var t = 0.0;
    var od = 0.0;
    for (var j = 0; j < LIGHT_STEPS; j++) {
        let pos = p + P.sun_dir.xyz * (t + ds * jitter);
        od += density(pos, j >= 3) * ds;
        t += ds;
        ds *= 1.8;
    }
    return od * P.sky_horizon.w;
}

@compute @workgroup_size(8, 8, 1)
fn march(@builtin(global_invocation_id) id: vec3<u32>) {
    let res = vec2<u32>(P.res.xy);
    if any(id.xy >= res) {
        return;
    }
    let pixel = vec2<f32>(id.xy);
    let uv = (pixel + 0.5) / P.res.xy;
    let ro = P.cam_pos.xyz;
    let rd = camera_ray(uv);
    let hit = box_intersect(ro, rd);
    if hit.x >= hit.y {
        textureStore(cloud_out, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let sigma_max = P.sky_horizon.w;
    let cos_theta = dot(rd, P.sun_dir.xyz);
    let sun = P.sun_color.rgb * P.sun_color.w;
    // Phases des octaves de diffusion multiple (Wrenninge) : précalculées, constantes sur le rayon.
    var phases: array<f32, MS_OCTAVES>;
    var c = 1.0;
    for (var k = 0; k < MS_OCTAVES; k++) {
        phases[k] = phase(cos_theta, c);
        c *= 0.5;
    }
    // Powder : assombrit les creux quand on regarde dos au soleil, s'efface en contre-jour.
    let powder_w = P.tuning.z * clamp(0.5 - 0.5 * cos_theta, 0.0, 1.0);

    let jitter = ign(pixel, P.cam_pos.w);
    let coarse = 0.18;
    var t = hit.x + jitter * coarse;
    let t_end = min(hit.y, 80.0);
    var transmittance = 1.0;
    var scattered = vec3<f32>(0.0);
    var depth_acc = 0.0;
    var weight_acc = 0.0;
    var fine = false;
    // Distance parcourue à vide en mode fin ; au-delà de 2 gros pas, on repasse en mode grossier.
    var empty_dist = 0.0;
    var coarse_step = coarse;

    for (var i = 0; i < MAX_STEPS; i++) {
        if t >= t_end || transmittance < 0.01 {
            break;
        }
        let p = ro + rd * t;
        if !fine {
            // Saut d'espace vide : couverture 2D seule, gros pas.
            if coverage_profile(p).x > 0.0 && density(p, true) > 0.0 {
                // Recul d'un gros pas entier : la surface est franchie en pas fins (pas de surface ratée).
                fine = true;
                empty_dist = -coarse_step;
                t = max(t - coarse_step, hit.x);
                continue;
            }
            coarse_step = coarse * (1.0 + t * 0.02);
            t += coarse_step;
            continue;
        }
        // Pas fin croissant avec la distance (la ¼ résolution couvre plus d'espace au loin).
        let ds = P.tuning.w * (1.0 + t * 0.035);
        let d = density(p, false);
        if d > 0.0 {
            empty_dist = 0.0;
            let sigma = d * sigma_max;
            let od_sun = sun_optical_depth(p, fract(jitter + f32(i) * 0.618034));
            let h = (p.y - P.box_min.y) / (P.box_max.y - P.box_min.y);
            var sun_light = 0.0;
            var a = 1.0;
            var b = 1.0;
            for (var k = 0; k < MS_OCTAVES; k++) {
                sun_light += b * exp(-od_sun * a) * phases[k];
                a *= 0.5;
                b *= 0.5;
            }
            // Powder (Schneider) : la peau tournée vers le soleil diffuse moins que juste derrière.
            let powder = mix(1.0, 1.0 - exp(-2.0 * od_sun - sigma * 0.02), powder_w);
            // Ambiance : ciel au-dessus, rebond sol plus faible en dessous ; atténuée en profondeur.
            let amb_occl = mix(0.3, 1.0, h);
            // Ambiance dominée par le zénith (ombres teintées bleu/violet, jamais grises ni brunes).
            let sky_amb = P.sky_zenith.rgb * 1.1 + P.sky_horizon.rgb * 0.15;
            let ambient = sky_amb * P.tuning.y * amb_occl;
            let lum = sun * sun_light * powder + ambient;
            let step_t = exp(-sigma * ds);
            let absorbed = transmittance * (1.0 - step_t);
            scattered += lum * absorbed; // intégration analytique, albédo 1
            depth_acc += t * absorbed;
            weight_acc += absorbed;
            transmittance *= step_t;
        } else {
            empty_dist += ds;
            if empty_dist > 2.0 * coarse_step {
                fine = false;
            }
        }
        t += ds;
    }

    // Perspective aérienne simple vers la couleur d'horizon.
    if weight_acc > 0.0 {
        let depth = depth_acc / weight_acc;
        let haze = 1.0 - exp(-depth / 70.0);
        scattered = mix(scattered, sky_color(rd, false) * (1.0 - transmittance), haze * 0.8);
    }
    textureStore(cloud_out, vec2<i32>(id.xy), vec4<f32>(scattered, transmittance));
}

// --- Passe 2 : débruitage spatial ¼ rés. ---
// Filtre 3×3 (1-2-1) pondéré par la similarité de transmittance : efface la trame IGN du jitter
// sans baver sur les silhouettes. En P3, la reprojection temporelle remplace l'essentiel de ce filtre.

@group(0) @binding(6) var noisy: texture_2d<f32>;
@group(0) @binding(7) var filtered: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn denoise(@builtin(global_invocation_id) id: vec3<u32>) {
    let res = vec2<i32>(P.res.xy);
    let p = vec2<i32>(id.xy);
    if any(p >= res) {
        return;
    }
    let center = textureLoad(noisy, p, 0);
    var sum = vec4<f32>(0.0);
    var weight = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(p + vec2<i32>(x, y), vec2<i32>(0), res - 1);
            let s = textureLoad(noisy, q, 0);
            let spatial = f32((2 - abs(x)) * (2 - abs(y)));
            let w = spatial * exp(-abs(s.a - center.a) * 6.0);
            sum += s * w;
            weight += w;
        }
    }
    textureStore(filtered, p, sum / weight);
}

// --- Passe 3 : composition pleine résolution ---
// Suréchantillonnage Catmull-Rom (9 lectures bilinéaires) des nuages ¼ rés., ciel, tone mapping, sRGB.

@group(0) @binding(8) var cloud_tex: texture_2d<f32>;
@group(0) @binding(9) var clamp_sampler: sampler;
@group(0) @binding(10) var final_out: texture_storage_2d<rgba8unorm, write>;

fn sample_catmull_rom(uv: vec2<f32>, size: vec2<f32>) -> vec4<f32> {
    let sample_pos = uv * size;
    let tc1 = floor(sample_pos - 0.5) + 0.5;
    let f = sample_pos - tc1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let off12 = w2 / w12;
    let tc0 = (tc1 - 1.0) / size;
    let tc3 = (tc1 + 2.0) / size;
    let tc12 = (tc1 + off12) / size;
    var r = vec4<f32>(0.0);
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc0.x, tc0.y), 0.0) * w0.x * w0.y;
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc12.x, tc0.y), 0.0) * w12.x * w0.y;
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc3.x, tc0.y), 0.0) * w3.x * w0.y;
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc0.x, tc12.y), 0.0) * w0.x * w12.y;
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc12.x, tc12.y), 0.0) * w12.x * w12.y;
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc3.x, tc12.y), 0.0) * w3.x * w12.y;
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc0.x, tc3.y), 0.0) * w0.x * w3.y;
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc12.x, tc3.y), 0.0) * w12.x * w3.y;
    r += textureSampleLevel(cloud_tex, clamp_sampler, vec2<f32>(tc3.x, tc3.y), 0.0) * w3.x * w3.y;
    // Anti-ringing : borne Catmull-Rom au min/max des 4 texels voisins (sinon liserés sombres colorés).
    let i0 = vec2<i32>(tc1 - 0.5);
    let imax = vec2<i32>(size) - 1;
    let a = textureLoad(cloud_tex, clamp(i0, vec2<i32>(0), imax), 0);
    let b = textureLoad(cloud_tex, clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), imax), 0);
    let c = textureLoad(cloud_tex, clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), imax), 0);
    let d = textureLoad(cloud_tex, clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), imax), 0);
    return clamp(r, min(min(a, b), min(c, d)), max(max(a, b), max(c, d)));
}

// ACES ajusté (Narkowicz) : tone map simple pour le prototype (P1 utilise AgX dans post).
fn tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8, 1)
fn composite(@builtin(global_invocation_id) id: vec3<u32>) {
    let res = vec2<u32>(P.res.zw);
    if any(id.xy >= res) {
        return;
    }
    let pixel = vec2<f32>(id.xy);
    let uv = (pixel + 0.5) / P.res.zw;
    let rd = camera_ray(uv);
    let sky = sky_color(rd, true);
    let clouds = sample_catmull_rom(uv, P.res.xy);
    let hdr = sky * clamp(clouds.a, 0.0, 1.0) + clouds.rgb;
    var ldr = linear_to_srgb(tonemap(hdr * P.cam_fwd.w));
    // Tramage ±½ LSB : supprime le banding 8 bits du dégradé de ciel.
    let n = fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
    ldr += (n - 0.5) / 255.0;
    textureStore(final_out, vec2<i32>(id.xy), vec4<f32>(ldr, 1.0));
}
