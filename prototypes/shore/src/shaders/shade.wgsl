// Shading HDR linéaire : lancer de rayon sur la heightmap, sol (sable → herbe, liseré biscuit), eau (absorption par
// profondeur, diffusion approchée, Fresnel Schlick + reflet GGX), écume statique issue du champ de distance.
struct Params {
    cam_pos: vec4<f32>,
    cam_fwd: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    sun_dir: vec4<f32>,
    misc: vec4<f32>,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var terrain: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;

const H_MAX: f32 = 200.0;
const MAX_SLOPE: f32 = 1.2;
// Extinction de l'eau (1/m) : le rouge disparaît vite → turquoise sur fond clair, bleu en profondeur.
const SIGMA_T: vec3<f32> = vec3<f32>(0.46, 0.085, 0.052);

// (h, distance signée au rivage, dh/dx, dh/dz)
fn terrain_at(xz: vec2<f32>) -> vec4<f32> {
    let uv = (xz + 0.5 * WORLD_M) / WORLD_M;
    return textureSampleLevel(terrain, lin, uv, 0.0);
}

fn sun_dir() -> vec3<f32> {
    return P.sun_dir.xyz;
}

fn sun_color() -> vec3<f32> {
    let elev = sun_dir().y;
    return mix(vec3<f32>(1.0, 0.58, 0.30), vec3<f32>(1.0, 0.95, 0.88), smoothstep(0.0, 0.6, elev));
}

fn sun_irradiance() -> vec3<f32> {
    return sun_color() * P.sun_dir.w;
}

// Ciel stylisé (placeholder de l'atmosphère A3) ; lueur chaude seulement du côté du soleil.
fn sky(dir: vec3<f32>) -> vec3<f32> {
    let l = sun_dir();
    let day = 0.35 + 0.65 * smoothstep(0.0, 0.5, l.y);
    let up = clamp(dir.y, 0.0, 1.0);
    let zenith = vec3<f32>(0.12, 0.30, 0.80);
    let pale = vec3<f32>(0.62, 0.78, 0.98);
    let horiz_dir = normalize(vec3<f32>(dir.x, 0.0, dir.z) + vec3<f32>(1.0e-4, 0.0, 0.0));
    let horiz_sun = normalize(vec3<f32>(l.x, 0.0, l.z) + vec3<f32>(1.0e-4, 0.0, 0.0));
    let toward = pow(max(dot(horiz_dir, horiz_sun), 0.0), 3.0) * (1.0 - smoothstep(0.05, 0.5, l.y));
    let horizon = mix(pale, vec3<f32>(1.0, 0.78, 0.6), toward * 0.8);
    var c = mix(horizon, zenith, pow(up, 0.45)) * day;
    let mu = max(dot(dir, l), 0.0);
    c += sun_color() * (0.12 * pow(mu, 8.0) + 0.4 * pow(mu, 64.0)) * P.sun_dir.w * 0.35;
    if (dir.y < 0.0) {
        c *= 0.85;
    }
    return c;
}

// Éclairement ambiant hémisphérique : ombres teintées bleu (cahier §1.3).
fn ambient(n: vec3<f32>) -> vec3<f32> {
    let elev = sun_dir().y;
    let day = 0.45 + 0.55 * smoothstep(0.0, 0.5, elev);
    let skyc = vec3<f32>(0.36, 0.52, 0.95);
    let ground = vec3<f32>(0.32, 0.36, 0.22);
    return mix(ground, skyc, n.y * 0.5 + 0.5) * day * 0.7;
}

fn soft_shadow(origin: vec3<f32>) -> f32 {
    let l = sun_dir();
    var res = 1.0;
    var t = 1.5;
    for (var i = 0; i < 56; i++) {
        let p = origin + l * t;
        if (p.y > H_MAX) {
            break;
        }
        let gap = p.y - terrain_at(p.xz).x;
        res = min(res, 5.0 * gap / t);
        if (res < 0.001) {
            break;
        }
        t += clamp(gap * 0.6, 1.5, 45.0);
    }
    let s = clamp(res, 0.0, 1.0);
    return s * s * (3.0 - 2.0 * s);
}

fn ambient_occlusion(xz: vec2<f32>, h: f32) -> f32 {
    var occ = 0.0;
    let radii = array<f32, 3>(6.0, 20.0, 55.0);
    for (var k = 0; k < 3; k++) {
        let r = radii[k];
        let avg = 0.25 * (terrain_at(xz + vec2<f32>(r, 0.0)).x + terrain_at(xz - vec2<f32>(r, 0.0)).x
            + terrain_at(xz + vec2<f32>(0.0, r)).x + terrain_at(xz - vec2<f32>(0.0, r)).x);
        occ += max(avg - h, 0.0) / r;
    }
    return clamp(1.0 - occ * 1.2, 0.5, 1.0);
}

const SAND: vec3<f32> = vec3<f32>(0.70, 0.56, 0.36);
const BISCUIT: vec3<f32> = vec3<f32>(0.80, 0.68, 0.48);
const WET_SAND: vec3<f32> = vec3<f32>(0.46, 0.36, 0.24);
// Albédo commun au sable mouillé émergé (dl = 0) et au fond sous 0 cm d'eau : continuité au trait de côte.
const SHORE_WET: vec3<f32> = vec3<f32>(0.63, 0.50, 0.33);

fn shade_land(p: vec3<f32>, v: vec3<f32>, footprint: f32) -> vec3<f32> {
    let s = terrain_at(p.xz);
    let n = normalize(vec3<f32>(-s.z, 1.0, -s.w));
    let dl = -s.y;
    let n_large = fbm(p.xz / 110.0, 3, SEED + 201u);
    let n_small = fbm_filtered(p.xz / 16.0, 4, SEED + 203u, footprint / 16.0);

    let grass_lush = vec3<f32>(0.15, 0.40, 0.10);
    let grass_light = vec3<f32>(0.30, 0.55, 0.14);
    var grass = mix(grass_lush, grass_light, clamp(0.5 + n_large * 1.0 + n_small * 0.15, 0.0, 1.0));
    // Herbe plus tendre et dorée en hauteur.
    grass = mix(grass, vec3<f32>(0.45, 0.64, 0.18), smoothstep(50.0, 130.0, s.x) * 0.5);

    // Plage large en pente douce, herbe jusqu'au bord quand la côte est raide.
    let coast_slope = length(s.zw);
    let beach_width = (22.0 + 40.0 * clamp(n_large + 0.25, 0.0, 1.0)) * (1.0 - smoothstep(0.12, 0.4, coast_slope) * 0.6);
    let to_grass = smoothstep(beach_width - 10.0, beach_width + 10.0, dl + 10.0 * n_small);
    let wet = 1.0 - smoothstep(0.0, 8.0, dl);
    let x = (dl - 12.0) / 9.0;
    let biscuit = exp(-x * x);
    var albedo = mix(SAND, BISCUIT, biscuit * 0.7);
    albedo = mix(albedo, SHORE_WET, wet);
    albedo = mix(albedo, grass, to_grass);

    let l = sun_dir();
    let ndl = dot(n, l);
    let wrap = clamp((ndl + 0.05) / 1.05, 0.0, 1.0);
    let shadow = soft_shadow(p + n * 0.4);
    let ao = ambient_occlusion(p.xz, s.x);
    var c = albedo / PI * (sun_irradiance() * wrap * shadow) + albedo * ambient(n) * ao * 0.5;
    // Velours de l'herbe vue de loin : léger lustre rasant.
    let sheen = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.0) * to_grass;
    c += grass_light * sun_irradiance() * 0.06 * sheen * shadow * clamp(ndl + 0.3, 0.0, 1.0);
    return c;
}

// Hauteur des rides statiques (m) : houle étirée selon le vent + clapot. Filtrée selon l'empreinte du pixel.
fn ripple(xz: vec2<f32>, footprint: f32) -> f32 {
    let wind = mat2x2<f32>(0.8, 0.6, -0.6, 0.8) * xz;
    let swell = fbm_filtered(wind * vec2<f32>(1.0 / 26.0, 1.0 / 70.0), 3, SEED + 311u, footprint / 26.0);
    let chop = fbm_filtered(wind * vec2<f32>(1.0 / 6.0, 1.0 / 11.0), 4, SEED + 301u, footprint / 6.0);
    return swell * 2.2 + chop * 0.35;
}

fn shade_water(p: vec3<f32>, rd: vec3<f32>, footprint: f32) -> vec3<f32> {
    let s = terrain_at(p.xz);
    let depth = max(-s.x, 0.0);
    let dist = max(s.y, 0.0);
    let slope = length(s.zw);
    let l = sun_dir();
    let v = -rd;

    // Normale de surface : rides calmées près du rivage (lagon), amplitude fixe ailleurs.
    let calm = 0.25 + 0.75 * smoothstep(0.0, 30.0, dist);
    let e = max(0.6, footprint);
    let fp = footprint;
    let dx = ripple(p.xz + vec2<f32>(e, 0.0), fp) - ripple(p.xz - vec2<f32>(e, 0.0), fp);
    let dz = ripple(p.xz + vec2<f32>(0.0, e), fp) - ripple(p.xz - vec2<f32>(0.0, e), fp);
    let amp = calm;
    let n = normalize(vec3<f32>(-dx * amp / (2.0 * e), 1.0, -dz * amp / (2.0 * e)));

    let shadow = soft_shadow(p + vec3<f32>(0.0, 0.3, 0.0));
    let cos_v = clamp(dot(n, v), 1.0e-3, 1.0);
    // Fresnel de Schlick (F0 eau = 0,02), éteint sur les premiers centimètres : pas de liseré au contact.
    let contact = smoothstep(0.0, 0.35, depth);
    let fresnel = (0.02 + 0.98 * pow(1.0 - cos_v, 5.0)) * contact;

    var r = reflect(rd, n);
    r.y = abs(r.y);
    let reflected = sky(r);

    // Reflet solaire GGX ; rugosité croissante avec l'empreinte (anti-scintillement à distance).
    let alpha = clamp(0.07 + footprint * 0.02, 0.07, 0.4);
    let a2 = alpha * alpha;
    let hv = normalize(v + l);
    let ndh = max(dot(n, hv), 0.0);
    let ndl = max(dot(n, l), 0.0);
    let dd = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (PI * dd * dd);
    let vis = 0.5 / (ndl * sqrt(cos_v * cos_v * (1.0 - a2) + a2) + cos_v * sqrt(ndl * ndl * (1.0 - a2) + a2) + 1.0e-4);
    let f_h = 0.02 + 0.98 * pow(1.0 - max(dot(v, hv), 0.0), 5.0);
    let glint = sun_irradiance() * d_ggx * vis * f_h * ndl * shadow * contact;

    // Réfraction vers le fond, parallaxe d'une itération.
    var tr = refract(rd, n, 1.0 / 1.333);
    if (dot(tr, tr) < 1.0e-6) {
        tr = rd;
    }
    let cos_t = max(-tr.y, 0.2);
    var bed_xz = p.xz + tr.xz * (depth / cos_t);
    let bed = terrain_at(bed_xz);
    let bed_depth = max(-bed.x, 0.0);
    let path = 0.5 * (depth + bed_depth) / cos_t;
    let t_view = exp(-SIGMA_T * path);
    let cos_sun_w = sqrt(max(1.0 - (1.0 - l.y * l.y) / (1.333 * 1.333), 0.0));
    let t_sun = exp(-SIGMA_T * bed_depth / max(cos_sun_w, 0.2));

    // Fond : sable mouillé clair au bord, sable plus sombre avec herbiers épars au large.
    let patches = smoothstep(0.05, 0.3, fbm(bed_xz / 40.0, 3, SEED + 401u));
    var bed_albedo = mix(SHORE_WET, vec3<f32>(0.66, 0.60, 0.44), smoothstep(0.0, 1.5, bed_depth));
    bed_albedo = mix(bed_albedo, vec3<f32>(0.20, 0.30, 0.16), patches * smoothstep(1.5, 4.0, bed_depth) * 0.6);
    let bed_n = normalize(vec3<f32>(-bed.z, 1.0, -bed.w));
    // Caustiques douces et statiques (motif basse fréquence), fondues en profondeur.
    let caustic = 1.0 + 0.35 * smoothstep(0.1, 0.5, abs(fbm_filtered(bed_xz / 3.5, 3, SEED + 501u, footprint / 3.5)))
        * exp(-bed_depth * 0.25) * contact;
    let bed_light = bed_albedo / PI * sun_irradiance() * max(dot(bed_n, l), 0.0) * t_sun * shadow * caustic
        + bed_albedo * ambient(vec3<f32>(0.0, 1.0, 0.0)) * 0.5 * exp(-SIGMA_T * bed_depth);

    // Diffusion dans la colonne d'eau (approximation sous-surface) : bleu profond, turquoise lumineux en faible fond.
    let light_level = P.sun_dir.w * max(l.y, 0.05) * shadow * 0.8 + 0.6;
    let deep = vec3<f32>(0.004, 0.032, 0.085) * light_level;
    let shallow_glow = vec3<f32>(0.02, 0.19, 0.17) * light_level * exp(-depth * 0.18) * smoothstep(0.0, 1.2, depth);
    let column = deep + shallow_glow;
    // Contre-jour : la lumière traverse les rides vers l'observateur.
    let back = pow(clamp(dot(rd, l) * 0.5 + 0.5, 0.0, 1.0), 6.0) * (0.3 + 3.0 * length(vec2<f32>(dx, dz)) / e);
    let sss = vec3<f32>(0.03, 0.24, 0.20) * sun_irradiance() * back * 0.12 * smoothstep(0.5, 3.0, depth);

    let transmitted = bed_light * t_view + column * (1.0 - t_view) + sss;
    var c = reflected * fresnel + transmitted * (1.0 - fresnel) + glint;

    // Écume statique : bandes depuis le champ de distance, largeur selon la pente du fond, cassures selon le bruit.
    let breaking = clamp(slope * 4.0, 0.0, 1.0);
    let band = mix(24.0, 10.0, breaking);
    let main_band = smoothstep(2.0, 6.0, dist) * (1.0 - smoothstep(band * 0.3, band, dist));
    let fa = fbm_filtered(p.xz / 14.0, 4, SEED + 601u, footprint / 14.0);
    let fb = fbm_filtered(p.xz / 5.0, 3, SEED + 607u, footprint / 5.0);
    let phase = (dist - 5.0) / (12.0 + 4.0 * fa);
    let rings = pow(0.5 + 0.5 * cos(2.0 * PI * phase), 5.0) * exp(-dist / 30.0) * smoothstep(4.0, 10.0, dist);
    let reef = smoothstep(0.05, 0.22, slope) * (1.0 - smoothstep(2.5, 10.0, depth)) * smoothstep(12.0, 30.0, dist);
    let cover = main_band * 0.85 + rings * 0.4 + reef * 0.5;
    let breakup = clamp(0.6 + fa * 1.3 + fb * 0.45, 0.0, 1.0);
    let foam = smoothstep(0.18, 0.75, cover * breakup) * contact;
    let foam_albedo = vec3<f32>(0.88, 0.92, 0.93);
    let foam_light = foam_albedo / PI * sun_irradiance() * max(l.y, 0.0) * shadow * 0.9 + foam_albedo * ambient(vec3<f32>(0.0, 1.0, 0.0)) * 0.5;
    // Eau laiteuse sous l'écume.
    c += vec3<f32>(0.02, 0.07, 0.07) * light_level * cover * breakup * contact;
    c = mix(c, foam_light, foam * 0.75);
    return c;
}

fn haze(c: vec3<f32>, ro: vec3<f32>, rd: vec3<f32>, t: f32) -> vec3<f32> {
    let mean_y = max(ro.y + rd.y * t * 0.5, 0.0);
    let amount = 1.0 - exp(-t * 0.00006 * exp(-mean_y / 450.0));
    return mix(c, sky(normalize(vec3<f32>(rd.x, 0.02, rd.z))), amount);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<u32>(u32(P.misc.y), u32(P.misc.z));
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let res = vec2<f32>(size);
    let ndc = (vec2<f32>(id.xy) + 0.5) / res * 2.0 - 1.0;
    let tan_half = P.cam_up.w;
    let aspect = res.x / res.y;
    let ro = P.cam_pos.xyz;
    let rd = normalize(P.cam_fwd.xyz + ndc.x * aspect * tan_half * P.cam_right.xyz - ndc.y * tan_half * P.cam_up.xyz);
    let pixel_angle = 2.0 * tan_half / res.y;

    var t = 0.0;
    if (ro.y > H_MAX) {
        if (rd.y >= 0.0) {
            textureStore(hdr_out, vec2<i32>(id.xy), vec4<f32>(sky(rd), 1.0));
            return;
        }
        t = (ro.y - H_MAX) / -rd.y;
    }
    let t_water = select(1.0e9, -ro.y / rd.y, rd.y < 0.0);
    let t_end = min(t_water, 30000.0);
    let horiz = sqrt(max(1.0 - rd.y * rd.y, 0.0));
    var hit = false;
    var t_prev = t;
    var gap = 1.0e9;
    for (var i = 0; i < 400; i++) {
        if (t > t_end) {
            break;
        }
        let p = ro + rd * t;
        if (p.y > H_MAX && rd.y >= 0.0) {
            break;
        }
        gap = p.y - terrain_at(p.xz).x;
        if (gap < 0.0) {
            hit = true;
            break;
        }
        t_prev = t;
        t += max(gap * 0.9 / (abs(rd.y) + MAX_SLOPE * horiz), 0.05 + t * 0.0006);
    }
    // Terre émergée sous le point d'entrée dans l'eau : le dernier pas a sauté le contact (bord de plage).
    if (!hit && rd.y < 0.0 && t_water < 30000.0) {
        let pw = ro + rd * t_water;
        if (terrain_at(pw.xz).x > 0.0) {
            hit = true;
            t = t_water;
        }
    }
    // Rayon rasant une crête à court d'itérations : considéré comme touché (évite les trous de silhouette).
    if (!hit && t <= t_end && gap < 0.5 + t * pixel_angle * 2.0) {
        hit = true;
        t_prev = t;
        t += 4.0 * (0.5 + t * pixel_angle * 2.0);
    }

    var c: vec3<f32>;
    var t_hit: f32;
    if (hit) {
        var lo = t_prev;
        var hi = t;
        for (var k = 0; k < 10; k++) {
            let mid = 0.5 * (lo + hi);
            let p = ro + rd * mid;
            if (p.y - terrain_at(p.xz).x < 0.0) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        t_hit = 0.5 * (lo + hi);
        let p = ro + rd * t_hit;
        if (p.y <= 0.0) {
            c = shade_water(vec3<f32>(p.x, 0.0, p.z), rd, t_hit * pixel_angle);
        } else {
            c = shade_land(p, -rd, t_hit * pixel_angle);
        }
    } else if (rd.y < 0.0) {
        t_hit = t_water;
        c = shade_water(ro + rd * t_water, rd, t_water * pixel_angle);
    } else {
        textureStore(hdr_out, vec2<i32>(id.xy), vec4<f32>(sky(rd), 1.0));
        return;
    }
    c = haze(c, ro, rd, t_hit);
    textureStore(hdr_out, vec2<i32>(id.xy), vec4<f32>(c, 1.0));
}
