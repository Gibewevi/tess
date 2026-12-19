//! Aperçu CPU rapide du générateur (formes, pas l'éclairage) : vue orthographique, PPM.
//! `cargo run --release -p tess-planet --example terrain_preview -- <seed> <sortie.ppm> [yaw°] [pitch°] [zoom]`
//! Modes : `<seed> <sortie.ppm> map` (carte équirectangulaire + frontières de plaques) ; `<seed> x view` (lacet et
//! tangage représentatifs, pour cadrer les captures) ; `<seed> x land` (part de terres mesurée).
//! `TESS_WATER=0.3` fixe la part d'eau.
use glam::Vec3;
use tess_planet::terrain::{Terrain, TerrainParams, BEACH_WIDTH};

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seed: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let out = args.get(2).cloned().unwrap_or_else(|| "preview.ppm".into());
    let yaw: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let pitch: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20.0);
    let zoom: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let terrain = Terrain::generate(TerrainParams {
        seed,
        // Part d'eau : variable d'environnement `TESS_WATER` (0..1), sinon défaut du descripteur.
        water_fraction: std::env::var("TESS_WATER")
            .ok()
            .and_then(|w| w.parse().ok())
            .unwrap_or(TerrainParams::default().water_fraction),
        ..TerrainParams::default()
    });
    eprintln!("{terrain:?}");
    if args.get(3).is_some_and(|m| m == "view") {
        // Cadrage représentatif (lacet°, tangage°) : part de terres visible proche de la part globale, côtes
        // nombreuses.
        let samples: Vec<(Vec3, bool, bool)> = (0..6000)
            .map(|k| {
                let z = 1.0 - 2.0 * (k as f32 + 0.5) / 6000.0;
                let r = (1.0 - z * z).sqrt();
                let phi = 2.399_963 * k as f32;
                let d = Vec3::new(r * phi.cos(), z, r * phi.sin());
                let f = terrain.fields_at(d.as_dvec3());
                (d, f.height_frac > 0.0, f.coast_distance.abs() < 0.02)
            })
            .collect();
        let global = samples.iter().filter(|s| s.1).count() as f32 / samples.len() as f32;
        let mut best = (0.0, 0.0, f32::MIN);
        for yaw in (0..360).step_by(10) {
            for pitch in (-30..=30).step_by(10) {
                let (y, p) = ((yaw as f32).to_radians(), (pitch as f32).to_radians());
                let v = Vec3::new(y.sin() * p.cos(), p.sin(), y.cos() * p.cos());
                let (mut weight, mut land, mut coast) = (0.0, 0.0, 0.0);
                for (d, is_land, is_coast) in &samples {
                    let w = d.dot(v);
                    if w > 0.0 {
                        weight += w;
                        land += if *is_land { w } else { 0.0 };
                        coast += if *is_coast { w } else { 0.0 };
                    }
                }
                let score = coast / weight - 1.5 * (land / weight - global).abs();
                if score > best.2 {
                    best = (yaw as f32, pitch as f32, score);
                }
            }
        }
        println!("{} {}", best.0, best.1);
        return;
    }
    if args.get(3).is_some_and(|m| m == "land") {
        // Part de terres réelle (altitude > 0) sur 200 000 directions uniformes.
        let n = 200_000;
        let land = (0..n)
            .filter(|&k| {
                let z = 1.0 - 2.0 * (k as f32 + 0.5) / n as f32;
                let r = (1.0 - z * z).sqrt();
                let phi = 2.399_963 * k as f32;
                terrain.height_frac(Vec3::new(r * phi.cos(), z, r * phi.sin())) > 0.0
            })
            .count();
        println!(
            "seed {seed}: terres {:.1} % (percentile {:.1} %)",
            100.0 * land as f32 / n as f32,
            100.0 * terrain.stats.land_fraction
        );
        return;
    }
    if args.get(3).is_some_and(|m| m == "creases") {
        // Diagnostic : courbure (laplacien discret) de l'altitude affichée, en carte équirectangulaire ; rouge =
        // arêtes de faces du cube.
        let (w, h) = (2048usize, 1024usize);
        let e = std::f32::consts::PI / h as f32;
        let dir =
            |lon: f32, lat: f32| Vec3::new(lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos());
        let hd = |d: Vec3| terrain.height_frac(d).max(0.0);
        let mut img = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let lon =
                    (x as f32 + 0.5) / w as f32 * std::f32::consts::TAU - std::f32::consts::PI;
                let lat = std::f32::consts::FRAC_PI_2 - (y as f32 + 0.5) * e;
                let c = hd(dir(lon, lat));
                let ce = lat.cos().max(0.05);
                let lap = (hd(dir(lon + e / ce, lat))
                    + hd(dir(lon - e / ce, lat))
                    + hd(dir(lon, lat + e))
                    + hd(dir(lon, lat - e))
                    - 4.0 * c)
                    .abs();
                let v = (lap / 2e-4).min(1.0);
                let d = dir(lon, lat).abs();
                let m = d.max_element();
                let mid = d.x + d.y + d.z - m - d.min_element();
                let edge = (m - mid) < 0.002;
                let k = (y * w + x) * 3;
                let g = (v * 255.0) as u8;
                img[k] = if edge { 255 } else { g };
                img[k + 1] = g;
                img[k + 2] = if c > 0.0 { g.max(40) } else { g };
            }
        }
        let mut file = std::fs::File::create(&out).expect("fichier");
        use std::io::Write;
        write!(file, "P6\n{w} {h}\n255\n").unwrap();
        file.write_all(&img).unwrap();
        return;
    }
    if args.get(3).is_some_and(|m| m == "map") {
        write_map(&terrain, &out);
        return;
    }
    let size = 800usize;
    let (yaw, pitch) = (yaw.to_radians(), pitch.to_radians());
    let forward = -Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    );
    let right = forward.cross(Vec3::Y).normalize();
    let up = right.cross(forward);
    let sun = (Vec3::new(-0.5, 0.6, 0.6) - forward * 0.5).normalize();
    let deep = Vec3::new(0.060, 0.361, 0.701);
    let shallow = Vec3::new(0.212, 0.799, 0.745);
    let sand = Vec3::new(0.896, 0.716, 0.423);
    let grass = Vec3::new(0.381, 0.716, 0.084);
    let highland = Vec3::new(0.212, 0.539, 0.068);
    let rock = Vec3::new(0.716, 0.468, 0.604);
    let snow = Vec3::new(0.965, 0.922, 0.939);
    let mut image = vec![0u8; size * size * 3];
    for y in 0..size {
        for x in 0..size {
            let sx = ((x as f32 + 0.5) / size as f32 * 2.0 - 1.0) * 1.1 / zoom;
            let sy = (1.0 - (y as f32 + 0.5) / size as f32 * 2.0) * 1.1 / zoom;
            let r2 = sx * sx + sy * sy;
            if r2 >= 1.0 {
                continue;
            }
            let d = (right * sx + up * sy - forward * (1.0 - r2).sqrt()).normalize();
            let f = terrain.fields_at(d.as_dvec3());
            let h = f.height_frac;
            // Normale par différences finies (hauteur affichée, mer plate).
            let e = 0.0015;
            let t1 = d.any_orthonormal_vector();
            let t2 = d.cross(t1);
            let hs = |v: Vec3| terrain.height_frac(v.normalize()).max(0.0);
            let p = |v: Vec3| v.normalize() * (1.0 + hs(v));
            let du = p(d + t1 * e) - p(d - t1 * e);
            let dv = p(d + t2 * e) - p(d - t2 * e);
            let mut n = du.cross(dv).normalize();
            if n.dot(d) < 0.0 {
                n = -n;
            }
            let c = if h < 0.0 {
                n = d;
                let mut c = mix(shallow, deep, smoothstep(0.002, 0.03, -h));
                c = mix(
                    c,
                    Vec3::new(0.8, 0.97, 0.95),
                    (1.0 - smoothstep(0.0, 0.008, -f.coast_distance)) * 0.5,
                );
                c
            } else {
                let mut c = mix(
                    mix(grass, sand, 0.4),
                    grass,
                    smoothstep(0.25, 0.7, f.moisture),
                );
                c = mix(c, highland, smoothstep(0.012, 0.035, h) * 0.8);
                let rocky = smoothstep(0.02, 0.045, h) * (0.4 + 0.6 * f.uplift)
                    + 0.5 * smoothstep(0.25, 0.6, 1.0 - n.dot(d));
                c = mix(c, rock, rocky);
                c = mix(c, snow, smoothstep(0.05, 0.062, h));
                c = mix(
                    c,
                    sand,
                    1.0 - smoothstep(BEACH_WIDTH * 0.75, BEACH_WIDTH * 1.4, f.coast_distance),
                );
                c
            };
            let light = 0.12 + (n.dot(sun) + 0.2).max(0.0) / 1.2;
            let rgb = c * light;
            for k in 0..3 {
                let v = rgb[k].max(0.0).powf(1.0 / 2.2).min(1.0);
                image[(y * size + x) * 3 + k] = (v * 255.0) as u8;
            }
        }
    }
    let mut data = format!("P6 {size} {size} 255\n").into_bytes();
    data.extend_from_slice(&image);
    std::fs::write(&out, data).expect("écriture");
}

/// Carte équirectangulaire : altitude (couleurs hypsométriques), frontières de plaques (convergentes en rouge,
/// divergentes en bleu), côte.
fn write_map(terrain: &Terrain, out: &str) {
    let (w, h) = (1600usize, 800usize);
    let mut image = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let lon = (x as f32 + 0.5) / w as f32 * std::f32::consts::TAU;
            let lat =
                std::f32::consts::FRAC_PI_2 - (y as f32 + 0.5) / h as f32 * std::f32::consts::PI;
            let d = Vec3::new(lat.cos() * lon.cos(), lat.sin(), lat.cos() * lon.sin());
            let f = terrain.fields_at(d.as_dvec3());
            let a = f.height_frac;
            let mut c = if a < 0.0 {
                mix(
                    Vec3::new(0.55, 0.8, 0.95),
                    Vec3::new(0.05, 0.15, 0.45),
                    -a / 0.04,
                )
            } else {
                let t = a / 0.07;
                let low = mix(Vec3::new(0.2, 0.6, 0.2), Vec3::new(0.9, 0.85, 0.3), t * 2.5);
                mix(low, Vec3::new(0.6, 0.3, 0.2), t * 2.5 - 1.0)
                    .lerp(Vec3::ONE, ((t - 0.75) * 4.0).clamp(0.0, 1.0))
            };
            // Isolignes tous les 0,01 R.
            if (a / 0.01).fract().abs() < 0.06 && a > 0.0 {
                c *= 0.8;
            }
            if f.boundary.distance < 0.004 {
                c = match f.boundary.kind {
                    tess_planet::terrain::BoundaryKind::Convergent => Vec3::new(1.0, 0.1, 0.1),
                    tess_planet::terrain::BoundaryKind::Divergent => Vec3::new(0.1, 0.3, 1.0),
                    tess_planet::terrain::BoundaryKind::Transform => Vec3::new(0.9, 0.9, 0.9),
                };
            }
            for k in 0..3 {
                image[(y * w + x) * 3 + k] = (c[k].clamp(0.0, 1.0) * 255.0) as u8;
            }
        }
    }
    let mut data = format!("P6 {w} {h} 255\n").into_bytes();
    data.extend_from_slice(&image);
    std::fs::write(out, data).expect("écriture");
}
