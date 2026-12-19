//! `tess-benchmark` : capture déterministe + benchmark GPU de la scène fixe, ou validation des shaders.
//!
//! Usage :
//!   tess-benchmark                       capture x2 (contextes neufs), PNG + rapport JSON dans bench-out/
//!   tess-benchmark --frames N            nombre d'images mesurées (défaut 120)
//!   tess-benchmark --out DIR             dossier de sortie (défaut bench-out)
//!   tess-benchmark --validate-shaders    parse + valide tous les *.wgsl du dépôt avec naga
//!   tess-benchmark --require-gpu         échoue (au lieu de sauter) si aucun adaptateur n'est trouvé
use anyhow::{bail, Context, Result};
use std::{path::PathBuf, process::ExitCode};
use tess_benchmark::{capture_fresh, run_benchmark, shaders, HeadlessGpu};

struct Args {
    validate_shaders: bool,
    require_gpu: bool,
    frames: usize,
    out: PathBuf,
}

fn parse_args() -> Result<Args> {
    let mut args = Args {
        validate_shaders: false,
        require_gpu: false,
        frames: 120,
        out: PathBuf::from("bench-out"),
    };
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--validate-shaders" => args.validate_shaders = true,
            "--require-gpu" => args.require_gpu = true,
            "--frames" => {
                args.frames = iter
                    .next()
                    .context("--frames attend un nombre")?
                    .parse()
                    .context("--frames attend un nombre")?;
            }
            "--out" => args.out = iter.next().context("--out attend un dossier")?.into(),
            other => bail!("argument inconnu : {other}"),
        }
    }
    Ok(args)
}

fn validate_shaders() -> Result<bool> {
    let root = shaders::repo_root();
    let checks = shaders::validate_tree(&root).context("parcours des shaders")?;
    let mut ok = true;
    for check in &checks {
        match &check.error {
            None => println!("OK   {}", check.path.display()),
            Some(error) => {
                ok = false;
                eprintln!("ERR  {}\n{error}", check.path.display());
            }
        }
    }
    println!("{} shader(s) WGSL validé(s)", checks.len());
    Ok(ok && !checks.is_empty())
}

fn run(args: &Args) -> Result<bool> {
    let Some(first) = capture_fresh()? else {
        if args.require_gpu {
            bail!("aucun adaptateur GPU trouvé");
        }
        println!("aucun adaptateur GPU trouvé : benchmark sauté");
        return Ok(true);
    };
    let second = capture_fresh()?.context("adaptateur disparu entre les deux rendus")?;
    println!("hash rendu 1 : {}", first.hash_hex());
    println!("hash rendu 2 : {}", second.hash_hex());
    first.save_png(&args.out.join("scene.png"))?;
    let identical = first.hash == second.hash && first.pixels == second.pixels;
    if !identical {
        second.save_png(&args.out.join("scene-2.png"))?;
        eprintln!("ÉCHEC : les deux rendus diffèrent");
    }

    let gpu = HeadlessGpu::new()?.context("adaptateur disparu avant le benchmark")?;
    let report = run_benchmark(&gpu, args.frames, first.hash);
    let json = serde_json::to_string_pretty(&report)?;
    std::fs::create_dir_all(&args.out)?;
    std::fs::write(args.out.join("report.json"), &json)?;
    println!("{json}");
    if !report.timestamps_available {
        eprintln!("attention : timestamps GPU indisponibles, pas de temps par passe");
    }
    Ok(identical)
}

fn main() -> ExitCode {
    let result = parse_args().and_then(|args| {
        if args.validate_shaders {
            validate_shaders()
        } else {
            run(&args)
        }
    });
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("erreur : {error:#}");
            ExitCode::FAILURE
        }
    }
}
