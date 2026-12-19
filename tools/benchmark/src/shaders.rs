//! Validation naga (parse WGSL + validation du module) de tous les `*.wgsl` d'un dépôt.
use std::path::{Path, PathBuf};

const SKIPPED_DIRS: &[&str] = &["target", ".git", "bench-out", "captures", "node_modules"];

/// Résultat de validation d'un fichier.
pub struct ShaderCheck {
    pub path: PathBuf,
    pub error: Option<String>,
}

/// Liste récursivement les fichiers `*.wgsl` sous `root`, triés, en ignorant les dossiers de build.
pub fn find_wgsl_files(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if !SKIPPED_DIRS.contains(&name.as_ref()) && !name.starts_with('.') {
                    stack.push(path);
                }
            } else if path.extension().is_some_and(|ext| ext == "wgsl") {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Parse et valide une source WGSL. Renvoie le diagnostic formaté en cas d'erreur.
pub fn validate_source(source: &str, path: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| error.emit_to_string_with_path(source, path))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| error.emit_to_string_with_path(source, path))?;
    Ok(())
}

/// Valide tous les `*.wgsl` sous `root`.
pub fn validate_tree(root: &Path) -> std::io::Result<Vec<ShaderCheck>> {
    find_wgsl_files(root)?
        .into_iter()
        .map(|path| {
            let source = std::fs::read_to_string(&path)?;
            let display = path.display().to_string();
            let mut error = validate_source(&source, &display).err();
            // Convention : un `common.wgsl` voisin est préfixé à la source au chargement ;
            // un fichier qui échoue seul est revalidé avec ce préfixe.
            if error.is_some() {
                let common = path.with_file_name("common.wgsl");
                if common != path && common.is_file() {
                    let prefixed = format!("{}\n{}", std::fs::read_to_string(&common)?, source);
                    if validate_source(&prefixed, &display).is_ok() {
                        error = None;
                    }
                }
            }
            Ok(ShaderCheck { error, path })
        })
        .collect()
}

/// Racine du dépôt déduite de l'emplacement du crate (`tools/benchmark`).
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_wgsl() {
        assert!(validate_source("fn main( {", "bad.wgsl").is_err());
        assert!(validate_source("fn f() -> u32 { return 1.5; }", "bad.wgsl").is_err());
    }

    #[test]
    fn all_repo_shaders_are_valid() {
        let checks = validate_tree(&repo_root()).expect("parcours du dépôt");
        assert!(!checks.is_empty(), "aucun shader trouvé");
        let failures = checks
            .iter()
            .filter_map(|check| check.error.as_deref())
            .collect::<Vec<_>>();
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
