# Règles pour tous les agents TESS (Claude, Codex)

TESS est un moteur de rendu planétaire écrit de zéro en **Rust + wgpu + WGSL**, Windows d'abord.
Référence : `docs/TESS_Cahier_des_charges_v3.pdf` (texte : `docs/cahier_v3.txt`). Organisation : `docs/studio/organigramme.md`.

## Langue
- Docs, rapports, commentaires de haut niveau : **français**. Identifiants de code : **anglais**.

## Contexte minimal (économie de tokens, §11.11)
- Lis **uniquement** : ton ticket, les contrats qui te concernent (`docs/contracts/`), les ADR cités, et les sections du
  cahier indiquées dans le ticket. Jamais tout le dépôt ni tout le cahier par défaut.
- Lis les `README.md` des autres crates plutôt que leur code.

## Périmètre
- Un agent = une branche + un worktree + ses dossiers autorisés (listés dans le ticket). Le rapport
  `docs/tickets/reports/<ticket>.md` est **toujours** autorisé, en plus de ces dossiers.
- **Ne jamais modifier un fichier hors de son périmètre.** Besoin d'un changement ailleurs → le signaler dans le
  rapport (« ticket demandé pour <agent> »), ne pas le faire.
- Changement d'API partagée (`docs/contracts/`) : ADR → validation D1 → seulement ensuite le code.
- Pas de travail spéculatif hors ticket.

## Décisions techniques arrêtées (§3)
- Rust stable édition 2021, workspace Cargo (membres `engine/*`, `tools/*`).
- wgpu (Vulkan + DX12), WGSL, compute shaders. winit, glam (f32 GPU / f64 CPU), egui, tracy + timestamps GPU.
- Dépendances autorisées : les précédentes + serde, ron/toml, image, rayon, anyhow/thiserror, log/tracing, bytemuck.
  **Toute autre dépendance : ADR.** Les versions sont centralisées dans `[workspace.dependencies]`.
- Déterminisme : toute génération = fonction pure de (seed, descripteur, version). Hash PCG/xxhash, jamais de `rand` non seedé.
- Positions CPU en f64 ; GPU en f32 relatif à la caméra.

## Définition de terminé (§11.12)
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` verts.
- Aucun fichier hors périmètre ; README du crate à jour (rôle, interfaces, limites).
- Capture reproductible jointe quand le ticket produit une image ; coût GPU mesuré si passe de rendu.
- **Rapport de fin de ticket** dans `docs/tickets/reports/T-x.y.md` : fait, preuves, limites, suites, tokens consommés
  (estimation). Court et factuel.

## Réseau
- Le bac à sable Codex **n'a pas accès au réseau**. D3 télécharge les dépendances dans le cache Cargo local à l'avance.
  Lance toutes les commandes cargo avec `--offline`. Une dépendance absente du cache : demande-la à D3 dans le rapport.

## Encodage
- Tous les fichiers en **UTF-8**. Sous PowerShell, `Set-Content`/`Out-File` sans `-Encoding utf8` corrompt les accents :
  préfère l'outil d'édition de fichiers.

## Git
- D3 crée pour toi un worktree déjà placé sur ta branche `agent/<code>/<ticket>`. Le bac à sable Codex ne peut pas écrire
  dans `.git` : **ne lance aucune commande git qui écrit** (checkout, commit, branch…). Laisse tes changements dans le
  worktree ; D3 les committe sur ta branche après vérification. **Jamais de fusion sur `main`** : seul D3 fusionne.
