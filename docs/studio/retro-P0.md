# Rétrospective P0 — 2026-12-19

Rédigée par D3 (producteur) et DOC1. P0 validé par le propriétaire le 2026-12-19.

## Résultat
5 tickets fusionnés, 3 ADR + 2 amendements, CI locale verte, rendu déterministe (hash `130831a8836a6d19`),
0,082 ms GPU pour la démo 2 passes en 1440p sur RTX 3090. Viewer egui fonctionnel en Vulkan et DX12.

## Ce qui a coûté cher
| Problème | Cause | Règle adoptée |
|---|---|---|
| Codex ne crée ni branche ni commit | Bac à sable sans écriture dans `.git` | D3 crée worktree + branche et committe |
| Builds Codex impossibles | Bac à sable sans réseau | D3 précharge le cache Cargo ; Codex en `--offline` |
| API wgpu 30 / winit 0.30 / egui 0.38 devinées | Plus récentes que les connaissances de Codex | Briefs : lire les sources locales du registre, recopier le code qui compile |
| Arrêts prématurés de Codex (T0.4, T0.5) | Verrou global du cache Cargo quand un autre agent compile ; tâches longues d'assemblage | Une seule tâche Codex à la fois, jamais pendant une autre compilation |
| Accents corrompus | `Set-Content` PowerShell en ANSI | Fichiers en UTF-8 via l'outil d'édition |

## Bilan par modèle
| Ticket | Auteur | Essais | Remarque |
|---|---|---|---|
| T0.3 | Codex | 2 | Rapport non mis à jour au 1er rendu |
| T0.1 | Codex | 3 | API GPU devinée |
| T0.2 | Codex | 1 | Très bon sur un sujet algorithmique bien cadré |
| T0.4 | Claude (après 3 échecs Codex) | 1 | |
| T0.5 | Claude (après 3 échecs Codex) | 1 | |

## Décision D3 (§11.3) : répartition des modèles à partir de P1
- **Claude** implémente les tickets d'intégration GPU et les tickets longs (niveaux 3–4) : terrain, atmosphère,
  image, prototypes nuages/rivage.
- **Codex** implémente les tickets **courts et bien cadrés** (niveaux 1–2, surtout CPU : contrats, sérialisation,
  algorithmes testables sans GPU), lancés seuls. Codex fait **toutes les revues Q2 du code écrit par Claude**
  (lecture seule, sans compilation, ce qui ne souffre pas du verrou Cargo).
- Le code écrit par Codex est relu par Claude (D3). La règle « revue par un modèle différent de l'auteur » est tenue.
- Révisable à chaque rétrospective selon les résultats ; le propriétaire peut l'annuler.
