# Tableau TESS — tenu par D3

Jalon en cours : **P0 Fondations** (itération 0). Règle : aucun module visuel avant validation de P0.
Max 6 agents qui codent en parallèle.

| Ticket | Titre | Agent | Modèle / effort | Dépend de | Statut |
|---|---|---|---|---|---|
| ADR-001 | Pile technique | D1 + AR1 | Claude / 4 | — | ✅ Accepté |
| ADR-002 | Coordonnées et précision | D1 + AR1 | Claude / 4 | — | ✅ Accepté |
| ADR-003 | Render graph et contrats v0 | D1 + AR1 | Claude / 4 | — | ✅ Accepté |
| — | Squelette workspace Cargo | AR1 | Claude | ADR-001 | ✅ Fusionné |
| T0.1 | Fenêtre + device + swapchain + core | A1 | Codex / 3→4 | ADR-001/003 | ✅ Fusionné (3 itérations, effort relevé) |
| T0.3 | IDs et coordonnées | A7 | Codex / 2 | ADR-002/003 | ✅ Fusionné (1 itération de revue) |
| T0.2 | Render graph minimal (+ reliquats T0.1) | A1 | Codex / 4 | T0.1 | ✅ Fusionné (1er essai) |
| T0.5 | Viewer minimal | A8 | Claude (après 3 échecs Codex), revue Codex | T0.1, T0.2, T0.3 | ✅ Fusionné |
| T0.4 | CI + capture déterministe | A9 | Claude (après 3 échecs Codex), revue Codex | T0.2 | ✅ Fusionné |

## Prochain jalon (P1) et points ouverts
| Élément | Type | Responsable | Échéance |
|---|---|---|---|
| T1.1 Cube-sphère + CDLOD | Ticket (critère de culling d'horizon inclus) | A2 / AR3 | P1 |
| RFC-001 Ombres des bâtiments 5–20 km | RFC (voir `docs/research/R1-001-ombres-batiments.md`) | AR2 + R2 | **avant P3** |

## Ordre de fusion prévu
T0.3 et T0.1 (parallèle) → T0.2 → T0.5 et T0.4 (parallèle) → **démo P0** au propriétaire :
triangle + capture déterministe + rapport de perf.

## Journal
- 2026-12-18 : studio créé, ADR-001/002/003 acceptés, squelette workspace, lancement A1 (T0.1) et A7 (T0.3) sur Codex.
- 2026-12-18 : bac à sable Codex sans réseau ni écriture .git → D3 prépare worktrees, cache Cargo, commits. T0.3 fusionné (5 tests). T0.1 en revue (clippy rouge).
- 2026-12-19 : T0.1 fusionné ; viewer vérifié par D3 sur RTX 3090 (Vulkan + DX12, timestamps dispo). Reliquats reportés dans T0.2 : hook de panique à déplacer dans engine/core, surface Lost → recréation, helpers buffers/textures. Dépôt GitHub privé Gibewevi/tess créé.
- 2026-12-19 : avis externe intégré : note de veille R1-001 (ombres des bâtiments, RFC-001 avant P3) et critère de culling d'horizon dans T1.1.
- 2026-12-19 : T0.2 fusionné du premier coup (Vulkan 0,116 ms, DX12 0,079 ms). ADR-003 amendé (recompilation à chaque changement de configuration), serde_json autorisé (ADR-001). T0.4 (A9) et T0.5 (A8) lancés en parallèle.
- 2026-12-19 : T0.4 : 3 arrêts prématurés de Codex (API wgpu devinée, arrêt après lecture) → réattribué à Claude pour l'implémentation (§11.3), revue croisée par Codex. T0.5 (A8) relancé seul sur Codex.
- 2026-12-19 : T0.4 fusionné (hash identique 130831a8836a6d19 en Vulkan et DX12 ; 0,081 ms GPU/image). Cause probable des arrêts Codex : verrou global du cache Cargo quand un autre agent compile → une seule compilation à la fois.
- 2026-12-19 : T0.5 : 3 arrêts prématurés de Codex, dont un seul en exécution → réattribué à Claude. Bilan P0 Codex : T0.3 et T0.2 réussis, T0.1 en 3 essais, T0.4 et T0.5 réattribués. À examiner en rétrospective (répartition des modèles, §11.3).
- 2026-12-19 : T0.5 fusionné. **Tous les tickets P0 sont fusionnés.** Suites notées : échec d'écriture PNG à remonter dans l'UI ; passe egui hors graphe (pas de timestamp GPU). Démo P0 à présenter au propriétaire.
