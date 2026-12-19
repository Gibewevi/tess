# Tableau TESS — tenu par D3

Jalon en cours : **P1 Silhouette**. P0 validé par le propriétaire le 2026-12-19.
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

## P1 — Silhouette (en cours depuis le 2026-12-19, P0 validé par le propriétaire)
Sortie attendue : S01 qui retrouve le ton de l'illustration. Répartition des modèles : voir `docs/studio/retro-P0.md`.

| Ticket | Titre | Agent | Modèle / effort | Dépend de | Statut |
|---|---|---|---|---|---|
| ADR-004 | Descripteur v1, ressources partagées, FrameUniforms | D1 + AR1/2/3 | Claude / 4 | — | ✅ Accepté |
| — | `docs/rendering.md` (AR2), `docs/procedural.md` (AR3) | AR2, AR3 | Claude / 4 | — | ✅ Accepté |
| T1.0c | CI sans rendu logiciel | A9 | Claude / 1 | — | ✅ Fusionné |
| T1.0d | CI plus rapide | A9 | Claude / 1 | — | ✅ Fusionné |
| T1.0b | PlanetDescriptor v1 | A7 | Codex (codex exec) / 1 | ADR-004 | ✅ Fusionné (1er essai) |
| T1.0a | Blackboard, FrameUniforms, DebugView, pipeline viewer | A1 | Codex (codex exec) / 2 | ADR-004 | ✅ Fusionné (1er essai) |
| T1.5 | Prototype nuages isolés | A4 | Claude / 4 | — | ✅ Fusionné |
| T1.6 | Prototype rivage | A5 | Claude / 3 | — | ✅ Fusionné |
| T1.1 | Cube-sphère + CDLOD + culling d'horizon | A2 | Claude / 3 | T1.0a/b | ✅ Fusionné |
| T1.4 | HDR + tone mapping AgX | A6 | Claude / 3 | T1.0a | ✅ Fusionné |
| T1.2 | Relief v0 + couleurs | A2 | Claude / 3 | T1.1 | ✅ Fusionné |
| T1.3 | Atmosphère v0 + éclairage différé v0 | A3 | Claude / 4 | T1.0a/b, T1.1 | ✅ Fusionné |
| T1.7 | Galerie S01 + revues Q3/D2 | A9 + D3 | Claude / 2 | T1.2–T1.4 | 🔄 En cours (finitions T1.7a/b/c lancées) |
| RFC-001 | Ombres des bâtiments 5–20 km | AR2 + R2 | — | — | avant P3 |

Vagues : (1) T1.0c, puis Codex T1.0b → T1.0a seul ; (2) T1.5, T1.6, T1.1, T1.4 en parallèle ; (3) T1.2, T1.3 ; (4) T1.7.

## P0 — historique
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
- 2026-12-19 : **P0 validé par le propriétaire.** Rétrospective P0 (`docs/studio/retro-P0.md`), ADR-004, architecture rendu/procédural, tickets P1 écrits.
- 2026-12-19 : le plugin Codex tronquait les tâches ; `codex exec` direct fonctionne (T1.0b du 1er coup). T1.6 prototype rivage fusionné (images dans prototypes/shore/out). Suite AR2 : ressource partagée « distance au rivage » à ajouter à rendering.md avant P4.
- 2026-12-19 : T1.0a (Codex, codex exec) et T1.5 fusionnés. Critique Q3 nuages pour P3 : côtés verticaux, banding autour du soleil, cumulus trop uniformes ; texture de forme R8 précombinée avec mips (8 Mo RGBA8 > L2 de 6 Mo).
- 2026-12-19 : T1.4 fusionné (0,10 ms). Correctif D3 du validateur (préfixe common.wgsl) : main cassé depuis T1.6, faute de vérification post-fusion — D3 lance désormais le workspace complet après chaque fusion. Suites A1 : exposure_ev100 en mode auto (compensation et non EV appliquée), README render (DebugPresent n'est plus le chemin de présentation). K=12,5 → image ~0,8 EV plus sombre, à juger en T1.7.
- 2026-12-19 : T1.3 fusionné (image 1,5 ms). Suites : double anneau dans le limbe, voile gris, mesure d'exposition à pondérer (A6), fond bleu nuit. Pipeline : atmosphere.luts → planet → lighting → sky → post.
- 2026-12-19 : T1.2 fusionné après 2 passes Q3. Suites (T1.7 / polish) : image terne/sombre, fond marin à sec coloré en herbe, quelques pics pointus, sillons en vermicelle, rivières (canal RIVER réservé).
