# Tableau TESS — tenu par D3

Jalon en cours : **P0 Fondations** (itération 0). Règle : aucun module visuel avant validation de P0.
Max 6 agents qui codent en parallèle.

| Ticket | Titre | Agent | Modèle / effort | Dépend de | Statut |
|---|---|---|---|---|---|
| ADR-001 | Pile technique | D1 + AR1 | Claude / 4 | — | ✅ Accepté |
| ADR-002 | Coordonnées et précision | D1 + AR1 | Claude / 4 | — | ✅ Accepté |
| ADR-003 | Render graph et contrats v0 | D1 + AR1 | Claude / 4 | — | ✅ Accepté |
| — | Squelette workspace Cargo | AR1 | Claude | ADR-001 | ✅ Fusionné |
| T0.1 | Fenêtre + device + swapchain + core | A1 | Codex / 3 | ADR-001/003 | 🔄 En cours |
| T0.3 | IDs et coordonnées | A7 | Codex / 2 | ADR-002/003 | ✅ Fusionné (1 itération de revue) |
| T0.2 | Render graph minimal | A1 | Codex / 4 | T0.1 | ⏳ Prêt après T0.1 |
| T0.5 | Viewer minimal | A8 | Codex / 2 | T0.1, T0.2, T0.3 | 📋 Backlog |
| T0.4 | CI + capture déterministe | A9 | Codex / 2 | T0.2 | 📋 Backlog |

## Ordre de fusion prévu
T0.3 et T0.1 (parallèle) → T0.2 → T0.5 et T0.4 (parallèle) → **démo P0** au propriétaire :
triangle + capture déterministe + rapport de perf.

## Journal
- 2026-12-18 : studio créé, ADR-001/002/003 acceptés, squelette workspace, lancement A1 (T0.1) et A7 (T0.3) sur Codex.
- 2026-12-18 : bac à sable Codex sans réseau ni écriture .git → D3 prépare worktrees, cache Cargo, commits. T0.3 fusionné (5 tests). T0.1 en revue (clippy rouge).
