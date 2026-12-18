# Studio TESS — Organigramme et affectations

Source : cahier des charges v3.0, §11. Tenu par D3 (producteur). Dernière mise à jour : 2026-12-18.

**Propriétaire (humain)** : vision, validation artistique, Go/No-Go. Client et président.

Répartition des modèles (§11.3) : **Claude** = direction, architecture, R&D, critique visuelle, revue.
**Codex** = implémentation. Toute revue est faite par un modèle différent de l'auteur.

## Direction

| Code | Rôle | Tenu par | Possède | Rend compte à | Actif dès |
|---|---|---|---|---|---|
| D1 | Directeur technique | Claude (effort 4) | `docs/adr/`, `docs/rfc/` (décision) | Propriétaire | **P0** |
| D2 | Directeur artistique | Claude (effort 3) | `assets/reference/`, presets esthétiques | Propriétaire | P1 |
| D3 | Producteur / orchestrateur | Claude (session principale) — ne code pas | `docs/board.md`, `docs/tickets/` | Propriétaire | **P0** |

## Conseil d'architecture (sous D1)

| Code | Rôle | Tenu par | Possède | Actif dès |
|---|---|---|---|---|
| AR1 | Architecte moteur | Claude | `docs/contracts/`, API de `engine/render` | **P0** |
| AR2 | Architecte rendu | Claude | `docs/rendering.md` | P1 |
| AR3 | Architecte procédural | Claude | `docs/procedural.md` | P1 |
| AR4 | Architecte performance | Claude | `docs/performance.md` | **P0** |
| R1 | Veille technologique | Claude | `docs/research/` | P1 |
| R2 | Prototypeur | Codex | `prototypes/` | P3 |

## Pôles de production (Codex)

| Pôle | Agent | Dossiers | Architecte référent | Actif dès |
|---|---|---|---|---|
| Fondations | **A1** Core/RHI | `engine/core`, `engine/gpu`, `engine/render` | AR1 | **P0** |
| Fondations | **A7** Espace & données | `engine/world`, `engine/space` | AR1 | **P0** |
| Monde | A2 Terrain | `engine/planet` | AR3 | P1 |
| Monde | A10 Civilisations | `engine/civ` | AR3 | P3 |
| Ciel | A3 Atmosphère & lumière | `engine/atmosphere`, `engine/lighting` | AR2 | P1 |
| Ciel | A4 Nuages & météo | `engine/clouds`, `engine/weather` | AR2 | P3 (proto T1.5 en P1) |
| Eau & image | A5 Océans | `engine/ocean` | AR2 | P3 (proto T1.6 en P1) |
| Eau & image | A6 Image | `engine/post` | AR2 | P1 |
| Art | A11 Direction artistique | `engine/beauty` | D2 | P3 |
| Outils | **A8** Outils | `tools/viewer`, `tools/capture` | AR1 | **P0** |
| Qualité | **A9** QA / perf | `tests/`, `tools/benchmark`, `.github/` | AR4 | **P0** |

## Qualité et documentation

| Code | Rôle | Tenu par | Possède | Actif dès |
|---|---|---|---|---|
| Q2 | Relecteur de code | Claude pour le code Codex (et Codex pour le code Claude) | — | P1 (D3 relit en P0) |
| Q3 | Critique visuel | Claude | `docs/reviews/` | P1 |
| DOC1 | Rédacteur technique | Claude | `docs/` (hors ADR) | **P0** |

## Effectif actif par phase (§11.9)

- **P0 (en cours)** : D1, D3, AR1, AR4, A1, A7, A8, A9, DOC1
- P1–P2 : + D2, AR2, AR3, A2, A3, A6, Q2, Q3, R1
- P3–P5 : + A4, A5, A10, A11, R2
- P6–P7 : effectif complet

Règle : **au plus 6 agents qui écrivent du code en même temps.**

## Mode opératoire concret

- Chaque agent Codex reçoit **un ticket** (`docs/tickets/T-x.y.md`), travaille dans **un worktree git** sur la branche
  `agent/<code>/<ticket>` et ne touche que ses dossiers autorisés.
- D3 (Claude) lance l'agent, relit le rapport de fin de ticket, fait la revue Q2 (modèle différent de l'auteur),
  vérifie la CI locale (`fmt`, `clippy -D warnings`, tests) puis fusionne sur `main` dans l'ordre des dépendances.
- Escalade : agent → architecte référent → D1/D2 → propriétaire.
