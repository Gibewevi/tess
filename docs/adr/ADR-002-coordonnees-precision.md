# ADR-002 — Coordonnées et précision

- Statut : **Accepté** (D1 + AR1, 2026-12-18). Le déterminisme et la précision relèvent de l'accord du propriétaire.
- Références : cahier §3 (Précision), §6.7, ticket T0.3. Crate propriétaire : `engine/world` (A7).

## Unités et types
- Unité de longueur CPU : **mètre**, en `f64` (`glam::DVec3`). Temps : secondes `f64`.
- Côté GPU : `f32`, **toujours relatif à la caméra** (camera-relative rendering). Aucune position absolue envoyée au GPU.

## Hiérarchie de repères
`GalaxyId → SystemId → BodyId` (une planète, une lune ou une étoile est un `BodyId`). Chaque corps a un parent optionnel
(`BodyId` parent → enfant, prévu pour les lunes dès P0).

| Repère | Origine | Axes |
|---|---|---|
| Galaxie | centre galactique | fixe |
| Système | barycentre de l'étoile | plan de l'écliptique = XZ, Y = nord écliptique |
| Planète (inertiel) | centre de la planète | parallèle au repère Système |
| Planète (fixe/tournant) | centre de la planète | Y = axe de rotation (incliné de `axial_tilt_deg`), tourne de `2π·t/day_length_s` |
| Vue | caméra | relatif caméra, f64 puis converti en f32 |

Les positions en Système sont en `f64` mètres (1 UA ≈ 1,496e11 m, précision f64 ≈ 3e-5 m à cette distance → OK).
Les positions Galaxie utilisent un couple (secteur entier `i64`, décalage `f64`) ; aucun rendu Galaxie en phase 1.

## Conversion camera-relative
`p_gpu: Vec3 = (p_world_f64 - camera_pos_f64).as_vec3()` ; la matrice vue ne contient **aucune translation**
(seulement l'orientation) ; projection à **profondeur inversée** (reverse-Z, `Depth32Float`, plan lointain infini).

## Critère de précision (T0.3)
Erreur < 1 mm après conversion camera-relative pour un objet situé à ≤ 10 km de la caméra, la caméra étant à 1 UA de
l'origine. Tests unitaires dans `engine/world`.

## Identifiants
IDs = newtypes `u64` (`GalaxyId`, `SystemId`, `BodyId`, `PlanetId`), dérivés de la seed par hash déterministe ; sérialisables (serde).
