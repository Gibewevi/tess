# tess-atmosphere

Atmosphère physique en LUTs (Hillaire 2020) à l'échelle miniature (ADR-005), ciel vu de l'espace, limbe, soleil et
champ d'étoiles (T1.3). Propriétaire : A3 Atmosphère & lumière.

## Interfaces

- `AtmosphereModel::new(&AtmosphereParams, radius_m)` : coefficients en m⁻¹ dérivés des fractions de R
  (`thickness_r`, `scale_height_r`) avec la règle ADR-005 β = β_Terre × H_Terre / H (épaisseur optique verticale
  indépendante du rayon ; testé). Rayleigh, Mie (H_M = 0,15 H_R, échelle `haze`/0,2), ozone en tente.
  `blackbody_rgb(T)` : couleur du soleil (corps noir, CMF Wyman 2013, Y = 1).
- `Atmosphere::new(device, width, height, AtmosphereControls, RadiusSource)` : ressources partagées entre deux
  features. `RadiusSource = Rc<dyn Fn() -> f64>` relit le rayon de la planète à chaque image.
  - `luts_feature()` → passes `atmosphere.luts` (transmittance 256×64, diffusion multiple 32×32, irradiance du ciel
    en SH ordre 2 — 6 coefficients, 32×32 ×6) recalculées **seulement** si le modèle, l'albédo du sol, le facteur de
    diffusion multiple ou la douceur du terminateur changent ; `atmosphere.camera_luts` (sky-view 192×108, froxels
    de perspective aérienne 32³) seulement si la caméra est dans l'atmosphère ou si une vue de debug les montre.
    Textures persistantes hors graphe (passes `side_effect`).
  - `sky_feature()` → passe `atmosphere.sky` (compute) : écrit les pixels de ciel (`scene.depth == 0`) de
    `scene.color` : ray march de la coquille (`view_steps`, 24 par défaut) avec diffusion multiple, soleil (disque
    assombri au bord), étoiles. Vues de debug des LUTs en plein écran (`LutDebug`).
  - `read_layout()/read_bind_group()` + `compose_with_atmosphere(body)` : groupe 1 et fonctions WGSL
    (`view_scattering`, `sky_irradiance`, `sun_transmittance`…) pour les passes clientes (`tess-lighting`).
  - `lut_passes()` : identifiants des passes LUT pour `depends_on`.
- `AtmosphereSettings` (via `AtmosphereControls`, `Arc<Mutex>`) : `params`, `rim_strength` (renfort du limbe aux
  incidences rasantes, multiplie la diffusion physique, jamais un halo uniforme), `disk_haze` (densité du voile vu
  au centre du disque, 0,5), `terminator_softness_deg`, `sun_angular_radius_deg`, `ground_albedo`,
  `multi_scattering`, `view_steps`, `star_luminance`, `debug`/`debug_slice`, `always_recompute`.
  `readout()` : altitude caméra, nombre de recalculs des LUTs statiques.
- Unités : luminances en cd/m² (soleil en lux × couleur), cohérentes avec l'exposition automatique de `tess-post`.

## Limites

- Ombre de la planète sur l'atmosphère approchée (horizon lissé par `terminator_softness_deg`), pas d'ombre du
  relief ni des nuages.
- Les froxels de perspective aérienne ne servent qu'en caméra dans l'atmosphère ; vu de l'espace la perspective
  aérienne est intégrée par pixel (plus précis, coût mesuré ≤ 0,35 ms à 1440p).
- Pas de diffusion par les nuages (P2), ni de réflexion de la lune / lumière zodiacale.
