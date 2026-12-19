# tess-lighting

Éclairage différé v0 (T1.3) : lit le G-buffer de la planète et produit `scene.color` (luminances physiques,
cd/m²) pour les pixels de surface, perspective aérienne comprise. Propriétaire : A3 Atmosphère & lumière.

## Interfaces

- `DeferredLighting::new(device, width, height, &Atmosphere, LightingControls)` : `RenderFeature`, passe
  `lighting.deferred` (compute 8×8). Lit `gbuffer.albedo`, `gbuffer.normal`, `gbuffer.material`, `scene.depth` ;
  **crée** `scene.color` (`Rgba16Float`, `STORAGE_BINDING | TEXTURE_BINDING`) ; dépend des passes LUT.
- Modèle : soleil filtré par la transmittance (couleur au sol), Lambert avec *light wrap*, terminateur doux,
  ambiance du ciel par SH (irradiance précalculée), ombres teintées bleu-lilas (`shadow_tint`), sol mat ; eau
  (matériau G-buffer) : GGX + Fresnel (F0 0,02) et reflet du ciel ; lumière nocturne (`night_lux`, lumière des
  étoiles, sous le seuil de l'histogramme). Puis `couleur·T + L_aérienne·renfort_limbe`.
- `LightingSettings` (via `LightingControls`) : `wrap`, `ambient_strength`, `shadow_tint`, `night_lux`,
  `night_color`, `water_glint`, `water_roughness`, `water_sky_reflection`.
- Exemple `scenes` : banc headless (S01, S03, sunset), captures PNG et temps GPU médian par passe :
  `cargo run -p tess-lighting --example scenes -- --scene s01 --out captures --set disk_haze=0.5`.

## Limites

- Pas d'ombres portées (relief, nuages) ni d'occlusion ambiante : à venir avec les ombres (P2).
- Couleurs du terrain encore provisoires (A2) ; la neige provisoire sature sous le reflet.
- L'eau est traitée avec la normale de la sphère (pas encore de surface d'eau ni de vagues, T1.6).
