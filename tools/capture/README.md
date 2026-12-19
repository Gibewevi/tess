# tess-capture

Capture d'images du moteur (lib). Propriétaire : A8 Outils.

## Interfaces

- `save_png(path, width, height, rgba8)` : écrit un PNG RGBA8 (vérifie la taille du tampon).
- `readback_rgba8(device, queue, texture, width, height)` : copie bloquante d'une texture `Rgba8*`/`Bgra8*` (usage
  `COPY_SRC` requis) vers un `Vec<u8>` RGBA8 sans padding de ligne ; BGRA est converti en RGBA.
- `bgra_to_rgba_in_place`, `utc_timestamp(unix_s)` (`AAAAMMJJ-HHMMSS`, std seul), `capture_file_name(unix_s, seed)`.

## Limites

- Pas encore de binaire CLI, de capture vidéo ni de comparaison d'images (suites P0/P1).
- Horodatage en UTC (pas de fuseau local sans dépendance supplémentaire).
- Formats 16/32 bits flottants non pris en charge par le readback.
