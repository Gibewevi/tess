# tess-core

Fondations indépendantes du rendu : horloge, configuration, logs, rapports de plantage et hash déterministe.
Propriétaire : A1 Core/RHI.

## Interfaces

- `Clock` expose un temps monotone et un compteur de frame.
- `load_config` et `write_config` lisent/écrivent RON ou TOML ; `init_logging` initialise tracing.
- `Pcg32`, `pcg32` et `xxhash64` fournissent les fonctions déterministes v0.
- `install_crash_handler()` écrit les paniques dans `crash/panic-<timestamp Unix ns>.txt` sans dépendance externe.

## Limites

- Les rapports de plantage sont écrits dans le répertoire de travail courant ; une erreur disque ne remplace pas la
  panique d'origine.
- La boucle applicative et la journalisation persistante restent à ajouter.
