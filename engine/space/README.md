# tess-space

Rôle : modèle de données Galaxie → Système → Corps, sans rendu (cahier §6.7). Propriétaire : A7.

## Interfaces
- `Galaxy`, `StarSystem`, `CelestialBody { id, parent: Option<BodyId>, orbit }` (prévu pour les lunes).
- `Orbit::{Fixed, Circular}` et `position_at(t)` ; `CelestialBody::position_at(t, bodies)` compose la chaîne des parents.

## Limites
- Orbites circulaires dans le plan XZ uniquement (pas de Kepler excentrique ni d'inclinaison).
- Recherche du parent linéaire dans la liste : suffisant pour les tests, pas pour de gros catalogues.
- Aucun éclairage secondaire ni étoiles : à venir (fond étoilé en P6).
