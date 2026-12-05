<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Plantilla

Todo lo que no depende del contenido de la asignatura: el tema, los
identificadores de la UC3M, el catálogo de componentes y el esqueleto para
empezar una presentación. Las sesiones de MLFBDM están en `../decks/`.

- `theme/`: el tema de Touying. Una presentación solo necesita
  `#import "/template/theme/uc3m-slides.typ": *`.
- `logos/`: identificadores oficiales de la UC3M en SVG.
- `catalog/`: todos los tipos de diapositiva y componentes, con ejemplos.
  Se compila con `python build.py deck 00-template-catalog`.
- `new-deck/`: el punto de partida de una presentación nueva. Se copia a
  `../decks/NN-tema/` y se compila con `python build.py deck NN-tema`.

Las fuentes (`../fonts/`) y `../build.py` son comunes a la plantilla y a las
sesiones, y por eso están fuera de esta carpeta.
