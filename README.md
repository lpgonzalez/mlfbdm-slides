<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

<p align="center"><img src=".github/logo.png" alt="Logo: pila de diapositivas con MLFBDM sobre el azul de la UC3M" width="128"></p>

# Transparencias de MLFBDM (UC3M)

[![Typst 0.15](https://img.shields.io/badge/Typst-0.15-239DAD?logo=typst&logoColor=white)](https://typst.app)
[![Touying 0.8](https://img.shields.io/badge/Touying-0.8-000E78)](https://touying-typ.github.io)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![PDF/A-2b](https://img.shields.io/badge/PDF%2FA--2b-fonts_embedded-555555)](#decisiones-de-diseño)

[![Código: MIT](https://img.shields.io/badge/code-MIT-yellow)](LICENSES/MIT.txt)
[![Contenido: CC BY-NC-SA 4.0](https://img.shields.io/badge/content-CC_BY--NC--SA_4.0-EF9421?logo=creativecommons&logoColor=white)](LICENSES/CC-BY-NC-SA-4.0.txt)
[![REUSE 3.3](https://img.shields.io/badge/REUSE-3.3_compliant-3EAA00)](https://reuse.software)
[![Contraste WCAG 2.2 AA](https://img.shields.io/badge/contrast-WCAG_2.2_AA-00735A)](https://www.w3.org/TR/WCAG22/#contrast-minimum)

Este repositorio contiene la plantilla y las fuentes de las transparencias de
[*Machine Learning for Business Decision Making*](https://aplicaciones.uc3m.es/cpa/generaFicha?est=351&plan=393&asig=17661&idioma=2)
(MLFBDM), asignatura de cuarto curso del Bachelor in Management and
Technology que imparto en la Universidad Carlos III de Madrid. Nació con una idea sencilla: que todas las
sesiones compartan un mismo estilo, cuidado y coherente con la identidad de
la Universidad, y que mantenerlas cueste poco.

Las diapositivas se escriben en texto plano con [Typst](https://typst.app) y
el paquete de presentaciones [Touying](https://touying-typ.github.io), y se
compilan a PDF. Si eres profesor o profesional y quieres reutilizar la
plantilla en tu asignatura, adelante: está pensada para ello, y la licencia
lo permite siempre que se cite la autoría (ver [Licencia](#licencia)).

El mejor punto de partida es el catálogo,
`build/00-template-catalog/00-template-catalog.pdf`. Recoge todos los tipos
de diapositiva y componentes disponibles, y su código fuente
(`template/catalog/main.typ`) sirve de repertorio de ejemplos para
copiar y adaptar.

## Presentaciones

La asignatura se organiza en seis bloques, definidos en `decks/course.typ`
para que la diapositiva "Where we are" sea la misma en todas las sesiones:

| Bloque | Temas |
|---|---|
| 1. Introduction to machine learning | Tareas, datos y funcionamiento de la asignatura |
| 2. Basic models and evaluation | KNN, evaluación de modelos y árboles de decisión |
| 3. Methodology | Ajuste de hiperparámetros, preprocesado y pipelines |
| 4. Advanced models | SVM, bagging y random forests, boosting |
| 5. Better data | Selección de atributos, PCA y clases desbalanceadas |
| 6. Unsupervised learning | Clustering |

Cada presentación está en `decks/`, con el número de su bloque delante
(`02.1-knn`, `05.2-pca`...).

Los ejemplos de todas las sesiones usan los mismos conjuntos de datos
(`datasets/`), para que cada tema se pueda comparar con los anteriores.

## Instalación

1. **Typst 0.15 o superior.** En Windows: `winget install --id Typst.Typst`.
   Se puede comprobar con `typst --version`.
2. **uv** (recomendado), que instala Python y las librerías por su cuenta:
   `winget install --id astral-sh.uv` en Windows, o
   `curl -LsSf https://astral.sh/uv/install.sh | sh` en Linux y WSL.
   Después, cada orden se lanza con `uv run` (por ejemplo,
   `uv run build.py all`): la primera vez, uv descarga la versión de Python
   de `.python-version` y las librerías de `pyproject.toml`, con las
   versiones exactas de `uv.lock`, en un entorno propio (`.venv/`). Las
   herramientas de revisión van en un grupo aparte:
   `uv run --group dev build.py lint`.

   Sin uv vale cualquier Python 3.12 o superior con pip:
   `python -m pip install -r requirements.txt` (y `requirements-dev.txt`
   para revisar el código). Las versiones están fijadas a propósito, porque
   otra versión puede dibujar un SVG algo distinto o dar otra cifra en una
   transparencia. Todo funciona igual en Windows y en Linux (también en
   WSL).
3. **Fuentes**: no hace falta instalar ninguna. Están en `fonts/` y la
   compilación usa únicamente esas (`--ignore-system-fonts`), de modo que el
   PDF sale idéntico en cualquier ordenador.
4. **Futura Std (opcional)**: es la tipografía corporativa de los títulos,
   pero es comercial y no se incluye en el repositorio. El personal de la
   UC3M puede descargarla de los materiales del Servicio de Comunicación
   Institucional y copiar los ficheros `.otf` en `fonts/futura/`. Sin ella,
   los títulos salen en Source Sans 3 y todo lo demás funciona igual;
   `build.py` avisa de ello al compilar.

La primera compilación descarga los paquetes de Typst que usa la plantilla
(Touying, Fletcher y Tiaoma) desde su repositorio oficial y los guarda en
caché. Las versiones están fijadas en el código, así que una actualización
de un paquete nunca cambiará los PDF por sorpresa.

## Uso

### Generarlo todo

Desde esta carpeta (`slides/`), en PowerShell o en una terminal de Linux:

```
winget install --id astral-sh.uv     # una sola vez; luego, abrir otra terminal
uv run build.py all                  # datos, figuras, presentaciones y cuadernos
```

En Linux y WSL, uv se instala con
`curl -LsSf https://astral.sh/uv/install.sh | sh`; lo demás es igual.

La primera vez, uv descarga Python 3.13 (fijado en `.python-version`) y las
librerías con las versiones exactas de `uv.lock`. Lo guarda todo en un
entorno propio, `.venv/`, que git ignora. Tarda un par de minutos; las
siguientes veces arranca enseguida.

### Dónde queda cada cosa

- `build/NOMBRE/`: las presentaciones, `NOMBRE.pdf` para clase y
  `NOMBRE-handout.pdf` para los alumnos.
- `notebooks/NOMBRE.ipynb`: los cuadernos, junto a su `.py`.
- `datasets/*/*.csv` y `figures/out/*.svg`: los datos y las figuras.

### Variantes

```
uv run build.py deck 02.1-knn                               # una sola presentación
uv run build.py notebooks 05.3-imbalanced-learning --run    # un cuaderno, y lo ejecuta
uv run --group dev build.py lint                            # revisa el código
uv run build.py numbers                                     # recalcula las cifras (unos 3 minutos)
uv run build.py clean                                       # borra lo generado que git ignora
```

- `--run` ejecuta el cuaderno de principio a fin, para comprobar que
  funciona; sin él, solo se genera el `.ipynb`.
- `--group dev` añade las herramientas de revisión (ruff, black, codespell
  y reuse), que no hacen falta para generar el material.

### Limpiar

`uv run build.py clean` borra `build/`, las cachés de Python y lo que
escriben los cuadernos al ejecutarse (el modelo `.joblib`, la app de
ejemplo y su registro). No toca nada que esté en git, ni el entorno
`.venv/`; para borrar también el entorno, basta con borrar esa carpeta.

Los datos, las figuras y los `.ipynb` sí están en git, y una compilación
los reescribe. Si salen distintos del último commit, `clean` lo avisa y
da la orden para volver a la versión guardada:

```
git restore datasets/*/*.csv figures/out notebooks/*.ipynb
```

Las figuras salen idénticas en Windows, macOS y Linux:

- Los scripts no leen la configuración de matplotlib de cada máquina (el
  `matplotlibrc`) y fijan en `figures/uc3m.mplstyle` cómo se mide el texto.
- Cada sistema calcula con sus propias librerías matemáticas, y el mismo
  cálculo puede variar en el sexto decimal. Por eso las coordenadas se
  redondean a centésimas de punto, y una figura que solo se ha movido
  menos de 0,05 puntos conserva su fichero.
- Donde el resultado podía cambiar de verdad (empates entre vecinos de
  KNN, el signo de un componente de PCA, qué puntos son vectores soporte),
  el script lo decide con una regla fija.

Así que, si cambia una figura sin que haya cambiado su script, es que algo
va mal.

### Sin uv

```
python -m pip install -r requirements.txt       # y requirements-dev.txt para lint
python build.py all
```

Las versiones son las mismas que en `pyproject.toml`.

### Todas las órdenes

```
python build.py all                        # datos, figuras, presentaciones y cuadernos
python build.py deck 00-template-catalog   # versión de clase y versión handout
python build.py watch 00-template-catalog  # recompila al guardar
python build.py datasets                   # regenera los conjuntos de datos
python build.py figures                    # regenera las figuras
python build.py check                      # revisa caracteres no deseados
python build.py lint                       # revisa código, erratas y licencias
python build.py notebooks [NOMBRE] [--run] # genera los cuadernos (y los ejecuta)
python build.py notebooks --check          # los regenera y falla si alguno cambia
python build.py numbers                    # recalcula las cifras de las transparencias
python build.py pdfs [NOMBRE ...]          # comprueba los PDF ya compilados
python build.py clean                      # borra lo generado que git ignora
python build.py release 0.2.0              # prepara una versión (ver Versiones)
```

Con uv, cada orden empieza por `uv run` en lugar de `python`.

Cada presentación genera dos PDF en `build/NOMBRE/`:

- `NOMBRE.pdf`: para proyectar en clase, con los pasos de animación
  (`#pause`).
- `NOMBRE-handout.pdf`: para los alumnos. Es la versión "para repartir":
  cada diapositiva aparece una sola vez, en su estado final, sin páginas
  duplicadas por las animaciones.

La orden `check` comprueba que en los ficheros fuente no se hayan colado
rayas largas, semirrayas, flechas ni puntos suspensivos de un solo
carácter. Son caracteres que no se escriben directamente con el teclado y
suelen llegar al copiar y pegar texto de otras fuentes; en las fórmulas se
escriben con la sintaxis de Typst (`$->$`, `$<=$`).

La orden `lint` reúne las comprobaciones del código, y solo avisa: no
cambia ningún fichero.

- *ruff*: errores y estilo del código Python.
- *black*: el formato, a 100 columnas en los scripts y a 88 en los
  cuadernos, que se leen en una celda estrecha. Si falla, `black FICHERO`
  lo arregla (`black -l 88 FICHERO` en un cuaderno).
- *codespell*: erratas en el material en inglés (presentaciones,
  plantilla, scripts y cuadernos).
- *reuse*: que cada fichero declare su autoría y su licencia.
- Los caracteres no deseados, como `check`.

La orden `numbers` recalcula las cifras de las transparencias que salen de
los datos del curso (tasas de acierto, errores, tablas de resultados) y
comprueba que coinciden con lo que dicen las presentaciones. Se explica en
`checks/README.md`.

Para presentar con notas del ponente, conviene abrir `NOMBRE.pdf` con
[pdfpc](https://pdfpc.github.io), un visor de presentaciones PDF con
pantalla de ponente, o con el modo presentación de cualquier lector.

Para empezar una presentación nueva, basta con copiar `template/new-deck/`
como `decks/NN-tema/` y compilarla con `python build.py deck NN-tema`.

Los datos de `config-info` (título, subtítulo, autor e institución)
aparecen en la portada y también en los metadatos del PDF, junto con una
descripción y las palabras clave de la asignatura. Conviene añadir en
`keywords` los temas de cada sesión, porque es lo que usan los buscadores y
los repositorios institucionales para indexar el documento. El handout
lleva "(handout)" en el título, para distinguirlo en la barra del lector.

### Qué llevan los PDF

Typst compila cada presentación en PDF/A-2b, la variante de PDF para
archivo a largo plazo, con todas las fuentes incrustadas. Justo después,
`build.py` le añade al final del fichero, sin reescribir nada de lo
anterior (así sigue siendo PDF/A válido):

- Las propiedades `Course.*`: dirección del repositorio, autor, autor del
  material original, licencia, versión y fecha. Adobe Reader las muestra en
  la pestaña "Personalizado" de las propiedades del documento.
- En el handout, que se abra con el panel de marcadores, que hace de
  índice. La versión de clase no, porque se proyecta.

La fecha de los PDF es la del último commit, no la de la compilación: dos
compilaciones del mismo commit dan el mismo PDF, byte a byte.

`python build.py pdfs` revisa lo que el compilador no dice:

- que solo aparecen las fuentes previstas (Futura Std, Source Sans 3,
  JetBrains Mono y New Computer Modern Math), todas incrustadas. Otra
  fuente significa que alguna se ha sustituido sin avisar;
- que hay marcadores y ninguno tiene huecos;
- las propiedades `Course.*`, el panel del handout y la declaración PDF/A;
- que dos compilaciones del mismo commit dan el mismo PDF.

La release lo ejecuta antes de publicar. La declaración PDF/A dice que el
PDF lo es, pero no lo demuestra; para validarlo de verdad está
[veraPDF](https://verapdf.org).

## Estructura

El repositorio separa la plantilla, que sirve para cualquier asignatura, del
contenido de MLFBDM.

- `template/`: la plantilla.
  - `catalog/`: el catálogo con todos los tipos de diapositiva. Se compila
    como `00-template-catalog`.
  - `new-deck/`: el esqueleto para empezar una presentación.
  - `logos/`: identificadores oficiales de la UC3M en SVG, en azul y en
    blanco.
  - `theme/`: el tema.
    - `uc3m-slides.typ`: tipos de diapositiva (portada, sección, contenido,
      frase destacada y cierre).
    - `components.typ`: cajas de contenido (definición, idea clave, ejemplo,
      error típico y pregunta), bloques de código, tablas de datos, tarjetas
      de demos, hoja de ruta del temario y cifras destacadas.
    - `diagrams.typ`: los diagramas que se repiten a lo largo de la
      asignatura (flujo de aprendizaje supervisado, árboles de decisión,
      validación cruzada y pipelines). Están escritos en código Typst con el
      paquete Fletcher, así que salen en vectorial y se ajustan con un
      parámetro, sin editar ninguna imagen.
    - `tokens.typ`: colores, fuentes, escala tipográfica y espaciados. Es el
      único fichero con valores concretos; el resto del tema solo usa sus
      nombres.
    - `code-theme.tmTheme`: colores del resaltado de código.
- `decks/`: una carpeta por sesión de la asignatura, cada una con su
  `main.typ`, y `course.typ`, con los bloques de la asignatura y el ajuste
  `show-author`: con `false`, las portadas no llevan el nombre del autor
  (que sigue en la diapositiva de cierre).
- `datasets/`: los conjuntos de datos que se usan en toda la asignatura,
  cada uno en su carpeta con su CSV y su README: fuga de clientes de un
  gimnasio (`churn`), alquiler de pisos (`rents`), ambos sintéticos y
  generados con semilla fija por su `generate.py`, y el clásico play tennis
  (`tennis`). `python build.py datasets` los regenera.
- `figures/`: figuras generadas por código.
  - `src/*.py`: un script por figura.
  - `out/*.svg`: el resultado, en SVG, que es lo que incluyen las
    diapositivas.
  - `uc3m.mplstyle`: estilo de Matplotlib coherente con el tema.
- `notebooks/`: los cuadernos de apoyo, uno por tema (ver su README).
- `pyproject.toml`, `uv.lock` y `.python-version`: las librerías de Python
  y sus versiones exactas, para uv; también la configuración de ruff, black
  y codespell. `requirements.txt` y `requirements-dev.txt` repiten las
  versiones para pip.
- `checks/`: la comprobación de las cifras de las transparencias:
  `course.json` con la configuración común, y un JSON y un script por
  presentación (ver su README).
- `assets/people/`: fotos de los profesores para la diapositiva de cierre.
- `references/mlfbdm.bib`: bibliografía común a todas las presentaciones.
- `fonts/`: Source Sans 3 y JetBrains Mono, más Futura Std si se añade a
  mano (ver Instalación).
- `LICENSES/`: textos completos de las licencias.
- `.github/logo.png`: el logo que encabeza este README.
- `build.py`: compilación. `pyproject.toml` recoge la configuración de
  ruff y black para los scripts de Python.

## Decisiones de diseño

### Identidad corporativa

El *Manual de Normas Gráficas* de la UC3M (abril de 2022) regula la marca,
no el formato de las clases. Esto es lo que exige y cómo lo cumple la
plantilla:

| Regla del manual | Aplicación en la plantilla |
|---|---|
| Logotipos sin redibujar, a partir de los ficheros originales | SVG extraídos de los PDF oficiales, solo recortados y con los colores oficiales corporativos permitidos |
| Solo azul corporativo, blanco o negro para los signos | Azul sobre fondos claros, blanco sobre fondos azules |
| Tamaños mínimos: acrónimo 4 mm, nombre en una línea 5 mm, en tres líneas 7 mm | Pie: acrónimo a 12 pt (4,2 mm). Portada: una línea a 15 pt (5,3 mm). Cierre: tres líneas a 42 pt |
| Azul corporativo: PANTONE Reflex Blue | `#000E78`, el valor RGB que define el propio fichero oficial del logotipo |
| Futura para titulares | Títulos en Futura Std |
| Resto de textos no administrativos: tipografía libre, legible y sin estridencias | Cuerpo de texto en Source Sans 3 |

### Legibilidad

- **Contraste.** Todos los colores de texto cumplen el nivel AA de WCAG, las
  pautas de accesibilidad web del W3C, que pide una relación de contraste de
  al menos 4,5 a 1 para texto normal.
- **Fondo claro** en las diapositivas de contenido, como recomienda la
  propia UC3M para sus webs: el texto claro sobre fondo oscuro cansa y se
  lee peor proyectado. El azul a sangre queda para la portada, las
  secciones y el cierre.
- **Colores de datos**: paleta Okabe-Ito, diseñada para distinguirse con los
  tipos más comunes de daltonismo. Además, las clases se diferencian también
  por la forma de los puntos (círculo y triángulo), no solo por el color.
- **Escala tipográfica**: todos los tamaños salen de una escala modular de
  razón 1,25 (una "tercera mayor") alrededor de un cuerpo de 20 pt: 12,8,
  16, 20, 25, 31, 39, 49 y 61 pt. Cada nivel se distingue a simple vista del
  siguiente y no hay tamaños sueltos. Lo más pequeño (etiquetas, pie de
  página, notas y referencias) queda a 12,8 pt.

### Fuentes incrustadas: el PDF se ve igual en cualquier dispositivo

Los PDF se generan en formato **PDF/A-2b**, una norma ISO de archivo a largo
plazo que, entre otras cosas, obliga a incrustar en el propio PDF todas las
fuentes que se usan. Si faltara alguna, Typst no llega a generar el
fichero. Así nadie necesita tener ninguna fuente instalada: el resultado es
el mismo en Windows, macOS, Linux, iOS y Android, y en cualquier lector
(Acrobat, el visor del navegador, la app Archivos de iOS...).

Las fuentes se incrustan como subconjunto (solo los caracteres usados) y con
su tabla Unicode, de modo que el texto se puede buscar y copiar. Las
licencias lo permiten: Source Sans 3 y JetBrains Mono tienen licencia libre
(SIL Open Font License), y Futura Std declara en el propio fichero de fuente
que admite incrustación. Futura es comercial y su licencia la tiene la
Universidad: por eso no está en el repositorio, aunque los PDF compilados
con ella sí la lleven incrustada, que es el uso normal de una fuente con
licencia.

## Guía de estilo del contenido

Estas son las pautas que sigo para que todas las presentaciones mantengan
el mismo criterio. Cada una tiene su porqué, y casi todas se apoyan en la
bibliografía que cita el catálogo.

1. **Una idea por diapositiva.** Si el título necesita una "y", lo normal es
   que sean dos diapositivas.
2. **Como mucho, unas seis viñetas**, de una línea cada una siempre que sea
   posible.
3. **`#alert[...]`, una vez por diapositiva como máximo**, para la idea que
   hay que recordar. La `*negrita*` es para estructurar, no para enfatizar.
4. **Cada caja tiene un significado fijo**, y los alumnos acaban
   reconociéndolo de un vistazo:
   - `#definition` (azul): definición formal.
   - `#keyidea` (morado): idea clave a recordar.
   - `#example` (verde): caso concreto.
   - `#pitfall` (naranja): error típico.
   - `#think` (ocre): pregunta para la clase.
5. **Nada de capturas** de fórmulas, código o diagramas: fórmulas en Typst,
   código como texto (así se puede copiar desde el PDF) y diagramas con
   `template/theme/diagrams.typ` o como figura generada por código.
6. **Las figuras con datos se generan con un script** de `figures/src/`, con
   semilla fija. Así la figura coincide exactamente con lo que se explica y
   se puede regenerar si algo cambia.
7. **Cada fórmula lleva su notación** en la misma diapositiva
   (`#notation`): qué es cada símbolo, para que el handout se entienda sin
   el profesor.
8. **Diseñar cada figura a su tamaño final** en la diapositiva (el área útil
   mide unas 10,5 x 4,4 pulgadas). Si se reduce al incluirla, su texto queda
   ilegible al proyectar, como advierten Rougier et al. (2014) en su regla
   de adaptar la figura al medio.
9. **Los números que aparecen en una diapositiva salen de ejecutar el
   código** sobre los conjuntos de datos de `datasets/`, con semilla fija.
10. **Sin rayas largas ni flechas tecleadas** en el texto; `python build.py
   check` las detecta.
11. **Los nombres propios de los conjuntos de datos van con `#ds[...]`**
   (cursiva verde): *Overfit Gym*, *Gradient Falls*, sus distritos y los
   identificadores de socios y pisos. Así no se confunden con conceptos de
   aprendizaje automático (*Random Forest* es un distrito, no un modelo).
   Sobre fondo oscuro (cabeceras de tabla, diapositivas azules) el verde
   pasa solo a un tono claro de la misma familia (`ds-on-dark`, contraste
   10,3:1 sobre el azul), para que se lea al proyectar. Los nombres
   literales de columnas van como código: `contract`.

## Bibliografía

Todas las presentaciones comparten `references/mlfbdm.bib`, en formato
BibTeX. En el texto se cita con `@clave` y la lista se genera sola en estilo
IEEE, el habitual en la Escuela Politécnica de la UC3M, numerada por orden
de aparición:

```
== References
#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))
```

## Componentes

| Componente | Para qué sirve |
|---|---|
| `#title-slide()` | Portada |
| `= Título` | Diapositiva de sección, numerada automáticamente; el texto que va debajo es su entradilla |
| `== Título` | Diapositiva de contenido |
| `#focus-slide[...]` | Frase destacada, a pantalla completa |
| `#closing-slide(name: ..., email: ..., photo: ...)[...]` | Cierre con los datos de contacto del profesor (foto o iniciales) y el identificador a tres líneas |
| `== References` y `#references(...)` | Bibliografía |
| `#tnote[...]` | Nota sobre el uso de la plantilla, pensada para el catálogo y los borradores, no para los alumnos |
| `#roadmap(items, current: n)` | Temario con el bloque actual señalado ("you are here") |
| `#definition`, `#keyidea`, `#example`, `#pitfall`, `#think` | Cajas de contenido |
| `#notation((símbolo, significado), ...)` | Qué es cada símbolo de una fórmula |
| `#ds[...]` | Nombre propio de un conjunto de datos del curso (cursiva verde) |
| `#data-table(header, rows, target: i)` | Conjunto de datos con la columna objetivo resaltada |
| `#data-table(header, rows, prose: true)` | Tabla centrada con todas las columnas alineadas a la izquierda, para tablas de texto |
| `#unknown` | Celda "?" con el valor que el modelo debe predecir |
| `#code-file("nombre", bloque)` | Bloque de código con nombre de fichero (ver catálogo) |
| `#ml-workflow(highlight: "model")` | Flujo de datos, algoritmo, modelo y predicción |
| `#tree-diagram((test: ..., branches: ...))` | Árbol de decisión |
| `#kfold(k: 5, current: 2)` | Validación cruzada por pliegues |
| `#pipeline-diagram(steps)` | Pipeline de preprocesado |
| `#demo-card(url, title: ...)[...]` | Enlace a una demo interactiva, con código QR |
| `#big-number(valor, etiqueta)` | Cifra destacada |
| `#takeaways(...)` | Conclusiones numeradas |
| `#fig(image(...), caption: ..., credit: ...)` | Figura con pie y crédito |
| `#speaker-note[...]` | Notas del ponente (no aparecen en el handout) |
| `#pause` | Paso de animación |

## Editar la plantilla

- **Cambiar el aspecto** (un color, un tamaño) se hace en
  `template/theme/tokens.typ`. Si se añade un color de texto, conviene
  comprobar que alcanza al menos 4,5:1 de contraste sobre su fondo.
- **Un componente nuevo** va en `components.typ` (o en `diagrams.typ` si es
  un diagrama), con un comentario `///` que explique para qué sirve, y con
  un ejemplo en el catálogo. Lo que no está en el catálogo, en la práctica,
  no existe.
- **Antes de dar algo por bueno**: `python build.py check` y
  `python build.py all`, y una revisión del handout página a página. Para
  los scripts de Python, `ruff check .` y `black --check .`.
- Los comentarios del código están en inglés, como el contenido de las
  diapositivas, para que cualquier profesor de la asignatura pueda trabajar
  con ellos.

## Versiones

Los cambios de cada versión se anotan en [`CHANGELOG.md`](CHANGELOG.md), y
cada versión se publica como *release* en GitHub con los PDF de todas las
presentaciones, de clase y handout, listos para descargar.

Los PDF se compilan en local y no en GitHub, porque Futura no puede estar
en el repositorio público y una versión compilada sin ella no llevaría la
tipografía corporativa. El proceso es:

1. Anotar los cambios en `CHANGELOG.md`, en un apartado con el número de la
   nueva versión, y hacer *commit*.
2. `python build.py release 0.2.0`. Comprueba que no haya cambios sin
   guardar en git y que Futura esté instalada. Después lo revisa todo
   (`lint` y `numbers`), compila las presentaciones y genera y ejecuta los
   cuadernos; si algo falla, se detiene. Deja los PDF, los cuadernos y las
   notas de la versión en `build/release/v0.2.0/`. Tarda unos minutos.
3. Revisar los PDF y, si todo está bien, repetir la orden con `--publish`.
   Crea la etiqueta `v0.2.0`, la sube a GitHub y publica la *release*. Para
   esto hace falta [GitHub CLI](https://cli.github.com) (`winget install
   GitHub.cli` en Windows) con la sesión iniciada (`gh auth login`).

Cada *release* lleva los PDF de todas las presentaciones (de clase y
handout) y los cuadernos (`.ipynb`); el catálogo de la plantilla no se
publica. Los ficheros se llaman siempre igual, sin el número de versión,
para que el enlace a la última versión no cambie nunca:
`https://github.com/lpgonzalez/mlfbdm-slides/releases/latest/download/02.1-knn-handout.pdf`.

## Autoría y cómo citar

- **Autor:** Lisardo Prieto González, que ha escrito las presentaciones,
  los cuadernos, los datos, las figuras y la plantilla.
- **Autor del material original:** Ricardo Aler Mur, coordinador de la
  asignatura. Las presentaciones derivan de sus transparencias originales
  del curso, y así lo dice la cabecera de cada una. La reescritura y los
  cambios posteriores no son suyos (ver Agradecimientos).
- **Colaborador:** Ricardo Aler Mur, que revisa el material y aporta sus
  comentarios.

Si usas o adaptas este material, cita a los dos autores. El fichero
`CITATION.cff` tiene la cita preparada; en GitHub aparece como el botón
"Cite this repository". Por ejemplo:

> Prieto González, L. y Aler Mur, R. *Machine Learning for Business
> Decision Making: course materials and template*. Universidad Carlos III
> de Madrid. https://github.com/lpgonzalez/mlfbdm-slides

La plantilla y el código (licencia MIT) se pueden usar con cualquier fin,
también en otras asignaturas, conservando el aviso de autoría de cada
fichero.

## Licencia

Cada fichero indica su licencia en la cabecera mediante un identificador
SPDX, un código estándar para nombrar licencias. Los ficheros que no admiten
cabecera (fuentes, imágenes, PDF) la tienen declarada en `REUSE.toml`, y los
textos completos están en `LICENSES/`. En resumen:

| Qué | Licencia | Qué permite |
|---|---|---|
| Código: tema, scripts y estilos (`template/theme/`, `build.py`, `figures/src/`...) | MIT | Usarlo y modificarlo con cualquier fin, conservando el aviso de autoría |
| Contenido: diapositivas, cuadernos, datos, figuras, bibliografía y este README | CC BY-NC-SA 4.0 | Compartirlo y adaptarlo citando a los autores, sin fines comerciales y con la misma licencia |
| Source Sans 3 y JetBrains Mono | SIL OFL 1.1 | Libres, de sus respectivos autores |
| Futura Std (no incluida) | Comercial, con licencia de la UC3M | Solo dentro de la Universidad |
| Logotipos de la UC3M | Marca de la UC3M | Uso conforme al Manual de Normas Gráficas |
| Fotos de los profesores | Todos los derechos reservados | Ningún uso sin permiso de cada persona |

**Por qué así.** El código va con MIT para que cualquier compañero pueda
reutilizar la plantilla en su asignatura sin trabas, manteniendo siempre el
crédito. Para el contenido docente he elegido CC BY-NC-SA, que es la
licencia que la propia UC3M usa habitualmente para los materiales de OCW,
MOOC y Aula Global: exige citar a los autores, impide el uso comercial y obliga a
compartir las obras derivadas con la misma licencia.

## Agradecimientos

Mi agradecimiento, en primer lugar, a Ricardo Aler Mur, coordinador de la
asignatura, por las transparencias originales del curso. Fueron el punto de
partida: de ellas salen el contenido mínimo de cada tema y el orden inicial
en que se cuentan. Sobre esa base, el material se ha reestructurado y
ampliado a fondo: conjuntos de datos propios con los que cada cifra se
reproduce ejecutando el código, un tema nuevo (clustering), más
diapositivas de explicación, figuras, notación y referencias, y una
plantilla común para todo. Aun así, todo ello se levanta sobre años de
docencia suya, y es de bien nacido ser agradecido.

Esta plantilla se ha desarrollado con la ayuda de Claude (Opus 5.5), de
Anthropic, como asistente para agilizar y verificar el desarrollo, revisar
la accesibilidad y la coherencia visual, y contrastar las buenas prácticas
aplicadas con la bibliografía. Las decisiones de diseño, la revisión y la
responsabilidad final sobre el contenido son mías.

