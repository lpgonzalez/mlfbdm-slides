<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Registro de cambios

Aquí se recogen los cambios relevantes de cada versión. El formato sigue
[Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y la numeración,
[Semantic Versioning](https://semver.org/lang/es/). Las versiones 0.x
están pendientes de validación; la 1.0.0 será la primera versión validada.

Cada versión publicada incluye los PDF de todas las presentaciones, en
versión de clase y en handout, y desde la 1.0.0 también los cuadernos.

## [Sin publicar]

## [1.0.0] - 2026-12-12

Primera versión validada y primera pública: las trece presentaciones del
curso rehechas con los datos de Overfit Gym y Gradient Falls, ocho
cuadernos de apoyo para Colab y la plantilla de Typst. Cada release lleva
los PDF (de clase y handout) y los cuadernos; los datos se cargan desde el
propio repositorio.

### Añadido

- Retoque de cada PDF después de compilarlo: propiedades `Course.*` (autor,
  autor del material original, licencia, versión, fecha y repositorio) y,
  en el handout, apertura con el panel de marcadores. Se añaden al final
  del fichero, sin romper el PDF/A-2b.
- La fecha de los PDF es la del último commit: dos compilaciones del mismo
  commit dan el mismo PDF, byte a byte.
- `build.py pdfs` comprueba los PDF compilados (fuentes, marcadores,
  propiedades, declaración PDF/A y reproducibilidad), y la release lo
  ejecuta antes de publicar.
- Autoría aclarada antes de abrir el repositorio: Ricardo Aler Mur figura
  como autor del material original del que derivan las presentaciones (en
  la cabecera de cada una) y como colaborador. Nuevo `CITATION.cff` con la
  cita de los dos autores, y sección "Autoría y cómo citar" en el README.
- Entorno con uv: `pyproject.toml` declara las dependencias (y un grupo
  `dev` con las herramientas de revisión), `uv.lock` fija sus versiones
  exactas y `.python-version`, la de Python. `uv run build.py ...` lo
  instala todo la primera vez. Los `requirements*.txt` siguen para pip.
- `build.py all` genera también los cuadernos.
- `build.py clean` borra `build/`, las cachés y lo que escriben los
  cuadernos al ejecutarse, y avisa si los ficheros generados que están en
  git difieren del último commit.
- `python build.py lint`: ruff, black (100 columnas; 88 en los cuadernos),
  codespell sobre el material en inglés, reuse y los caracteres no
  deseados. Solo avisa. Herramientas fijadas en `requirements-dev.txt`.
- Las *releases* lo revisan todo antes (`lint`, `numbers` y los cuadernos
  ejecutados), publican también los cuadernos y dejan fuera el catálogo de
  la plantilla.
- Textos de las licencias CC BY-SA 2.0 y 3.0 (fotos de iris) en
  `LICENSES/`.
- Comprobación de las cifras de las transparencias (`checks/` y
  `python build.py numbers`): `course.json` recoge la configuración común
  (semilla, particiones, columnas y cómo se construyen los datos
  derivados), y cada presentación con cuaderno tiene un JSON con sus
  cifras y un script que las recalcula. Comprueba que el cálculo da lo que
  dice el JSON y que el JSON dice lo que pone la transparencia. Cubre 241
  cifras de 02.1, 02.2, 02.3, 03.1, 03.2, 05.1 y 05.3.
- Cuadernos de apoyo (`notebooks/`), uno por tema, con el mismo número y
  título que sus transparencias. Primero, el 02.1 (KNN): iris para empezar,
  análisis exploratorio de Overfit Gym, KNN, escalado, elección de k con el
  modelo trivial como referencia, regresión con Gradient Falls y ejercicios
  guiados. Se escriben como `.py` (jupytext) y `build.py notebooks` genera
  el `.ipynb` con todo incrustado (cabecera, imágenes y etiquetas de los
  recuadros), probado en Colab, VS Code y JupyterLab.
- Cuaderno 02.2 (evaluación): por qué no medir sobre los datos de
  entrenamiento, train/test con su intervalo de confianza, validación
  cruzada a mano y con `cross_val_score`, estratificación, grupos, modelo
  trivial, errores en regresión y curva de aprendizaje, con diez gráficas
  y ejercicios guiados. Las gráficas de los cuadernos usan los colores de
  las transparencias, y el código y los ficheros de soporte llevan
  comentarios completos.
- Cuaderno 02.3 (árboles): play tennis a mano con entropía y ganancia de
  información, el mismo problema con scikit-learn (y por qué sale otro
  árbol), Overfit Gym con sus regiones e importancias, la profundidad que
  memoriza, árboles de regresión en Gradient Falls, un árbol de modelos a
  mano y la comparación con KNN. Los árboles dibujados usan los colores
  del curso.
- Cuaderno 03.1 (sobreajuste y ajuste de hiperparámetros): polinomios y
  curva de complejidad, tres particiones (y cómo cambia el ganador con la
  partición), validación cruzada interna a mano y con `GridSearchCV`,
  validación cruzada anidada frente al atajo optimista, y búsqueda en
  rejilla, aleatoria y bayesiana con Optuna, comparadas con diez
  repeticiones. Optuna se instala en la inicialización del cuaderno.
- Cuaderno 03.2 (preprocesado y pipelines): escalado con valores
  extremos, valores que faltan (borrar, imputar y la imputación
  multivariante en Gradient Falls), las codificaciones de categorías
  comparadas, la fuga de información, `ColumnTransformer`, el ajuste del
  pipeline entero y el modelo guardado, con tres ejercicios guiados.
- Cuaderno extra 03.2 (`03.2-extra-model-interfaces`): el modelo de
  Overfit Gym detrás de una aplicación, con Streamlit, Gradio e
  ipywidgets. Los controles se construyen desde un JSON sacado de los
  datos y del pipeline.
- Mapa del flujo de trabajo completo al final de la 03.2 (`course-workflow`
  en `decks/course.typ`): la búsqueda de hiperparámetros envuelve el
  pipeline entero y la evaluación externa envuelve la búsqueda. El
  cuaderno 03.2 lo muestra como imagen y como receta de código.
- Cuaderno 05.1 (selección de atributos): por qué molestan las columnas
  inútiles y la maldición de la dimensionalidad, filtros (F e información
  mutua, a mano y con scikit-learn), el número de atributos como
  hiperparámetro del pipeline, redundancia e interacción, y selección
  hacia delante a mano y con `SequentialFeatureSelector`, con estimación
  anidada.
- Cuaderno 05.3 (clases desequilibradas): la versión rara de Overfit
  Gym, por qué engaña la tasa de acierto, matriz de confusión y tasas por
  clase calculadas a mano, el umbral y su barrido, ROC y AUC (comprobada
  por parejas), precisión-recall, el ajuste del umbral, pesos de clase,
  remuestreo y SMOTE dibujado, `SMOTENC`, la fuga al remuestrear antes de
  partir, la tabla de estrategias y la receta en código.
- Presentación 06, clustering, tema nuevo: aprender sin variable
  objetivo, k-means paso a paso, elegir k (codo y silueta), leer e
  interpretar los grupos, sus límites, clustering jerárquico y DBSCAN.
  Con nueve figuras y seis referencias.
- Conjunto de datos `habits` (Overfit Gym app): 600 socios con 6 hábitos,
  cuatro segmentos escondidos y diez socios raros, para el clustering.
- Componente `#ds[...]` para los nombres propios de los conjuntos de datos
  (cursiva verde), aplicado a todas las presentaciones y a los títulos de
  las figuras, para que no se confundan con conceptos.
- Presentación 03.1, sobreajuste y ajuste de hiperparámetros: partición
  de validación, validación cruzada anidada, búsqueda en rejilla,
  aleatoria y bayesiana (con Optuna), con cuatro figuras nuevas.
- Presentación 03.2, preprocesado y pipelines: escalado robusto, valores
  ausentes e imputación multivariante, codificación de atributos
  categóricos (también cíclicos), fuga de información y pipelines con
  `ColumnTransformer`, con dos figuras nuevas.
- Presentación 04.1, máquinas de vectores de soporte: margen máximo,
  margen blando, kernels (con el truco del kernel dibujado), ajuste de C y
  gamma, SVM con Overfit Gym y SVR con Gradient Falls, con once figuras
  nuevas.
- Presentación 04.2, bagging y random forests: bootstrap y voto,
  instancias fuera de la bolsa, random forests, importancia por impureza y
  por permutación, y extra-trees, con cuatro figuras nuevas.
- Presentación 04.3, boosting: AdaBoost con un ejemplo a mano, gradient
  boosting como ajuste de residuos, tasa de aprendizaje y número de
  árboles, XGBoost (con parada temprana), LightGBM y CatBoost probados con
  los datos del curso, y comparación final del bloque 4, con cinco figuras
  nuevas.
- `#ds` también lleva contorno blanco en las cabeceras de las tablas.
- Las letras griegas llevan su nombre en inglés la primera vez que
  aparecen en cada presentación.
- En las diapositivas azules, `#ds` va en negrita con un contorno blanco
  fino, para que el verde destaque.
- Presentación 02.3, árboles de decisión, con el árbol de play tennis
  construido a mano (entropías y umbrales comprobados con los datos),
  árboles de regresión con Gradient Falls, la interacción de Overfit Gym y
  tres figuras nuevas.
- Presentación 02.2, evaluación de modelos (train/test, validación
  cruzada, estratificación, medidas de clasificación y regresión, modelos
  triviales, cómo elegir el reparto train/test para un problema, grupos y
  series temporales), ahora antes de los árboles, con cinco figuras nuevas.
- Componente `#notation(...)` en la plantilla, para explicar junto a cada
  fórmula qué es cada símbolo; con ejemplo en el catálogo.
- Presentación 02.1, conceptos básicos y KNN, en clasificación y en
  regresión, con los datos de Overfit Gym y Gradient Falls, otras
  distancias además de la euclídea (también entre palabras) y seis figuras
  nuevas generadas con Python.
- Conjuntos de datos para toda la asignatura en `datasets/`: fuga de
  clientes de Overfit Gym (clasificación) y alquiler de pisos en Gradient
  Falls (regresión), sintéticos y reproducibles con semilla 42, y play
  tennis para construir un árbol a mano. Nuevo comando
  `python build.py datasets`, que también ejecutan `all` y `release`.
- Presentación 01, introducción a la asignatura, con tres figuras nuevas
  generadas con Python (las tres tareas del curso, un ejemplo de
  clasificación y otro de regresión).
- `decks/course.typ`, con los bloques del curso en el nuevo orden, para que
  la diapositiva "Where we are" sea la misma en todas las presentaciones.
  Incluye `show-author`: con `false`, la portada (y los metadatos del PDF)
  no lleva el nombre del autor, que sigue en la diapositiva de cierre.
- Presentaciones de los temas 5.1 (feature selection), 5.2 (permutation
  importance y PCA) y 5.3 (imbalanced learning), con cinco figuras nuevas
  generadas con Python.

### Cambiado

- Cuadernos más legibles: código formateado a 88 columnas con los
  comentarios largos en su propia línea, cada título en su celda y una
  línea horizontal antes de cada sección.
- 02.2: la transparencia de filas agrupadas se desbordaba a una segunda
  página; textos acortados.
- 05.3: cifras de la versión rara recalculadas con una construcción
  reproducible (las 40 bajas con semilla 42, filtrando la tabla en su
  orden): particiones sin estratificar, AUC y recall de la lista, SMOTE y
  `SMOTENC`, la tabla de resultados (el umbral ajustado gana en los tres
  modelos) y el rango de AUC.
- 05.1: el experimento de las 50 columnas de ruido da 78,9% y 81,3% (decía
  78,2% y 82,8%, que no se podían reproducir), en la transparencia.
- 03.2: codificación entera alfabética 178 € (decía 179 €) y distancia con
  one-hot 168 € (decía 162 €), ahora con un único preprocesado. El código
  de las transparencias pasa a los pipelines solo los atributos.
- La media de k = 5 en la validación cruzada interna de la 03.1 es 78,7%
  (decía 78,8%, calculado con valores ya redondeados).
- Los cuadernos se generan siempre iguales (identificadores de celda
  fijos) y sus ejes de porcentaje usan pasos redondos.
- El ejemplo de filas agrupadas de la 02.2 usa Overfit Gym con un registro
  por socio y mes, en lugar de pacientes de un hospital.
- Portadas sin fecha, para que las presentaciones no envejezcan: autor,
  departamento y universidad (`cover-institution` en `decks/course.typ`),
  con una jerarquía tipográfica clara: el autor en seminegrita a 14,4 pt
  y el departamento y la universidad a 12,8 pt.
  La versión de cada una queda en este registro y en la historia de git.
- Los nombres de los conjuntos de datos sobre fondo oscuro pasan a un
  verde claro sin contorno (`ds-on-dark`, contraste 10,3:1, nivel AAA).
- La 03.2 explica los tres escaladores en una tabla (rango, negativos,
  atípicos) antes del detalle del escalado robusto.
- Retoques visuales: leyenda de la figura de clasificación de la 01, línea
  naranja más gruesa en la figura del promedio de la 04.2, letras de
  "bagging" en naranja y números de los diagramas de la 03.1 y la 03.2 en
  el color de su caja.
- Repaso de todo el temario: la 01 gana página de enlace y lecturas
  recomendadas; la 02.1 y la 02.3, página de referencias con sus fuentes;
  las páginas de enlace dicen todas "Next: ... (topic NN.N)"; las
  referencias a temas posteriores señalan el tema exacto; y se explican
  en la propia transparencia términos que se daban por sabidos
  (desviación típica, intervalo de confianza, logaritmo, regresión
  logística, entre otros). Los números de los temas 02.x se han vuelto
  a calcular: corregidos los recuentos de dos hojas del árbol de
  regresión de la 02.3 (141 y 213 pisos).
- Los socios de Overfit Gym que se dan de baja son ahora "cancels" (y
  "cancellations") en todas las presentaciones y figuras, en lugar de
  "leaves", que se confundía con las hojas de los árboles.
- Las referencias a otros temas dicen siempre "topic" (por ejemplo,
  "topic 03.2") en lugar del número solo.
- Presentación 05.3, aprendizaje con clases desequilibradas, rehecha con
  los datos del curso: Overfit Gym y una versión rara con 40 bajas. Añade
  la curva ROC y el AUC, la elección del umbral, una tabla de estrategias
  con tres modelos y su lectura, cierre y referencias. Las figuras
  del umbral y del remuestreo pasan a `imb_figs.py`.
- Presentación 05.2, importancia por permutación y PCA, rehecha con los
  datos del curso: la importancia queda como repaso aplicado a la
  selección, y la PCA se explica con tamaño y habitaciones de Gradient
  Falls, la varianza del gimnasio, un pipeline ajustado y la prueba con
  ruido. Tres figuras nuevas, cierre y una referencia nueva.
- Presentación 05.1, selección de atributos, rehecha con Overfit Gym:
  puntuaciones del filtro, prueba con columnas de ruido, redundancia entre
  contrato y cuota, y selección hacia delante con números reales (el
  ejemplo anterior del tenis tenía porcentajes inventados). Con notación,
  cierre y dos referencias nuevas.
- Las tablas (`#data-table`) salen centradas, y con `prose: true` alinean
  todas las columnas a la izquierda, para tablas de texto.
- `build.py` también encuentra Futura en `fonts/futura/` de la carpeta
  superior (ver `fonts/futura/README.txt`).
- La plantilla (tema, logos de la UC3M, catálogo y esqueleto) pasa a
  `template/`, separada de las sesiones de la asignatura, que siguen en
  `decks/`. Las presentaciones importan ahora
  `/template/theme/uc3m-slides.typ`. El catálogo se sigue compilando como
  `00-template-catalog`.

### Corregido

- 05.1: la selección hacia delante (transparencia, cuaderno y cifras)
  se hace con regresión logística en lugar de KNN. Con KNN, los muchos
  socios a la misma distancia hacían que la tabla cambiara de un sistema a
  otro. El máximo queda en 6 de 9 atributos (83,8 %); la versión anidada
  del cuaderno da 82,8 %.
- Los marcadores del PDF perdían los nombres de los datasets ("A dataset:
  the members of", sin "Overfit Gym"). `#ds` sigue cambiando de color
  según el fondo, pero ahora deja su texto en el marcador.
- Las figuras salían ligeramente distintas en cada sistema operativo.
  Ahora parten de los valores de fábrica de matplotlib, fijan cómo se mide
  el texto, redondean las coordenadas a centésimas de punto y conservan el
  fichero si la figura solo se ha movido un error de redondeo.
- Tres figuras dependían de detalles del cálculo de cada sistema y ahora
  siguen una regla fija: los empates de la KNN de alquileres (02.1), el
  signo de los componentes de la PCA de los pisos (05.2, la flecha de PC2
  apunta ahora hacia "más habitaciones") y los vectores soporte de la SVR
  (04.1), que ahora se toman del modelo y son 10, contando los del borde
  del tubo.
- pypdf pasa a las dependencias normales, porque el retoque de los PDF lo
  usa en cada compilación. reuse se instala con `charset-normalizer`, que
  necesita en Windows para leer los ficheros.
- `build.py notebooks --check` regenera los cuadernos y falla si alguno
  cambia.

## [0.1.0] - 2026-11-26

Primera versión completa de la plantilla, pendiente de validación.

### Añadido

- Tema de Typst + Touying con la identidad corporativa de la UC3M: portada,
  diapositivas de sección, contenido, frase destacada y cierre con foto y
  correo del profesor.
- Cajas de contenido (definición, idea clave, ejemplo, error típico y
  pregunta para la clase), tablas de datos, bloques de código, tarjetas de
  demo con código QR, cifras clave y diagramas hechos con Fletcher.
- Catálogo con todos los tipos de diapositiva (`00-template-catalog`) y
  esqueleto para empezar presentaciones nuevas (`_new-deck`).
- Figuras generadas con Python a partir de scripts reproducibles: semilla
  fija, fuentes del propio repositorio y versiones de librerías fijadas en
  `requirements.txt`.
- Bibliografía en formato IEEE.
- `build.py` para compilar la versión de clase y el handout en PDF/A-2b,
  regenerar las figuras, revisar caracteres no deseados y preparar releases.
- Metadatos del PDF: título, autor, descripción y palabras clave.
- Licencias MIT (código) y CC BY-NC-SA 4.0 (contenido), conforme a REUSE 3.3.

[Sin publicar]: https://github.com/lpgonzalez/mlfbdm-slides/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/lpgonzalez/mlfbdm-slides/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/lpgonzalez/mlfbdm-slides/releases/tag/v0.1.0
