<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Comprobación de las cifras de las transparencias

Las transparencias muestran cifras que salen de los datos del curso:
tasas de acierto, errores en euros, tablas de resultados. Esta carpeta
permite recalcularlas y comprobar que siguen siendo las mismas.

```
python build.py numbers                  # todos los temas
python build.py numbers 03.2-preprocessing
```

## Ficheros

- `course.json`: la configuración común. Semilla, particiones, columnas de
  cada dataset y cómo se construyen los datos derivados (la versión rara
  de Overfit Gym, con el orden de sus filas; las columnas de ruido). Los
  cuadernos usan los mismos valores, escritos en su código.
- `_common.py`: lee `course.json` y carga los datos tal como dice.
- `NOMBRE.json`, uno por presentación (`decks/NOMBRE/`): cada cifra, tal
  como aparece (`shown`), cómo se escribe a partir del valor calculado
  (`format`, un formato de Python), cómo se obtiene (`how`) y, si la
  transparencia la escribe de otra manera, el texto que hay que buscar
  (`in_deck`).
- `NOMBRE.py`: la función `compute()`, que recalcula esas cifras.
- `run.py`: compara.

## Qué comprueba

Para cada cifra, dos cosas:

1. Que el valor calculado, escrito con su formato, es exactamente el del
   JSON. Falla si cambian los datos o una librería (`CHANGED`).
2. Que ese texto aparece en la presentación. Falla si alguien edita la
   transparencia a mano (`NOT FOUND`).

Si algo falla, termina con error, para que sirva en integración continua.

## Al cambiar una cifra

Si el cambio es correcto (datos nuevos, una versión nueva de scikit-learn),
se actualizan a la vez la transparencia, su guion, el JSON y, si la
muestra, el cuaderno del tema.

## Temas cubiertos

02.1, 02.2, 02.3, 03.1, 03.2, 05.1 y 05.3: los que tienen cuaderno. El 05.3
tarda unos dos minutos; el resto, segundos.
