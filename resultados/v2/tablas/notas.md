# notas de las tablas antes y despues

generado por `python resultados/v2/tablas_antes_despues.py`. solo lee archivos de resultados que ya existen: `resultados/v2/prueba/metricas.json`, `resultados/fuga/metricas_prueba_limpia.json`, `resultados/v2/particion/particion.csv`, `resultados/particion/particion.csv`, `metadatos_videos.csv`, `resultados/v2/tesis/holm_ia.json`.

## tabla 1. datos (antes = cap. 5, despues = fase 3)

* antes = cap. 5, despues = fase 3
* % = porcentaje de los 1711 videos con fuego de detectiumfire (metadatos_videos.csv), con 1 decimal; solo en las filas de videos con fuego
* para entrenar, cap. 5: entrenamiento (215)
* para entrenar, fase 3: entrenamiento (484) + validacion (47), porque el modelo final usa los dos
* entrenamiento de la fase 3: 187 del cap. 5 + 297 nuevos; 28 del cap. 5 salieron por fuga
* etiquetados: videos con fuego de la particion con etiqueta de la ia; antes 389 = 377 usados + 12 fuera (6 descartados por la ia); despues 789 = 744 usados + 28 excluidos por fuga + 17 fuera (11 descartados por la ia)
* prueba con fuego, fase 3: anterior sin fuga (54) + nueva (98)
* con fuga: el video de prueba comparte grupo de escena o evento con entrenamiento o validacion
* prueba, cap. 5: prueba anterior completa (70 con fuego + 32 sin fuego)
* prueba, fase 3: anterior sin fuga (54 con fuego + 32 sin fuego) + nueva (98 con fuego + 40 sin fuego)

## tabla 2. prueba anterior sin fuga, etiquetas de la ia: f1 y kappa

* f1 = f1 macro de 3 niveles; antes = cap. 5, despues = fase 3
* f1 binario = f1 macro de 2 clases, controlado contra propagacion (incipiente + incontrolado); f1 propagacion = f1 de la clase propagacion en esa matriz
* por segundo, en 54 videos con fuego con etiquetas de la ia
* media de 5 semillas
* antes de f1 y kappa: metricas_prueba_limpia.json (igual al cap. 5 de metricas.json); antes de f1 binario y f1 propagacion: cap. 5 de metricas.json (salidas congeladas del cap. 5 en la prueba sin fuga)
* diferencias significativas con holm sobre la familia de la ia (16 comparaciones, resultados/v2/tesis/holm_ia.json): 0 de 16 en esta tabla

## tabla 3. prueba anterior sin fuga, etiquetas de la ia

* antes = cap. 5, despues = fase 3
* falsas alarmas sin fuego: porcentaje de los 32 videos sin fuego con alguna alerta, con 1 decimal
* falsas alarmas en controlados: porcentaje de los 27 videos controlados con alguna alerta, con 1 decimal
* error tau: mediana del error absoluto del tiempo al peligro, en segundos (19 videos)
* alerta con alfa 0.1
* media de 5 semillas
* en esta tabla, menos es mejor

## tabla 4. prueba nueva, etiquetas de la ia (fase 3)

* f1 = f1 macro de 3 niveles; f1 binario = f1 macro de 2 clases, controlado contra propagacion (incipiente + incontrolado); f1 propagacion = f1 de la clase propagacion en esa matriz
* falsas alarmas sin fuego: porcentaje de los 40 videos sin fuego con alguna alerta, con 1 decimal
* 138 videos: 98 con fuego (etiquetas de la ia) y 40 sin fuego
* alerta con alfa 0.1
* media de 5 semillas
* cfc: falsas alarmas sin fuego por semilla: 0, 0, 0, 3, 0 de 40
* solo despues: el cap. 5 no se evaluo en la prueba nueva

## controles

* controles ok: fuga del cap. 5 = los 16 excluidos de metricas_prueba_limpia.json; videos de las dos pruebas iguales a metricas.json; cap. 5 igual en metricas.json y metricas_prueba_limpia.json; holm_ia.json calculado con este metricas.json y con los mismos valores de la tabla 2
