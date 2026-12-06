# fase 3, paso 4.1: vectores de escena de la particion v2

generado por `python resultados/v2/vectores_v2.py`. solo entrenamiento, validacion y calibracion; las dos pruebas no se procesaron.

- misma construccion que `escena_v2.py` (que no se modifico): `vector_escena.VectorEscena`, detecciones a confianza 0.25, edad minima 1.0 s, trayectoria larga de al menos 10 fotogramas, tramos de menos de 10 fotogramas descartados, ventanas de 300 con paso 150.
- descriptores leidos de `runs_fuego/descriptores_v3` (videos de la particion actual) y `datos_ampliacion/descriptores_v3` (videos nuevos), segun la columna `carpeta_descriptores` de `resultados/v2/particion/particion.csv`.
- normalizacion (recorte en los percentiles 1 y 99 y estandarizacion) ajustada solo con el entrenamiento nuevo: 265276 fotogramas de 776 videos (309 de la particion actual y 467 nuevos).
- tramos descartados por cortos: 27.
- tiempo: 0.2 min.

| conjunto | videos | secuencias | fotogramas | dentro del tramo util | controlado | incipiente | incontrolado | sin trayectoria | con tau por cambio | ventanas |
|---|---|---|---|---|---|---|---|---|---|---|
| entrenamiento | 776 | 947 | 265276 | 259615 | 93501 | 27778 | 138336 | 57017 | 45211 | 1842 |
| validacion | 74 | 110 | 30301 | 29732 | 12492 | 3041 | 14199 | 6496 | 5634 | 208 |
| calibracion | 71 | 82 | 48375 | 47663 | 11833 | 10565 | 25265 | 7092 | 20991 | 311 |

