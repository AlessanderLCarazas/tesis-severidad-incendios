# impacto de la fuga en la prueba del cap. 5 (salidas congeladas, sin reentrenar)

generado por `python resultados/fuga/fuga.py metricas`. prueba limpia: la prueba sin los videos de prueba con un par confirmado o dudoso en entrenamiento o validacion (`prueba_excluidos.csv`). misma decision (umbral 0.5, histeresis 2 s, alerta conformal alfa 0.1), mismos umbrales, mismas semillas y el mismo bootstrap de videos (1000 remuestreos, semilla 42) que `evaluacion_cap5.py`. la prueba completa reproduce `resultados/prueba/metricas.json` (control en la salida del script).

videos excluidos: 16.

| referencia | videos de fuego (completa / limpia / excluidos) | con referencia completa de cambios (completa / limpia / excluidos) |
|---|---|---|
| ia | 70 / 54 / 16 | 70 / 54 / 16 |
| humano | 69 / 53 / 16 | 29 / 25 / 4 |

## nivel por segundo, referencia de la ia

| modelo | f1 macro completa [ic 95 %] | f1 macro limpia [ic 95 %] | diferencia | f1 en los excluidos | kappa completa | kappa limpia | map 0.5 completa | map 0.5 limpia |
|---|---|---|---|---|---|---|---|---|
| cfc | 0.458 [0.396, 0.519] | 0.431 [0.360, 0.486] | -0.027 | 0.585 | 0.331 | 0.285 | 0.229 | 0.169 |
| gru | 0.526 [0.442, 0.606] | 0.513 [0.420, 0.597] | -0.013 | 0.571 | 0.384 | 0.351 | 0.308 | 0.258 |
| lstm | 0.462 [0.393, 0.528] | 0.435 [0.358, 0.502] | -0.026 | 0.573 | 0.334 | 0.291 | 0.261 | 0.205 |
| mamba | 0.526 [0.451, 0.598] | 0.503 [0.410, 0.581] | -0.023 | 0.640 | 0.399 | 0.357 | 0.267 | 0.205 |
| gradient boosting | 0.442 [0.368, 0.525] | 0.436 [0.352, 0.533] | -0.007 | 0.440 | 0.292 | 0.260 | 0.204 | 0.187 |
| regresion logistica | 0.491 [0.407, 0.570] | 0.473 [0.374, 0.561] | -0.017 | 0.553 | 0.311 | 0.268 | 0.204 | 0.140 |
| regla sin aprendizaje | 0.434 [0.331, 0.514] | 0.436 [0.323, 0.525] | +0.002 | 0.419 | 0.291 | 0.285 | 0.165 | 0.156 |
| clase mayoritaria | 0.180 [0.135, 0.219] | 0.177 [0.122, 0.216] | -0.004 | 0.204 | 0.000 | 0.000 | 0.091 | 0.091 |

## nivel por segundo, referencia humana

| modelo | f1 macro completa [ic 95 %] | f1 macro limpia [ic 95 %] | diferencia | f1 en los excluidos | kappa completa | kappa limpia | map 0.5 completa | map 0.5 limpia |
|---|---|---|---|---|---|---|---|---|
| cfc | 0.459 [0.400, 0.516] | 0.448 [0.381, 0.504] | -0.011 | 0.501 | 0.346 | 0.328 | 0.108 | 0.117 |
| gru | 0.503 [0.419, 0.585] | 0.508 [0.419, 0.601] | +0.005 | 0.430 | 0.364 | 0.368 | 0.142 | 0.108 |
| lstm | 0.466 [0.398, 0.537] | 0.454 [0.372, 0.523] | -0.012 | 0.512 | 0.353 | 0.340 | 0.121 | 0.123 |
| mamba | 0.540 [0.463, 0.609] | 0.543 [0.459, 0.623] | +0.003 | 0.475 | 0.399 | 0.400 | 0.137 | 0.094 |
| gradient boosting | 0.451 [0.362, 0.531] | 0.448 [0.341, 0.539] | -0.003 | 0.444 | 0.320 | 0.307 | 0.125 | 0.123 |
| regresion logistica | 0.527 [0.433, 0.604] | 0.523 [0.413, 0.609] | -0.004 | 0.518 | 0.365 | 0.341 | 0.069 | 0.069 |
| regla sin aprendizaje | 0.312 [0.236, 0.384] | 0.309 [0.215, 0.392] | -0.003 | 0.309 | 0.175 | 0.163 | 0.028 | 0.034 |
| clase mayoritaria | 0.100 [0.064, 0.138] | 0.090 [0.050, 0.131] | -0.010 | 0.159 | 0.000 | 0.000 | 0.006 | 0.008 |

## alerta (alfa 0.1)

| modelo | falsas alarmas sin fuego completa / limpia | controlados ia completa / limpia | controlados humana completa / limpia | ewt ia completa / limpia (s) | ewt humana completa / limpia (s) |
|---|---|---|---|---|---|
| cfc | 0.000 / 0.000 | 0.213 / 0.222 | 0.193 / 0.200 | +0.2 / -6.4 | +25.5 / +28.9 |
| gru | 0.000 / 0.000 | 0.180 / 0.193 | 0.152 / 0.160 | -8.3 / -15.3 | +17.1 / +20.9 |
| lstm | 0.000 / 0.000 | 0.227 / 0.252 | 0.221 / 0.232 | +1.9 / -1.6 | +26.7 / +29.0 |
| mamba | 0.000 / 0.000 | 0.067 / 0.074 | 0.076 / 0.080 | -3.0 / -5.7 | +26.3 / +29.0 |
| gradient boosting | 0.031 / 0.031 | 0.267 / 0.296 | 0.207 / 0.240 | +3.8 / +2.3 | +26.6 / +32.7 |
| regresion logistica | 0.000 / 0.000 | 0.100 / 0.111 | 0.069 / 0.080 | -10.5 / -17.5 | +13.2 / +19.9 |
| regla sin aprendizaje | 0.031 / 0.031 | 0.100 / 0.111 | 0.069 / 0.080 | -22.6 / -22.6 | +11.6 / +11.6 |

videos por grupo de la alerta: sin fuego 32 / 32; controlados ia 30 / 27; controlados humana 29 / 25; con cambio a incontrolado ia 21 / 19; humana 16 / 15.
