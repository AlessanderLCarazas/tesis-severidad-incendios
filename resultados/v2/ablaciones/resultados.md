# ablaciones con los modelos de la fase 3 (cuadro 5.6)

fecha: 2026-12-06. generado con `python resultados/v2/ablaciones_v2.py todo` (o `evaluar`).

- gru y cfc con la configuracion elegida en el ajuste y sus epocas, entrenados con entrenamiento + validacion como los modelos finales; semillas 42 a 44; una pieza quitada a la vez; umbral de alerta recalibrado con los 51 videos de calibracion (alfa 0.1 y 0.05).
- sistema completo = modelos finales del paso 5 con las mismas semillas (42 a 44).
- decision: umbrales de coral 0.5 / 0.5, histeresis de 2 s, nivel por segundo por mayoria; referencia de la ia.
- diferencia = f1 macro de la variante menos el del sistema completo (media de 3 semillas); ic 95 % pareado por bootstrap de videos (1000 remuestreos, semilla 42); p por la aproximacion normal; holm al 5 % sobre las 40 comparaciones (familia de la ia).
- f. sin compensacion de camara no se corrio (requiere reprocesar los videos).

| prueba | videos con fuego | videos sin fuego | segundos controlado / incipiente / incontrolado |
|---|---|---|---|
| prueba anterior sin fuga | 54 | 32 | 1336 / 1287 / 1478 |
| prueba nueva | 98 | 40 | 1510 / 145 / 692 |

## diferencia de f1 macro frente al sistema completo

| variante | gru prueba anterior sin fuga | gru prueba nueva | cfc prueba anterior sin fuga | cfc prueba nueva |
|---|---|---|---|---|
| sistema completo (f1) | 0.479 +- 0.055 | 0.600 +- 0.034 | 0.464 +- 0.014 | 0.529 +- 0.002 |
| a. sin contexto de camara en la compuerta | +0.009 [-0.024, +0.042] | +0.011 [-0.033, +0.051] | -0.028 [-0.064, +0.019] | +0.024 [-0.033, +0.079] |
| b. dt constante de 0.1 s | -0.073 [-0.161, +0.001] | -0.027 [-0.069, +0.030] | -0.049 [-0.071, -0.021]* | +0.021 [-0.001, +0.044] |
| c. sin compuerta | -0.036 [-0.086, +0.011] | +0.009 [-0.030, +0.060] | -0.021 [-0.049, +0.010] | +0.027 [-0.003, +0.052] |
| d. umbral de alerta fijo 0.5 | +0.000 (no cambia el nivel) | +0.000 (no cambia el nivel) | +0.000 (no cambia el nivel) | +0.000 (no cambia el nivel) |
| e. sin deteccion (d1) | +0.006 [-0.027, +0.043] | +0.009 [-0.022, +0.043] | -0.038 [-0.076, +0.008] | -0.005 [-0.038, +0.032] |
| e. sin tamano y crecimiento (d2 a d4) | -0.011 [-0.042, +0.023] | -0.018 [-0.048, +0.017] | -0.042 [-0.073, -0.005] | +0.024 [-0.007, +0.054] |
| e. sin posicion y movimiento (d5 a d7) | -0.026 [-0.092, +0.029] | -0.039 [-0.084, +0.006] | -0.021 [-0.061, +0.017] | +0.022 [-0.008, +0.056] |
| e. sin comportamiento en el tiempo (d8 y d9) | +0.000 [-0.043, +0.041] | -0.016 [-0.049, +0.021] | -0.026 [-0.049, -0.001] | +0.041 [+0.000, +0.082] |
| e. sin humo (d10 a d12) | +0.069 [+0.022, +0.120] | +0.009 [-0.052, +0.063] | -0.014 [-0.058, +0.052] | +0.025 [-0.008, +0.055] |
| e. sin escena (d13) | +0.018 [-0.014, +0.043] | -0.014 [-0.041, +0.012] | -0.037 [-0.055, -0.014]* | +0.035 [-0.007, +0.082] |
| e. sin estadisticas de deteccion del fotograma | +0.006 [-0.023, +0.035] | -0.018 [-0.040, +0.005] | -0.031 [-0.059, +0.002] | +0.022 [-0.032, +0.065] |

- holm: 2 de 40 significativas (*); sin corregir, 6 ic no incluyen el cero.

## detalle de cada comparacion

| prueba | modelo | variante | f1 completo | f1 variante | diferencia [ic 95 %] | p | p de holm | kappa completo | kappa variante | diferencia de kappa [ic 95 %] |
|---|---|---|---|---|---|---|---|---|---|---|
| prueba anterior sin fuga | gru | a. sin contexto de camara en la compuerta | 0.479 +- 0.055 | 0.488 +- 0.051 | +0.009 [-0.024, +0.042] | 0.5902 | 1.0000 | 0.352 | 0.382 | +0.030 [-0.015, +0.083] |
| prueba anterior sin fuga | gru | b. dt constante de 0.1 s | 0.479 +- 0.055 | 0.406 +- 0.032 | -0.073 [-0.161, +0.001] | 0.0843 | 1.0000 | 0.352 | 0.253 | -0.099 [-0.219, -0.007] |
| prueba anterior sin fuga | gru | c. sin compuerta | 0.479 +- 0.055 | 0.443 +- 0.029 | -0.036 [-0.086, +0.011] | 0.1534 | 1.0000 | 0.352 | 0.322 | -0.029 [-0.097, +0.028] |
| prueba anterior sin fuga | gru | e. sin deteccion (d1) | 0.479 +- 0.055 | 0.485 +- 0.034 | +0.006 [-0.027, +0.043] | 0.7648 | 1.0000 | 0.352 | 0.360 | +0.008 [-0.032, +0.054] |
| prueba anterior sin fuga | gru | e. sin tamano y crecimiento (d2 a d4) | 0.479 +- 0.055 | 0.468 +- 0.046 | -0.011 [-0.042, +0.023] | 0.5264 | 1.0000 | 0.352 | 0.351 | -0.001 [-0.037, +0.041] |
| prueba anterior sin fuga | gru | e. sin posicion y movimiento (d5 a d7) | 0.479 +- 0.055 | 0.453 +- 0.037 | -0.026 [-0.092, +0.029] | 0.3824 | 1.0000 | 0.352 | 0.308 | -0.044 [-0.127, +0.033] |
| prueba anterior sin fuga | gru | e. sin comportamiento en el tiempo (d8 y d9) | 0.479 +- 0.055 | 0.479 +- 0.034 | +0.000 [-0.043, +0.041] | 1.0000 | 1.0000 | 0.352 | 0.363 | +0.011 [-0.046, +0.067] |
| prueba anterior sin fuga | gru | e. sin humo (d10 a d12) | 0.479 +- 0.055 | 0.548 +- 0.014 | +0.069 [+0.022, +0.120] | 0.0060 | 0.2263 | 0.352 | 0.439 | +0.087 [+0.027, +0.153] |
| prueba anterior sin fuga | gru | e. sin escena (d13) | 0.479 +- 0.055 | 0.496 +- 0.045 | +0.018 [-0.014, +0.043] | 0.2387 | 1.0000 | 0.352 | 0.384 | +0.032 [-0.005, +0.066] |
| prueba anterior sin fuga | gru | e. sin estadisticas de deteccion del fotograma | 0.479 +- 0.055 | 0.485 +- 0.058 | +0.006 [-0.023, +0.035] | 0.6912 | 1.0000 | 0.352 | 0.358 | +0.006 [-0.030, +0.042] |
| prueba anterior sin fuga | cfc | a. sin contexto de camara en la compuerta | 0.464 +- 0.014 | 0.436 +- 0.008 | -0.028 [-0.064, +0.019] | 0.1769 | 1.0000 | 0.369 | 0.372 | +0.003 [-0.046, +0.063] |
| prueba anterior sin fuga | cfc | b. dt constante de 0.1 s | 0.464 +- 0.014 | 0.415 +- 0.006 | -0.049 [-0.071, -0.021] | 0.0002 | 0.0066 | 0.369 | 0.305 | -0.064 [-0.103, -0.021] |
| prueba anterior sin fuga | cfc | c. sin compuerta | 0.464 +- 0.014 | 0.443 +- 0.009 | -0.021 [-0.049, +0.010] | 0.1662 | 1.0000 | 0.369 | 0.349 | -0.020 [-0.065, +0.028] |
| prueba anterior sin fuga | cfc | e. sin deteccion (d1) | 0.464 +- 0.014 | 0.426 +- 0.015 | -0.038 [-0.076, +0.008] | 0.0832 | 1.0000 | 0.369 | 0.314 | -0.054 [-0.109, +0.008] |
| prueba anterior sin fuga | cfc | e. sin tamano y crecimiento (d2 a d4) | 0.464 +- 0.014 | 0.421 +- 0.016 | -0.042 [-0.073, -0.005] | 0.0175 | 0.6477 | 0.369 | 0.330 | -0.039 [-0.099, +0.032] |
| prueba anterior sin fuga | cfc | e. sin posicion y movimiento (d5 a d7) | 0.464 +- 0.014 | 0.443 +- 0.021 | -0.021 [-0.061, +0.017] | 0.2968 | 1.0000 | 0.369 | 0.347 | -0.022 [-0.096, +0.057] |
| prueba anterior sin fuga | cfc | e. sin comportamiento en el tiempo (d8 y d9) | 0.464 +- 0.014 | 0.438 +- 0.031 | -0.026 [-0.049, -0.001] | 0.0259 | 0.9308 | 0.369 | 0.340 | -0.029 [-0.073, +0.011] |
| prueba anterior sin fuga | cfc | e. sin humo (d10 a d12) | 0.464 +- 0.014 | 0.450 +- 0.013 | -0.014 [-0.058, +0.052] | 0.6252 | 1.0000 | 0.369 | 0.315 | -0.054 [-0.107, +0.005] |
| prueba anterior sin fuga | cfc | e. sin escena (d13) | 0.464 +- 0.014 | 0.427 +- 0.018 | -0.037 [-0.055, -0.014] | 0.0004 | 0.0149 | 0.369 | 0.336 | -0.033 [-0.061, +0.006] |
| prueba anterior sin fuga | cfc | e. sin estadisticas de deteccion del fotograma | 0.464 +- 0.014 | 0.433 +- 0.017 | -0.031 [-0.059, +0.002] | 0.0483 | 1.0000 | 0.369 | 0.324 | -0.045 [-0.107, +0.021] |
| prueba nueva | gru | a. sin contexto de camara en la compuerta | 0.600 +- 0.034 | 0.612 +- 0.009 | +0.011 [-0.033, +0.051] | 0.6020 | 1.0000 | 0.664 | 0.667 | +0.003 [-0.067, +0.061] |
| prueba nueva | gru | b. dt constante de 0.1 s | 0.600 +- 0.034 | 0.573 +- 0.050 | -0.027 [-0.069, +0.030] | 0.2851 | 1.0000 | 0.664 | 0.614 | -0.050 [-0.114, +0.032] |
| prueba nueva | gru | c. sin compuerta | 0.600 +- 0.034 | 0.609 +- 0.031 | +0.009 [-0.030, +0.060] | 0.6996 | 1.0000 | 0.664 | 0.659 | -0.005 [-0.071, +0.047] |
| prueba nueva | gru | e. sin deteccion (d1) | 0.600 +- 0.034 | 0.609 +- 0.020 | +0.009 [-0.022, +0.043] | 0.6246 | 1.0000 | 0.664 | 0.688 | +0.024 [-0.032, +0.073] |
| prueba nueva | gru | e. sin tamano y crecimiento (d2 a d4) | 0.600 +- 0.034 | 0.582 +- 0.021 | -0.018 [-0.048, +0.017] | 0.2332 | 1.0000 | 0.664 | 0.649 | -0.014 [-0.065, +0.019] |
| prueba nueva | gru | e. sin posicion y movimiento (d5 a d7) | 0.600 +- 0.034 | 0.561 +- 0.020 | -0.039 [-0.084, +0.006] | 0.1026 | 1.0000 | 0.664 | 0.589 | -0.075 [-0.160, +0.003] |
| prueba nueva | gru | e. sin comportamiento en el tiempo (d8 y d9) | 0.600 +- 0.034 | 0.585 +- 0.035 | -0.016 [-0.049, +0.021] | 0.3762 | 1.0000 | 0.664 | 0.627 | -0.036 [-0.089, +0.017] |
| prueba nueva | gru | e. sin humo (d10 a d12) | 0.600 +- 0.034 | 0.609 +- 0.002 | +0.009 [-0.052, +0.063] | 0.7690 | 1.0000 | 0.664 | 0.684 | +0.020 [-0.087, +0.114] |
| prueba nueva | gru | e. sin escena (d13) | 0.600 +- 0.034 | 0.587 +- 0.040 | -0.014 [-0.041, +0.012] | 0.3272 | 1.0000 | 0.664 | 0.643 | -0.020 [-0.053, +0.007] |
| prueba nueva | gru | e. sin estadisticas de deteccion del fotograma | 0.600 +- 0.034 | 0.583 +- 0.021 | -0.018 [-0.040, +0.005] | 0.1208 | 1.0000 | 0.664 | 0.627 | -0.037 [-0.085, -0.005] |
| prueba nueva | cfc | a. sin contexto de camara en la compuerta | 0.529 +- 0.002 | 0.553 +- 0.046 | +0.024 [-0.033, +0.079] | 0.4200 | 1.0000 | 0.528 | 0.564 | +0.036 [-0.040, +0.118] |
| prueba nueva | cfc | b. dt constante de 0.1 s | 0.529 +- 0.002 | 0.550 +- 0.005 | +0.021 [-0.001, +0.044] | 0.0647 | 1.0000 | 0.528 | 0.570 | +0.042 [+0.014, +0.073] |
| prueba nueva | cfc | c. sin compuerta | 0.529 +- 0.002 | 0.557 +- 0.021 | +0.027 [-0.003, +0.052] | 0.0603 | 1.0000 | 0.528 | 0.574 | +0.046 [+0.009, +0.078] |
| prueba nueva | cfc | e. sin deteccion (d1) | 0.529 +- 0.002 | 0.524 +- 0.043 | -0.005 [-0.038, +0.032] | 0.7593 | 1.0000 | 0.528 | 0.496 | -0.033 [-0.063, +0.002] |
| prueba nueva | cfc | e. sin tamano y crecimiento (d2 a d4) | 0.529 +- 0.002 | 0.553 +- 0.049 | +0.024 [-0.007, +0.054] | 0.1427 | 1.0000 | 0.528 | 0.571 | +0.043 [-0.001, +0.078] |
| prueba nueva | cfc | e. sin posicion y movimiento (d5 a d7) | 0.529 +- 0.002 | 0.552 +- 0.027 | +0.022 [-0.008, +0.056] | 0.1789 | 1.0000 | 0.528 | 0.544 | +0.015 [-0.017, +0.056] |
| prueba nueva | cfc | e. sin comportamiento en el tiempo (d8 y d9) | 0.529 +- 0.002 | 0.570 +- 0.011 | +0.041 [+0.000, +0.082] | 0.0503 | 1.0000 | 0.528 | 0.528 | +0.000 [-0.035, +0.059] |
| prueba nueva | cfc | e. sin humo (d10 a d12) | 0.529 +- 0.002 | 0.554 +- 0.017 | +0.025 [-0.008, +0.055] | 0.1298 | 1.0000 | 0.528 | 0.549 | +0.021 [-0.016, +0.051] |
| prueba nueva | cfc | e. sin escena (d13) | 0.529 +- 0.002 | 0.564 +- 0.028 | +0.035 [-0.007, +0.082] | 0.1428 | 1.0000 | 0.528 | 0.600 | +0.071 [-0.012, +0.141] |
| prueba nueva | cfc | e. sin estadisticas de deteccion del fotograma | 0.529 +- 0.002 | 0.551 +- 0.010 | +0.022 [-0.032, +0.065] | 0.3771 | 1.0000 | 0.528 | 0.575 | +0.047 [-0.028, +0.098] |

## d. umbral de alerta fijo 0.5 (sin reentrenar, modelos finales con semillas 42 a 44, alfa 0.1)

| prueba | modelo | falsas alarmas sin fuego: conformal / fijo | en controlados: conformal / fijo | ewt mediana (s): conformal / fijo | antes del cambio: conformal / fijo | sin alerta: conformal / fijo |
|---|---|---|---|---|---|---|
| prueba anterior sin fuga | gru | 0.000 / 0.000 (de 32) | 0.123 / 0.136 (de 27) | -3.6 / +0.1 | 6.3 / 8.3 de 19 | 3.3 / 3.3 |
| prueba anterior sin fuga | cfc | 0.000 / 0.000 (de 32) | 0.111 / 0.296 (de 27) | -2.0 / +2.1 | 6.0 / 9.3 de 19 | 4.0 / 1.0 |
| prueba nueva | gru | 0.000 / 0.000 (de 40) | 0.207 / 0.235 (de 71) | -2.1 / -2.0 | 0.0 / 0.0 de 1 | 0.7 / 0.7 |
| prueba nueva | cfc | 0.000 / 0.058 (de 40) | 0.080 / 0.338 (de 71) | -2.5 / -2.2 | 0.0 / 0.0 de 1 | 0.3 / 0.0 |

## controles

- sistema completo (semillas 42 a 44) en la prueba anterior sin fuga contra `resultados/v2/prueba/metricas.json`: 138 valores, dif max 0.00e+00.
- sistema completo (semillas 42 a 44) en la prueba nueva contra `resultados/v2/prueba/metricas.json`: 138 valores, dif max 0.00e+00.
- control de entrenamiento: variante completa gru_s42 con este script contra `datos_ampliacion/v2/final/corridas/gru_s42`: pesos dif max 0, salidas de calibracion 0, umbral 0.
- control de entrenamiento: variante completa cfc_s42 con este script contra `datos_ampliacion/v2/final/corridas/cfc_s42`: pesos dif max 0, salidas de calibracion 0, umbral 0.
- tiempo de la evaluacion: 4.0 min.
