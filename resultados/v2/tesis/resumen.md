# fase 3: versiones nuevas de los cuadros 4.3, 5.4 y 5.5 y de la figura 5.1

fecha: 2026-12-06. generado con `python resultados/v2/cuadros_tesis_v2.py todo` (por partes: `control`, `referencias` y `tablas`; `consola --tabla N` solo imprime la tabla N).

## numeracion supuesta

- cuadro 4.3 = datos de entrenamiento y de evaluacion de cada etapa del pipeline (borrador pdf de la raiz).
- cuadro 5.4 = `resultados/tablas_tesis/e9_nivel.tex`; cuadro 5.5 = `resultados/tablas_tesis/e9_alerta.tex`; figura 5.1 = `map_tiou` de `figuras_tesis_cap5.py` (un panel, etiquetas del sistema).
- la numeracion actual solo esta en overleaf: confirmarla alli.

## archivos

- `resultados/v2/tesis/cuadro_4_3.tex`
- `resultados/v2/tesis/cuadro_5_4_prueba_anterior_sin_fuga.tex`
- `resultados/v2/tesis/cuadro_5_5_prueba_anterior_sin_fuga.tex`
- `resultados/v2/tesis/cuadro_5_4_prueba_nueva.tex`
- `resultados/v2/tesis/cuadro_5_5_prueba_nueva.tex`
- `resultados/v2/tesis/figura_5_1_prueba_anterior_sin_fuga.pdf`
- `resultados/v2/tesis/figura_5_1_prueba_anterior_sin_fuga.png`
- `resultados/v2/tesis/figura_5_1_prueba_nueva.pdf`
- `resultados/v2/tesis/figura_5_1_prueba_nueva.png`
- `resultados/v2/tesis/holm_ia.json`
- `resultados/v2/tesis/original_contra_hoy.txt`
- `resultados/v2/tesis/resumen.md`
- `resultados/v2/tesis/referencias_v2.json`
- `resultados/v2/tesis/procedimiento_referencias.md`
- `resultados/v2/tesis/control_cap5.json`

## de donde sale cada numero

- cfc, gru, lstm y mamba (5 semillas): `resultados/v2/prueba/metricas.json` del paso 6; no se volvio a evaluar ningun modelo temporal.
- gradient boosting, regresion logistica, regla y clase mayoritaria: `resultados/v2/tesis/referencias_v2.json`, entrenadas con entrenamiento + validacion v2 y evaluadas una sola vez en las dos pruebas (procedimiento escrito antes: `resultados/v2/tesis/procedimiento_referencias.md`).
- original: el cap. 5 recalculado en la prueba anterior completa (`resultados/v2/tesis/control_cap5.json`), identico a las tablas actuales.
- mismo formato del cap. 5: los .tex se arman con las mismas funciones que regeneran byte a byte `e9_nivel.tex`, `e9_alerta.tex` y `b8_tiempo_peligro_5s.tex`. los .tex llevan tildes y mayusculas como los del cap. 5 porque van a la tesis.
- una sola referencia en todos los cuadros y en la figura: las etiquetas de la ia (regla de la tesis desde el 2026-12-06); los .tex nuevos no llevan columna de referencia y la columna original de la consola muestra las filas de la ia del cuadro actual.
- los controles del cap. 5 (`control_cap5.json`) regeneran las tablas actuales con sus dos referencias solo para comprobar el codigo; no son cuadros nuevos.
- cuadro 5.5: la columna del tiempo al peligro es el error absoluto mediano (pedido), no el mae del cuadro original.

## comparacion pareada fase 3 contra cap. 5 con holm (familia de la ia)

- referencia ia, prueba anterior sin fuga, fase 3 contra cap. 5 (5 semillas de cada modelo); 16 comparaciones (f1, f1_binario, f1_propagacion, kappa de los 4 modelos); alfa 0.05; holm de evaluacion_cap5.py sobre los p de metricas.json, sin cambiarlos; metricas.json no se modifica. archivo: `resultados/v2/tesis/holm_ia.json`.
- control: la misma funcion sobre las 32 comparaciones guardadas en `metricas.json` reproduce sus p_holm (diferencia maxima 0.00e+00).
- significativas tras holm: 0 de 16.

| modelo | metrica | cap. 5 | fase 3 | diferencia [ic 95 %] | p | p de holm (ia) | significativa |
|---|---|---|---|---|---|---|---|
| gru | f1 | 0.513 | 0.481 | -0.032 [-0.091, +0.035] | 0.3284 | 1.0000 | no |
| gru | kappa | 0.351 | 0.358 | +0.007 [-0.077, +0.103] | 0.8809 | 1.0000 | no |
| gru | f1_binario | 0.687 | 0.668 | -0.019 [-0.077, +0.052] | 0.5619 | 1.0000 | no |
| gru | f1_propagacion | 0.793 | 0.742 | -0.051 [-0.106, +0.014] | 0.0893 | 1.0000 | no |
| lstm | f1 | 0.435 | 0.459 | +0.024 [-0.021, +0.069] | 0.3026 | 1.0000 | no |
| lstm | kappa | 0.291 | 0.314 | +0.023 [-0.033, +0.085] | 0.4448 | 1.0000 | no |
| lstm | f1_binario | 0.597 | 0.607 | +0.010 [-0.032, +0.055] | 0.6581 | 1.0000 | no |
| lstm | f1_propagacion | 0.648 | 0.684 | +0.036 [-0.007, +0.089] | 0.1507 | 1.0000 | no |
| cfc | f1 | 0.431 | 0.463 | +0.032 [-0.015, +0.081] | 0.1900 | 1.0000 | no |
| cfc | kappa | 0.285 | 0.368 | +0.083 [+0.013, +0.164] | 0.0328 | 0.5254 | no |
| cfc | f1_binario | 0.601 | 0.633 | +0.033 [-0.015, +0.084] | 0.1833 | 1.0000 | no |
| cfc | f1_propagacion | 0.669 | 0.682 | +0.013 [-0.031, +0.061] | 0.5807 | 1.0000 | no |
| mamba | f1 | 0.503 | 0.513 | +0.011 [-0.039, +0.069] | 0.7102 | 1.0000 | no |
| mamba | kappa | 0.357 | 0.406 | +0.048 [-0.008, +0.116] | 0.1399 | 1.0000 | no |
| mamba | f1_binario | 0.671 | 0.687 | +0.015 [-0.029, +0.067] | 0.5242 | 1.0000 | no |
| mamba | f1_propagacion | 0.798 | 0.763 | -0.035 [-0.073, +0.007] | 0.0829 | 1.0000 | no |

## referencias con la particion v2

- entrenamiento de gradient boosting y regresion logistica: 29028 segundos de 850 videos (319 sin fuego); segundos por nivel (controlado, incipiente, incontrolado): [10701, 3083, 15244]; 34 columnas; avisos al entrenar: gradient boosting ninguno; regresion logistica ninguno.
- umbral de alerta (alfa 0.1 / 0.05, 51 videos de calibracion): gradient boosting 0.9003 / 0.9890; regresion logistica 0.9214 / 0.9708; regla 2.9440 / 4.6080.
- regla: umbrales de fuego 0.3455 / 0.3455 y de humo 0.0668 / 0.2170 (fraccion del fotograma), elegidos con 531 videos de fuego de entrenamiento + validacion (10450 combinaciones); f1 macro por segundo en esos videos 0.499.
- clase mayoritaria: nivel 2 (segundos por nivel [7814, 3083, 15244]).
- modelos guardados en `datos_ampliacion/v2/tesis/referencias` y salidas de la regla en `datos_ampliacion/v2/tesis/regla` (no se versionan).

## controles

- cap. 5 en la prueba anterior completa contra `bloque2.json`: 24 corridas, 1060 valores, diferencia maxima 0.00e+00.
- tablas del cap. 5 regeneradas con el codigo de este script, iguales byte a byte: `e9_nivel.tex` si, `e9_alerta.tex` si, `b8_tiempo_peligro_5s.tex` si.
- cap. 5 en la prueba anterior sin fuga contra `metricas_prueba_limpia.json` (las 8 filas, con ic): 300 valores, diferencia maxima 0.00e+00.
- gradient boosting y regresion logistica reentrenados con este codigo y los datos del cap. 5 contra los modelos guardados: gradient boosting: probabilidades 0.00e+00, umbral 0.00e+00; regresion logistica: probabilidades 0.00e+00, umbral 0.00e+00.
- regla con este codigo y los datos del cap. 5: salidas iguales, umbrales 0.00e+00, f1 en validacion 0.00e+00, umbral de alerta 0.00e+00.
- clase mayoritaria del cap. 5 reproducida: si.
- escenarios de las pruebas: las 5 semillas de la gru reproducen `metricas.json` del paso 6: prueba anterior sin fuga 246 valores, diferencia maxima 0.00e+00; prueba nueva 123 valores, diferencia maxima 0.00e+00.

## control de las referencias: resultados propios y kappa de la clase mayoritaria

- prueba anterior sin fuga: f1 / kappa / map 0.5 de cada referencia: gradient boosting 0.467 / 0.315 / 0.186; regresion logistica 0.488 / 0.300 / 0.133; regla sin aprendizaje 0.389 / 0.177 / 0.232; clase mayoritaria 0.177 / 0.000 / 0.091. cada una sale de su propia corrida y no coincide con otra referencia ni con los 24 resultados de cfc, gru, lstm y mamba (medias y corridas), ni con su version del cap. 5.
- prueba anterior sin fuga: clase mayoritaria = nivel 2 en los 4101 segundos evaluados; kappa 0.000000 [0.000000; 0.000000]: exactamente 0, como debe ser.
- prueba nueva: f1 / kappa / map 0.5 de cada referencia: gradient boosting 0.548 / 0.505 / 0.493; regresion logistica 0.558 / 0.494 / 0.464; regla sin aprendizaje 0.700 / 0.740 / 0.379; clase mayoritaria 0.152 / 0.000 / 0.063. cada una sale de su propia corrida y no coincide con otra referencia ni con los 24 resultados de cfc, gru, lstm y mamba (medias y corridas).
- prueba nueva: clase mayoritaria = nivel 2 en los 2347 segundos evaluados; kappa 0.000000 [0.000000; 0.000000]: exactamente 0, como debe ser.

## original contra hoy (lo mismo que sale en consola)

```text
cuadro 4.3: datos de entrenamiento y de evaluacion de cada etapa, original contra hoy
=====================================================================================

| etapa              | que            | original (cap. 5)                        | hoy (fase 3)                            |
|--------------------|----------------|------------------------------------------|-----------------------------------------|
| 3. deteccion       | se entrena con | fasdd cv (entrenamiento) y negativos de  | igual (el detector no se reentreno)     |
|                    |                | detectiumfire                            |                                         |
|                    | se evalua con  | fasdd cv (validacion y prueba)           | igual                                   |
|                    |                |                                          |                                         |
| 3. seguimiento     | se entrena con | no se entrena                            | igual                                   |
|                    |                |                                          |                                         |
| 4. representacion  | se entrena con | no se entrena; se calcula                | igual                                   |
|                    |                |                                          |                                         |
| 5 y 6. modelo      | se entrena con | videos de detectiumfire con etiquetas de | entrenamiento (782 videos, 484 con      |
| temporal y salidas |                | severidad: entrenamiento (343 videos,    | fuego) y validacion (75, 47 con fuego); |
|                    |                | 215 con fuego) y validacion (75, 47 con  | el modelo final se entrena con los dos  |
|                    |                | fuego)                                   |                                         |
|                    | se evalua con  | prueba (102 videos, 70 con fuego) y      | prueba anterior sin fuga (86 videos, 54 |
|                    |                | figlib                                   | con fuego) y prueba nueva (138 videos,  |
|                    |                |                                          | 98 con fuego)                           |
|                    |                |                                          |                                         |
| 7. calibracion     | se ajusta con  | calibracion: 52 videos sin fuego o       | calibracion: 51 videos (sin             |
|                    |                | controlados                              | 1686569285.mp4, misma escena que        |
|                    |                |                                          | 1686572328.mp4 (validacion))            |
|                    | se evalua con  | prueba y figlib                          | prueba anterior sin fuga y prueba nueva |
|                    |                |                                          |                                         |
| referencias (fila  | se entrena con | gradient boosting, regresion logistica y | las cuatro con entrenamiento +          |
| nueva)             |                | clase mayoritaria: entrenamiento (343);  | validacion v2 (857 videos); alerta con  |
|                    |                | regla: umbrales elegidos en validacion   | los 51 de calibracion                   |
|                    |                | (75); alerta con los 52 de calibracion   |                                         |
|                    | se evalua con  | prueba (102 videos)                      | prueba anterior sin fuga y prueba nueva |

original = cuadro 4.3 del borrador pdf de la raiz (anterior al cap. 5); los numeros de videos del original salen de resultados/particion/particion.csv. el texto actual de la tesis esta en overleaf: confirmarlo alli.
en resultados/v2 no hay evaluacion en figlib: figlib solo se evaluo con los modelos del cap. 5, por eso no aparece en hoy.
la fila de referencias es nueva en el cuadro; el .tex nuevo la trae como ultima fila (se puede quitar).


cuadro 5.4: nivel por segundo (referencia de la ia), original contra hoy
========================================================================

| modelo                | metrica      | original | sin fuga | nueva |
|-----------------------|--------------|----------|----------|-------|
| cfc                   | f1 macro     | 0.458    | 0.463    | 0.538 |
|                       | kappa lineal | 0.331    | 0.368    | 0.556 |
|                       | map tiou 0.5 | 0.229    | 0.234    | 0.499 |
|                       |              |          |          |       |
| gru                   | f1 macro     | 0.526    | 0.481    | 0.600 |
|                       | kappa lineal | 0.384    | 0.358    | 0.670 |
|                       | map tiou 0.5 | 0.308    | 0.248    | 0.426 |
|                       |              |          |          |       |
| lstm                  | f1 macro     | 0.462    | 0.459    | 0.525 |
|                       | kappa lineal | 0.334    | 0.314    | 0.519 |
|                       | map tiou 0.5 | 0.261    | 0.161    | 0.450 |
|                       |              |          |          |       |
| mamba                 | f1 macro     | 0.526    | 0.513    | 0.559 |
|                       | kappa lineal | 0.399    | 0.406    | 0.571 |
|                       | map tiou 0.5 | 0.267    | 0.258    | 0.344 |
|                       |              |          |          |       |
| gradient boosting     | f1 macro     | 0.442    | 0.467    | 0.548 |
|                       | kappa lineal | 0.292    | 0.315    | 0.505 |
|                       | map tiou 0.5 | 0.204    | 0.186    | 0.493 |
|                       |              |          |          |       |
| regresion logistica   | f1 macro     | 0.491    | 0.488    | 0.558 |
|                       | kappa lineal | 0.311    | 0.300    | 0.494 |
|                       | map tiou 0.5 | 0.204    | 0.133    | 0.464 |
|                       |              |          |          |       |
| regla sin aprendizaje | f1 macro     | 0.434    | 0.389    | 0.700 |
|                       | kappa lineal | 0.291    | 0.177    | 0.740 |
|                       | map tiou 0.5 | 0.165    | 0.232    | 0.379 |
|                       |              |          |          |       |
| clase mayoritaria     | f1 macro     | 0.180    | 0.177    | 0.152 |
|                       | kappa lineal | 0.000    | 0.000    | 0.000 |
|                       | map tiou 0.5 | 0.091    | 0.091    | 0.063 |

una sola referencia: las etiquetas de la ia.
original = cuadro 5.4 actual (cap. 5, e9_nivel.tex, filas de la ia): prueba anterior completa, 102 videos (70 con fuego, 32 sin fuego), incluidos los 16 con fuga.
sin fuga = prueba anterior sin fuga: 86 videos (54 con fuego, 32 sin fuego). nueva = prueba nueva: 138 videos (98 con fuego, 40 sin fuego).
cfc, gru, lstm y mamba: media de 5 semillas (hoy: resultados/v2/prueba/metricas.json). referencias: una corrida (hoy: entrenadas con entrenamiento + validacion v2, resultados/v2/tesis/referencias_v2.json).
fase 3 contra cap. 5, pareado en la prueba sin fuga: 0 de 16 diferencias significativas con holm (familia de la ia: f1, f1_binario, f1_propagacion, kappa de los 4 modelos; alfa 0.05; resultados/v2/tesis/holm_ia.json).
original y sin fuga no son los mismos videos; la comparacion pareada en los mismos videos esta en resultados/v2/tablas_antes_despues.py.
ic 95 % y desviaciones: en los .tex de resultados/v2/tesis/.


cuadro 5.5: alerta, tiempo al peligro y confiabilidad (referencia de la ia), original contra hoy
================================================================================================

| modelo                | metrica                       | original | sin fuga | nueva  |
|-----------------------|-------------------------------|----------|----------|--------|
| cfc                   | falsas alarmas sin fuego      | 0.0 %    | 0.0 %    | 1.5 %  |
|                       | falsas alarmas en controlados | 21.3 %   | 12.6 %   | 9.0 %  |
|                       | ewt (s)                       | +0.2     | -0.8     | -2.5   |
|                       | error mediano de tau (s)      | 15.2     | 16.9     | 27.8   |
|                       | ece                           | 0.164    | 0.096    | 0.111  |
|                       |                               |          |          |        |
| gru                   | falsas alarmas sin fuego      | 0.0 %    | 0.0 %    | 0.0 %  |
|                       | falsas alarmas en controlados | 18.0 %   | 9.6 %    | 17.7 % |
|                       | ewt (s)                       | -8.3     | -5.0     | -3.1   |
|                       | error mediano de tau (s)      | 19.1     | 16.4     | 17.1   |
|                       | ece                           | 0.275    | 0.182    | 0.122  |
|                       |                               |          |          |        |
| lstm                  | falsas alarmas sin fuego      | 0.0 %    | 0.0 %    | 0.0 %  |
|                       | falsas alarmas en controlados | 22.7 %   | 16.3 %   | 7.6 %  |
|                       | ewt (s)                       | +1.9     | -11.7    | -2.8   |
|                       | error mediano de tau (s)      | 17.6     | 17.7     | 6.1    |
|                       | ece                           | 0.225    | 0.106    | 0.181  |
|                       |                               |          |          |        |
| mamba                 | falsas alarmas sin fuego      | 0.0 %    | 0.0 %    | 0.0 %  |
|                       | falsas alarmas en controlados | 6.7 %    | 12.6 %   | 10.4 % |
|                       | ewt (s)                       | -3.0     | -1.1     | -4.4   |
|                       | error mediano de tau (s)      | 21.0     | 18.3     | 3.7    |
|                       | ece                           | 0.192    | 0.237    | 0.128  |
|                       |                               |          |          |        |
| gradient boosting     | falsas alarmas sin fuego      | 3.1 %    | 0.0 %    | 0.0 %  |
|                       | falsas alarmas en controlados | 26.7 %   | 22.2 %   | 9.9 %  |
|                       | ewt (s)                       | +3.8     | +0.3     | -2.4   |
|                       | error mediano de tau (s)      | -        | -        | -      |
|                       | ece                           | 0.263    | 0.214    | 0.124  |
|                       |                               |          |          |        |
| regresion logistica   | falsas alarmas sin fuego      | 0.0 %    | 0.0 %    | 0.0 %  |
|                       | falsas alarmas en controlados | 10.0 %   | 3.7 %    | 4.2 %  |
|                       | ewt (s)                       | -10.5    | -12.7    | -      |
|                       | error mediano de tau (s)      | -        | -        | -      |
|                       | ece                           | 0.149    | 0.132    | 0.064  |
|                       |                               |          |          |        |
| regla sin aprendizaje | falsas alarmas sin fuego      | 3.1 %    | 9.4 %    | 12.5 % |
|                       | falsas alarmas en controlados | 10.0 %   | 3.7 %    | 2.8 %  |
|                       | ewt (s)                       | -22.6    | -29.0    | -      |
|                       | error mediano de tau (s)      | -        | -        | -      |
|                       | ece                           | -        | -        | -      |

una sola referencia: las etiquetas de la ia. alerta con alfa 0.1. falsas alarmas = porcentaje de videos con alguna alerta.
videos controlados: original 30; sin fuga 27; nueva 71. videos que llegan a incontrolado: original 21; sin fuga 19; nueva 1.
ewt = instante del cambio a incontrolado menos instante de la primera alerta (positivo = antes del cambio); mediana por corrida y media de las semillas. en la prueba nueva solo 1 video llega a incontrolado: su ewt y su error de tau salen de ese video.
el ewt promedia solo las corridas que alertan en algun video que llega a incontrolado (sin esa alerta no hay ewt): cfc 3 de 5 (prueba nueva), gru 3 de 5 (prueba nueva), lstm 1 de 5 (prueba nueva), mamba 3 de 5 (prueba nueva), regresion logistica 0 de 1 (prueba nueva), regla sin aprendizaje 0 de 1 (prueba nueva). las demas corridas tienen ewt.
error mediano de tau = mediana del error absoluto del tiempo al peligro. el cuadro 5.5 original mostraba el mae; el valor original de la mediana es el del cuadro b8 del cap. 5 (b8_tiempo_peligro_5s.tex). las referencias no estiman tau.
la regla no da probabilidades (sin ece). la clase mayoritaria no alerta y no va en el cuadro.


figura 5.1: map por tiou (referencia de la ia), original contra hoy
===================================================================

| modelo                | tiou     | original | sin fuga | nueva |
|-----------------------|----------|----------|----------|-------|
| cfc                   | tiou 0.3 | 0.301    | 0.320    | 0.526 |
|                       | tiou 0.5 | 0.229    | 0.234    | 0.499 |
|                       | tiou 0.7 | 0.174    | 0.154    | 0.453 |
|                       |          |          |          |       |
| gru                   | tiou 0.3 | 0.396    | 0.332    | 0.462 |
|                       | tiou 0.5 | 0.308    | 0.248    | 0.426 |
|                       | tiou 0.7 | 0.237    | 0.181    | 0.377 |
|                       |          |          |          |       |
| lstm                  | tiou 0.3 | 0.327    | 0.275    | 0.482 |
|                       | tiou 0.5 | 0.261    | 0.161    | 0.450 |
|                       | tiou 0.7 | 0.197    | 0.102    | 0.352 |
|                       |          |          |          |       |
| mamba                 | tiou 0.3 | 0.357    | 0.361    | 0.388 |
|                       | tiou 0.5 | 0.267    | 0.258    | 0.344 |
|                       | tiou 0.7 | 0.173    | 0.169    | 0.272 |
|                       |          |          |          |       |
| gradient boosting     | tiou 0.3 | 0.246    | 0.250    | 0.567 |
|                       | tiou 0.5 | 0.204    | 0.186    | 0.493 |
|                       | tiou 0.7 | 0.130    | 0.126    | 0.478 |
|                       |          |          |          |       |
| regresion logistica   | tiou 0.3 | 0.277    | 0.254    | 0.507 |
|                       | tiou 0.5 | 0.204    | 0.133    | 0.464 |
|                       | tiou 0.7 | 0.147    | 0.085    | 0.415 |
|                       |          |          |          |       |
| regla sin aprendizaje | tiou 0.3 | 0.195    | 0.256    | 0.394 |
|                       | tiou 0.5 | 0.165    | 0.232    | 0.379 |
|                       | tiou 0.7 | 0.082    | 0.161    | 0.338 |
|                       |          |          |          |       |
| clase mayoritaria     | tiou 0.3 | 0.116    | 0.124    | 0.063 |
|                       | tiou 0.5 | 0.091    | 0.091    | 0.063 |
|                       | tiou 0.7 | 0.043    | 0.023    | 0.063 |

figura 5.1 = map de segmentos contra el umbral de tiou, con las etiquetas del sistema (ia), en un panel (figuras_tesis_cap5.py).
original = la figura actual (cap. 5, prueba anterior completa); sin fuga y nueva = las dos figuras nuevas. cfc, gru, lstm y mamba: media de 5 semillas (en la figura, con barras de +- 1 desviacion); referencias: una corrida.
```
