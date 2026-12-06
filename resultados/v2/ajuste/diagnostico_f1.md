# diagnostico del f1 macro en validacion (fase 3, paso 4)

solo validacion (47 videos con fuego, metas v2) y las configuraciones elegidas del paso 4, 5 semillas, umbrales 0.5 e histeresis de 2 s. ninguna prueba se uso. generado con `python resultados/v2/diagnostico_f1.py`.

## 1. cuanto hay de cada clase

| | controlado | incipiente | incontrolado |
|---|---|---|---|
| segundos | 1033 | 303 | 1421 |
| videos que la tienen | 26 | 9 | 18 |
| segundos sin trayectoria de fuego (mayoria de fotogramas) | 94 | 42 | 279 |
| segundos sin ningun fotograma procesado | 0 | 0 | 0 |

## 2. f1 por clase y a donde van los segundos de cada clase (media de 5 semillas)

| modelo | f1 macro | f1 ctrl / inc / incontr. | incipiente predicho como ctrl / inc / incontr. | controlado predicho como ctrl / inc / incontr. | incontrolado predicho como ctrl / inc / incontr. |
|---|---|---|---|---|---|
| cfc | 0.545 +- 0.014 | 0.718 / 0.111 / 0.805 | 87 % / 10 % / 3 % | 85 % / 7 % / 7 % | 19 % / 9 % / 72 % |
| gru | 0.589 +- 0.023 | 0.744 / 0.202 / 0.819 | 67 % / 31 % / 2 % | 78 % / 19 % / 2 % | 9 % / 20 % / 71 % |
| lstm | 0.532 +- 0.044 | 0.655 / 0.196 / 0.743 | 61 % / 36 % / 2 % | 70 % / 25 % / 5 % | 16 % / 23 % / 62 % |
| mamba | 0.584 +- 0.035 | 0.682 / 0.257 / 0.814 | 52 % / 45 % / 3 % | 67 % / 28 % / 5 % | 8 % / 20 % / 72 % |

## 3. la misma salida medida de otras formas (media de 5 semillas)

| modelo | f1 macro 3 clases por segundo | binario por segundo: f1 macro (controlado contra propagacion) | f1 de propagacion | por video, nivel maximo: f1 macro / exactitud | por video, hay propagacion: f1 macro / exactitud | f1 macro en segundos con trayectoria / sin trayectoria |
|---|---|---|---|---|---|---|
| cfc | 0.545 | 0.746 | 0.774 | 0.470 / 0.604 | 0.621 / 0.638 | 0.564 / 0.432 |
| gru | 0.589 | 0.789 | 0.834 | 0.404 / 0.451 | 0.359 / 0.485 | 0.602 / 0.500 |
| lstm | 0.532 | 0.719 | 0.783 | 0.391 / 0.443 | 0.338 / 0.468 | 0.549 / 0.410 |
| mamba | 0.584 | 0.753 | 0.824 | 0.453 / 0.489 | 0.449 / 0.536 | 0.593 / 0.520 |

propagacion = incipiente o incontrolado (definicion de la tesis). por video: nivel maximo de la referencia contra nivel maximo predicho en los mismos segundos.

## 4. acuerdo entre etiquetas humanas y de la ia (reportes ya existentes, sin modelos)

| comparacion | exactitud | f1 ctrl / inc / incontr. | f1 macro (clases presentes) |
|---|---|---|---|
| nivel inicial, 40 videos (comparacion_humano_ia.md) | 0.850 | 0.943 / 0.500 / 0.800 | 0.748 |
| nivel maximo, 40 videos (comparacion_humano_ia.md) | 0.825 | 0.923 / 0.462 / 0.800 | 0.728 |
| nivel inicial, 29 videos con cambios (validacion_cambios.md) | 0.724 | 0.667 / 0.778 / 0.000 | 0.481 |

- en los cambios de nivel marcados por los dos (validacion_cambios.md): mediana del error absoluto 31.82 s; dentro de 5 s solo 4 de 18.

