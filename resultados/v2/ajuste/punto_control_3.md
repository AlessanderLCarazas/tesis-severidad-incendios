# fase 3, paso 4: punto de control 3 (ajuste solo con validacion)

fecha: 2026-12-06. todo se mide en validacion (videos con fuego, f1 macro por segundo con histeresis de 2 s y referencia de la ia, metas v2). ninguna de las dos pruebas se uso ni se proceso. generado con `python resultados/v2/analisis_ajuste.py`.

validacion: 47 videos con fuego, 2757 segundos, 35 grupos de escena. el grupo de escena 818 (13 videos) tiene 1520 segundos, el 55 % de la validacion: el f1 de validacion depende mucho de ese grupo.

## 1. f1 macro en validacion de cada configuracion (semilla 42, umbrales 0.5)

| modelo | lote | tasa | unidades | factor inc. | parametros | mejor epoca / corridas | parada | f1 escena suav. | f1 final | f1 ctrl / inc / incontr. | min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cfc **elegida** | 256 | 0.001 | 64 | 1.5 | 46133 | 75 / 95 | temprana | 0.5536 | 0.5630 | 0.729 / 0.133 / 0.827 | 11.4 |
| cfc | 256 | 0.001 | 64 | 1 | 46133 | 44 / 64 | temprana | 0.5606 | 0.5565 | 0.756 / 0.075 / 0.839 | 7.6 |
| cfc | 256 | 0.01 | 64 | 1 | 46133 | 8 / 28 | temprana | 0.5295 | 0.5484 | 0.715 / 0.061 / 0.869 | 3.5 |
| cfc (cap. 5) | 32 | 0.001 | 64 | 1 | 46133 | 29 / 49 | temprana | 0.5244 | 0.5344 | 0.709 / 0.126 / 0.768 | 28.2 |
| cfc | 256 | 0.003 | 128 | 1.5 | 87541 | 15 / 35 | temprana | 0.4880 | 0.5006 | 0.575 / 0.282 / 0.644 | 4.3 |
| cfc | 256 | 0.001 | 128 | 1 | 87541 | 27 / 47 | temprana | 0.5284 | 0.4983 | 0.694 / 0.072 / 0.729 | 5.7 |
| cfc | 256 | 0.003 | 64 | 1.5 | 46133 | 8 / 28 | temprana | 0.4980 | 0.4891 | 0.662 / 0.051 / 0.755 | 3.4 |
| cfc | 256 | 0.003 | 128 | 1 | 87541 | 18 / 38 | temprana | 0.4944 | 0.4798 | 0.676 / 0.064 / 0.699 | 4.7 |
| cfc | 256 | 0.001 | 128 | 1.5 | 87541 | 35 / 55 | temprana | 0.5366 | 0.4795 | 0.678 / 0.079 / 0.682 | 6.8 |
| cfc | 256 | 0.003 | 64 | 1 | 46133 | 23 / 43 | temprana | 0.4988 | 0.4694 | 0.682 / 0.067 / 0.659 | 5.2 |
| cfc | 256 | 0.01 | 64 | 1.5 | 46133 | 3 / 23 | temprana | 0.4710 | 0.4479 | 0.612 / 0.059 / 0.672 | 2.8 |
| cfc | 256 | 0.01 | 128 | 1.5 | 87541 | 13 / 33 | temprana | 0.4552 | 0.4360 | 0.656 / 0.061 / 0.591 | 4.1 |
| cfc | 256 | 0.01 | 128 | 1 | 87541 | 3 / 23 | temprana | 0.4632 | 0.4090 | 0.651 / 0.045 / 0.531 | 2.8 |
| gru **elegida** | 32 | 0.003 | 64 | 1 | 19829 | 53 / 73 | temprana | 0.6033 | 0.6240 | 0.760 / 0.345 / 0.767 | 1.1 |
| gru (cap. 5) | 32 | 0.003 | 64 | 2 | 19829 | 42 / 62 | temprana | 0.5917 | 0.6139 | 0.761 / 0.264 / 0.817 | 0.9 |
| gru | 32 | 0.003 | 64 | 1.5 | 19829 | 42 / 62 | temprana | 0.5821 | 0.5624 | 0.725 / 0.226 / 0.736 | 1.0 |
| gru | 32 | 0.003 | 128 | 1 | 63989 | 29 / 49 | temprana | 0.5602 | 0.5618 | 0.685 / 0.188 / 0.813 | 0.8 |
| gru | 32 | 0.003 | 128 | 1.5 | 63989 | 16 / 36 | temprana | 0.5504 | 0.5555 | 0.713 / 0.144 / 0.809 | 0.6 |
| lstm **elegida** | 32 | 0.001 | 64 | 1.5 | 26293 | 67 / 87 | temprana | 0.6347 | 0.6161 | 0.730 / 0.322 / 0.797 | 1.4 |
| lstm (cap. 5) | 32 | 0.001 | 64 | 1 | 26293 | 21 / 41 | temprana | 0.5668 | 0.5486 | 0.738 / 0.110 / 0.798 | 0.7 |
| lstm | 32 | 0.001 | 128 | 1.5 | 85109 | 29 / 49 | temprana | 0.5276 | 0.5382 | 0.726 / 0.123 / 0.766 | 0.9 |
| lstm | 32 | 0.001 | 128 | 1 | 85109 | 40 / 60 | temprana | 0.5389 | 0.5126 | 0.734 / 0.092 / 0.711 | 1.1 |
| mamba **elegida** | 32 | 0.003 | 128 | 1 | 121845 | 56 / 76 | temprana | 0.6433 | 0.6337 | 0.756 / 0.326 / 0.820 | 10.1 |
| mamba (cap. 5) | 32 | 0.003 | 64 | 2 | 35445 | 72 / 92 | temprana | 0.6409 | 0.6195 | 0.758 / 0.321 / 0.780 | 6.7 |
| mamba | 32 | 0.003 | 128 | 1.5 | 121845 | 39 / 59 | temprana | 0.6085 | 0.5752 | 0.638 / 0.287 / 0.801 | 7.8 |
| mamba | 32 | 0.003 | 64 | 1.5 | 35445 | 29 / 49 | temprana | 0.5826 | 0.5528 | 0.620 / 0.245 / 0.794 | 3.6 |
| mamba | 32 | 0.003 | 64 | 1 | 35445 | 29 / 49 | temprana | 0.5830 | 0.5252 | 0.475 / 0.248 / 0.853 | 3.6 |

regla de eleccion: mayor f1 final con la semilla 42 (desempate: f1 suavizado y luego menos parametros).

## 2. configuracion elegida, 5 semillas, umbrales y ensamble

| modelo | configuracion | 5 semillas, 0.5 | umbral comun (u1, u2) | 5 semillas, umbral comun | umbral comun, cv grupo / cv video | ensamble, 0.5 | ensamble ajustado (u1, u2) | ensamble ajustado, cv grupo / cv video |
|---|---|---|---|---|---|---|---|---|
| cfc | `cfc_l256_t0.001_u64_f1.5` | 0.5445 +- 0.0140 | (0.50, 0.45) | 0.5543 +- 0.0148 | 0.4927 / 0.5109 | 0.5546 | (0.50, 0.45) 0.5584 | 0.4871 / 0.5025 |
| gru | `gru_l32_t0.003_u64_f1` | 0.5886 +- 0.0230 | (0.55, 0.35) | 0.6021 +- 0.0260 | 0.5900 / 0.5900 | 0.5665 | (0.35, 0.10) 0.6903 | 0.5480 / 0.5358 |
| lstm | `lstm_l32_t0.001_u64_f1.5` | 0.5316 +- 0.0438 | (0.55, 0.35) | 0.5549 +- 0.0507 | 0.5425 / 0.5065 | 0.5661 | (0.50, 0.35) 0.6114 | 0.5319 / 0.5352 |
| mamba | `mamba_l32_t0.003_u128_f1` | 0.5842 +- 0.0348 | (0.55, 0.25) | 0.6067 +- 0.0344 | 0.5743 / 0.6037 | 0.6058 | (0.50, 0.15) 0.6649 | 0.5682 / 0.5281 |

- 0.5: umbrales de corte de coral 0.5 y 0.5 (los del cap. 5). media +- desviacion de las 5 semillas.
- umbral comun: un par (u1, u2) por modelo que maximiza la media del f1 de las 5 semillas, rejilla de 0.10 a 0.90 con paso 0.05 (289 pares). es optimista porque se ajusta y se mide en los mismos videos.
- cv grupo: el mismo ajuste con validacion cruzada por grupos de escena (5 pliegues): el par se elige con 4 pliegues y se aplica al que queda fuera; es la estimacion honesta de lo que aporta ajustar los umbrales. segundos por pliegue: 1520, 312, 310, 308, 307 (el grupo mayor queda solo en un pliegue).
- cv video: lo mismo con pliegues por video, balanceados por segundos (554, 549, 552, 553, 549); es menos estricta (videos del mismo grupo pueden quedar a los dos lados) y sirve de control.
- ensamble: promedio de p1 y p2 de las 5 semillas por fotograma.

### diferencias con intervalo (bootstrap por grupos de escena, 2000 remuestreos)

| modelo | umbral comun (cv grupo) - 0.5 | umbral comun (cv video) - 0.5 | ensamble 0.5 - media de semillas 0.5 | ensamble ajustado (cv grupo) - media de semillas 0.5 | ensamble ajustado (cv video) - media de semillas 0.5 |
|---|---|---|---|---|---|
| cfc | -0.0628 [-0.1733, -0.0221], p(>0) 0.00 | -0.0353 [-0.0764, -0.0011], p(>0) 0.02 | +0.0123 [-0.0109, +0.0352], p(>0) 0.93 | -0.0745 [-0.2228, -0.0254], p(>0) 0.00 | -0.0626 [-0.2139, -0.0110], p(>0) 0.00 |
| gru | -0.0066 [-0.0672, +0.0169], p(>0) 0.53 | -0.0072 [-0.0478, +0.0082], p(>0) 0.48 | -0.0285 [-0.1018, +0.0180], p(>0) 0.25 | -0.0697 [-0.2042, +0.0163], p(>0) 0.13 | -0.0781 [-0.1996, -0.0049], p(>0) 0.01 |
| lstm | +0.0050 [-0.0276, +0.0230], p(>0) 0.69 | -0.0307 [-0.0728, -0.0055], p(>0) 0.01 | +0.0343 [+0.0098, +0.0528], p(>0) 0.99 | -0.0029 [-0.0657, +0.0388], p(>0) 0.53 | -0.0093 [-0.0813, +0.0380], p(>0) 0.51 |
| mamba | -0.0095 [-0.0311, +0.0168], p(>0) 0.11 | +0.0111 [-0.0283, +0.0290], p(>0) 0.82 | +0.0256 [-0.0154, +0.0920], p(>0) 0.81 | -0.0202 [-0.1589, +0.0736], p(>0) 0.42 | -0.0558 [-0.1667, +0.0767], p(>0) 0.18 |

### f1 por clase (media de las 5 semillas)

| modelo | 0.5: ctrl / inc / incontr. | umbral comun: ctrl / inc / incontr. | ensamble 0.5: ctrl / inc / incontr. |
|---|---|---|---|
| cfc | 0.718 / 0.111 / 0.805 | 0.718 / 0.116 / 0.828 | 0.736 / 0.120 / 0.808 |
| gru | 0.744 / 0.202 / 0.819 | 0.760 / 0.204 / 0.842 | 0.765 / 0.109 / 0.825 |
| lstm | 0.655 / 0.196 / 0.743 | 0.693 / 0.166 / 0.806 | 0.707 / 0.221 / 0.770 |
| mamba | 0.682 / 0.257 / 0.814 | 0.705 / 0.265 / 0.850 | 0.737 / 0.254 / 0.827 |

### umbral elegido por semilla (ajuste dentro de validacion)

| modelo | s42 | s43 | s44 | s45 | s46 |
|---|---|---|---|---|---|
| cfc | (0.50, 0.45) 0.563 -> 0.570 | (0.50, 0.40) 0.526 -> 0.533 | (0.50, 0.45) 0.558 -> 0.570 | (0.50, 0.45) 0.536 -> 0.552 | (0.45, 0.45) 0.539 -> 0.590 |
| gru | (0.55, 0.10) 0.624 -> 0.672 | (0.55, 0.25) 0.556 -> 0.576 | (0.55, 0.40) 0.583 -> 0.596 | (0.40, 0.25) 0.578 -> 0.603 | (0.55, 0.20) 0.602 -> 0.655 |
| lstm | (0.45, 0.25) 0.616 -> 0.649 | (0.55, 0.35) 0.510 -> 0.552 | (0.55, 0.30) 0.490 -> 0.624 | (0.50, 0.45) 0.523 -> 0.530 | (0.45, 0.40) 0.519 -> 0.542 |
| mamba | (0.70, 0.25) 0.634 -> 0.658 | (0.40, 0.10) 0.581 -> 0.637 | (0.80, 0.25) 0.562 -> 0.644 | (0.55, 0.25) 0.609 -> 0.642 | (0.40, 0.15) 0.534 -> 0.637 |

## 3. epocas elegidas (para el paso 5)

| modelo | mejor epoca por semilla (42..46) | mediana | elegida | control: argmax de la curva media | pasos por epoca (ent. / ent.+val.) | epocas con los mismos pasos | cap. 5: mejor epoca (60 fijas) |
|---|---|---|---|---|---|---|---|
| cfc | 75, 77, 32, 43, 57 | 57 | 57 | 32 (de 52 comunes) | 8 / 9 | 50.7 | 26, 40, 60, 10, 39 |
| gru | 53, 15, 5, 11, 22 | 15 | 15 | 20 (de 25 comunes) | 58 / 65 | 13.4 | 52, 56, 51, 42, 55 |
| lstm | 67, 17, 29, 5, 10 | 17 | 17 | 5 (de 25 comunes) | 58 / 65 | 15.2 | 21, 47, 48, 59, 58 |
| mamba | 56, 43, 43, 17, 12 | 43 | 43 | 29 (de 32 comunes) | 58 / 65 | 38.4 | 43, 53, 47, 30, 35 |

guardado en `resultados/v2/ajuste/epocas_elegidas.json`. regla: mediana de la mejor epoca de las 5 semillas. la curva media solo se puede comparar hasta la epoca en que paro la semilla mas corta (parada temprana).

## 4. comparacion con el cap. 5 (validacion, umbrales 0.5)

| modelo | cap. 5 registrado (media 5 semillas) | cap. 5 con metas v2 | cap. 5 ensamble, metas v2 | v2 elegida, 5 semillas | v2 ensamble 0.5 | v2 umbral comun (cv grupo) | v2 - cap. 5 (metas v2) |
|---|---|---|---|---|---|---|---|
| cfc | 0.5394 | 0.5391 +- 0.0193 | 0.5392 | 0.5445 +- 0.0140 | 0.5546 | 0.4927 | +0.0055 |
| gru | 0.6136 | 0.6138 +- 0.0352 | 0.6721 | 0.5886 +- 0.0230 | 0.5665 | 0.5900 | -0.0252 |
| lstm | 0.5447 | 0.5446 +- 0.0378 | 0.5690 | 0.5316 +- 0.0438 | 0.5661 | 0.5425 | -0.0130 |
| mamba | 0.5632 | 0.5633 +- 0.0384 | 0.5977 | 0.5842 +- 0.0348 | 0.6058 | 0.5743 | +0.0209 |

- cap. 5 registrado: el valor de `configuracion_final.json` y de `umbral.json` (mamba: `mamba_busqueda/B_lr0.003`); se reproduce exacto en las 20 corridas con las metas anteriores (`analisis/control_cap5.json`).
- cap. 5 con metas v2: las mismas salidas congeladas del cap. 5 medidas con las metas de validacion v2 (3 videos tienen segundos de referencia distintos entre v1 y v2: 18471085-uhd_3840_2160_24fps.mp4, 2099424839.mp4, 2271869938.mp4). es la comparacion justa.
- mismos videos de validacion con fuego que en el cap. 5: si; cambia el conjunto de entrenamiento (particion v2).

## 5. error del tiempo al peligro (mae en s, validacion, fotogramas con tau valido)

| modelo | semillas 42..46 | ensamble (media en log(1 + tau)) |
|---|---|---|
| cfc | 36.3, 35.2, 34.3, 34.1, 36.2 | 34.1 |
| gru | 28.2, 41.8, 45.3, 41.2, 24.3 | 31.8 |
| lstm | 37.2, 44.6, 34.3, 55.1, 53.3 | 48.4 |
| mamba | 39.8, 100.1, 673.5, 50.6, 87.7 | 41.3 |

## 6. perdida de entrenamiento negativa (ponderacion de kendall)

la perdida total es `sum_i exp(-s_i) L_i + s_i` con `s_i = log_var` aprendido (nivel, riesgo, tau). para cada tarea el minimo en `s_i` es `1 + ln L_i` (con `s_i = ln L_i`), que es negativo cuando `L_i < 1/e = 0.368`. no es un error: el termino `s_i` no tiene cota inferior.

- corridas del ajuste con al menos una epoca de perdida de entrenamiento negativa: cfc 0 de 17, gru 9 de 9, lstm 2 de 8, mamba 9 de 9. historiales del cap. 5 con epocas negativas: cfc 0 de 35, gru 36 de 36, lstm 0 de 3, mamba 7 de 12.
- en la mejor epoca de las 43 corridas, el termino mas bajo es el de riesgo en 43, el de nivel en 0 y el de tau en 0. la perdida de riesgo de entrenamiento en esa epoca va de 0.128 a 0.359 en gru, lstm y mamba (cfc: 0.318 a 0.428). corridas con la perdida total negativa en la mejor epoca: 8. detalle en `analisis/perdida_kendall.csv`.
- no cambia ninguna decision: la epoca se elige con el f1 de escena de validacion y la configuracion con el f1 final de validacion; el valor de la perdida no se usa.

## 7. tiempo total

- 43 corridas (27 de la rejilla con la semilla 42 y 16 de las semillas 43 a 46): 3.29 h de computo (suma de `s_total`).
- reloj: de 2026-12-06 06:01:00 a 2026-12-06 09:22:53 = 3.36 h, incluida la pausa del primer fallo y el relanzamiento.
- fallos: 2 (gru_l32_t0.003_u64_f1_s42 intento 1 codigo 3221226505; mamba_l32_t0.003_u128_f1.5_s42 intento 1 codigo 1); en los dos la corrida se repitio desde la epoca 1 y termino bien.

