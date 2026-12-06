# fase 3, paso 5: modelos finales (entrenamiento + validacion) y umbral de alerta recalibrado

fecha: 2026-12-06. ninguna de las dos pruebas se uso ni se proceso. generado con `python resultados/v2/entrenar_final_v2.py resumen`.

decisiones del usuario: umbrales de coral 0.5/0.5; resultado principal = media y desviacion de las 5 semillas; ensamble como fila extra; epocas = las de epocas_elegidas.json tal cual.

## entrenamiento

| corrida | configuracion | epocas | pasos (por epoca) | tasa final | perdida final (nivel / riesgo / tau) | min |
|---|---|---|---|---|---|---|
| gru_s42 | `gru_l32_t0.003_u64_f1` | 15 | 975 (65) | 2.89e-03 | 0.1121 (0.6256 / 0.2207 / 0.4151) | 0.2 |
| gru_s43 | `gru_l32_t0.003_u64_f1` | 15 | 975 (65) | 2.89e-03 | 0.1831 (0.6645 / 0.2406 / 0.3740) | 0.2 |
| gru_s44 | `gru_l32_t0.003_u64_f1` | 15 | 975 (65) | 2.89e-03 | 0.0781 (0.6280 / 0.2261 / 0.3805) | 0.2 |
| gru_s45 | `gru_l32_t0.003_u64_f1` | 15 | 975 (65) | 2.89e-03 | 0.3146 (0.7064 / 0.2536 / 0.3784) | 0.2 |
| gru_s46 | `gru_l32_t0.003_u64_f1` | 15 | 975 (65) | 2.89e-03 | 0.0165 (0.6399 / 0.2201 / 0.3532) | 0.2 |
| lstm_s42 | `lstm_l32_t0.001_u64_f1.5` | 17 | 1105 (65) | 9.51e-04 | 1.4288 (1.1775 / 0.3499 / 0.4846) | 0.2 |
| lstm_s43 | `lstm_l32_t0.001_u64_f1.5` | 17 | 1105 (65) | 9.51e-04 | 1.4530 (1.0679 / 0.3214 / 0.7063) | 0.2 |
| lstm_s44 | `lstm_l32_t0.001_u64_f1.5` | 17 | 1105 (65) | 9.51e-04 | 1.2594 (1.0464 / 0.3172 / 0.5246) | 0.2 |
| lstm_s45 | `lstm_l32_t0.001_u64_f1.5` | 17 | 1105 (65) | 9.51e-04 | 0.9575 (1.0689 / 0.3062 / 0.2536) | 0.2 |
| lstm_s46 | `lstm_l32_t0.001_u64_f1.5` | 17 | 1105 (65) | 9.51e-04 | 1.1400 (1.0288 / 0.3195 / 0.4619) | 0.2 |
| cfc_s42 | `cfc_l256_t0.001_u64_f1.5` | 57 | 513 (9) | 5.39e-04 | 1.5712 (1.1739 / 0.3316 / 0.4406) | 5.4 |
| cfc_s43 | `cfc_l256_t0.001_u64_f1.5` | 57 | 513 (9) | 5.39e-04 | 1.5506 (1.1854 / 0.3465 / 0.4092) | 5.6 |
| cfc_s44 | `cfc_l256_t0.001_u64_f1.5` | 57 | 513 (9) | 5.39e-04 | 1.4083 (1.1449 / 0.3449 / 0.3395) | 5.7 |
| cfc_s45 | `cfc_l256_t0.001_u64_f1.5` | 57 | 513 (9) | 5.39e-04 | 1.4944 (1.2016 / 0.3288 / 0.3716) | 5.8 |
| cfc_s46 | `cfc_l256_t0.001_u64_f1.5` | 57 | 513 (9) | 5.39e-04 | 1.5344 (1.2357 / 0.3433 / 0.3706) | 5.9 |
| mamba_s42 | `mamba_l32_t0.003_u128_f1` | 43 | 2795 (65) | 2.15e-03 | -0.5553 (0.5104 / 0.1879 / 0.2619) | 6.2 |
| mamba_s43 | `mamba_l32_t0.003_u128_f1` | 43 | 2795 (65) | 2.15e-03 | -0.3216 (0.4797 / 0.1799 / 0.3939) | 6.1 |
| mamba_s44 | `mamba_l32_t0.003_u128_f1` | 43 | 2795 (65) | 2.15e-03 | -0.5067 (0.4494 / 0.1667 / 0.3944) | 6.1 |
| mamba_s45 | `mamba_l32_t0.003_u128_f1` | 43 | 2795 (65) | 2.15e-03 | -0.5840 (0.4706 / 0.1678 / 0.3398) | 6.1 |
| mamba_s46 | `mamba_l32_t0.003_u128_f1` | 43 | 2795 (65) | 2.15e-03 | -0.7295 (0.4387 / 0.1570 / 0.3407) | 6.1 |

tiempo de computo: 1.02 h (suma de `s_total`).

## umbral de alerta (conformal por video, riesgo maximo, 51 videos de calibracion sin fuego o controlados)

| modelo | semillas 42..46, alfa 0.1 | media +- desv | semillas 42..46, alfa 0.05 | media +- desv | ensamble 0.1 / 0.05 | cap. 5 con los mismos 51 videos, media 0.1 / 0.05 |
|---|---|---|---|---|---|---|
| gru | 0.6680, 0.4672, 0.6167, 0.7873, 0.4726 | 0.6024 +- 0.1215 | 0.9739, 0.9961, 0.9833, 0.9817, 0.9955 | 0.9861 +- 0.0085 | 0.4485 / 0.9823 | 0.8510 / 0.9981 |
| lstm | 0.6417, 0.7027, 0.8756, 0.7829, 0.5799 | 0.7165 +- 0.1041 | 0.9266, 0.9356, 0.9733, 0.9426, 0.9326 | 0.9421 +- 0.0164 | 0.5254 / 0.9385 | 0.6418 / 0.9823 |
| cfc | 0.8265, 0.7289, 0.7200, 0.5131, 0.8109 | 0.7199 +- 0.1118 | 0.9583, 0.9562, 0.9703, 0.9109, 0.9505 | 0.9492 +- 0.0202 | 0.6714 / 0.9444 | 0.7532 / 0.9339 |
| mamba | 0.8582, 0.9893, 0.8859, 0.9686, 0.9944 | 0.9393 +- 0.0563 | 0.9920, 0.9944, 0.9973, 0.9985, 0.9985 | 0.9961 +- 0.0026 | 0.7343 / 0.9472 | 0.9750 / 0.9999 |

- lista: los 52 videos de calibracion del cap. 5 menos 1686569285.mp4 (decision del 2026-12-05).
- regla (igual que el cap. 5): puntaje = riesgo maximo del video (0 si el video no tiene secuencias); umbral = puntaje numero ceil((n + 1)(1 - alfa)) en orden creciente.
- alfa principal 0.1 y secundario 0.05, factor de desactivacion 0.8 y permanencia de 2 s (configuracion congelada del cap. 5); la alerta se evalua en el paso 6.
- ensamble: riesgo medio de las 5 semillas por fotograma y el mismo procedimiento.

## para el paso 6

- pesos en `datos_ampliacion/v2/final/corridas/<modelo>_s<semilla>/final.pt`; umbrales en `resultados/v2/final/umbrales.json`.
- en el tiempo al peligro reportar tambien la mediana del error, ademas del mae (pedido del usuario por los valores extremos de mamba).

