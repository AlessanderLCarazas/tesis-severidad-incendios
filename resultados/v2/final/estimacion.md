# fase 3, paso 5: preparacion del entrenamiento final y la recalibracion

fecha: 2026-12-06. ninguna de las dos pruebas se uso ni se proceso. no se lanzo el entrenamiento final.

## decisiones del usuario (2026-12-06)

- umbrales de corte de coral 0.5 / 0.5.
- resultado principal: media y desviacion de las 5 semillas; el ensamble va como fila extra.
- epocas: las de `resultados/v2/ajuste/epocas_elegidas.json` tal cual (cfc 57, gru 15, lstm 17, mamba 43).
- para el paso 6: en el tiempo al peligro reportar tambien la mediana del error, ademas del mae, por los valores extremos de mamba.

## que se entrena

script: `resultados/v2/entrenar_final_v2.py` (nuevo; no se modifico ningun script anterior). todo en cuda.

| modelo | configuracion | epocas | pasos por epoca | pasos totales | plan coseno (t_max) | pesos de nivel (ctrl / inc / incontr.) |
|---|---|---|---|---|---|---|
| gru | `gru_l32_t0.003_u64_f1` | 15 | 65 | 975 | 120 epocas = 7800 pasos | 0.4897 / 3.9540 / 1.4183 |
| lstm | `lstm_l32_t0.001_u64_f1.5` | 17 | 65 | 1105 | 7800 pasos | 0.4897 / 5.9310 / 1.4183 |
| cfc | `cfc_l256_t0.001_u64_f1.5` | 57 | 9 | 513 | 1080 pasos | 0.4897 / 5.9310 / 1.4183 |
| mamba | `mamba_l32_t0.003_u128_f1` | 43 | 65 | 2795 | 7800 pasos | 0.4897 / 3.9540 / 1.4183 |

- 5 semillas por modelo (42 a 46): 20 corridas. sin parada temprana: se guarda el modelo de la ultima epoca (`final.pt`).
- todo lo demas igual que en el paso 4: adamw, decaimiento 1e-3, recorte 1.0, dropout 0.2, tope de peso 5.0, muestreo uniforme por video, variante completa, perdidas coral + riesgo + huber de log(1 + tau) con ponderacion de kendall.
- pesos de nivel: la misma regla del cap. 5 (`min(1 / (3 f_k), 5)` y despues el factor del incipiente) con las frecuencias de entrenamiento + validacion (0.6807 / 0.0843 / 0.2350; solo entrenamiento: 0.6871 / 0.0852 / 0.2277).

## datos

- `datos_ampliacion/escena_v2/entrenamiento_validacion.npz` (modo `unir`): entrenamiento v2 (776 videos, 947 secuencias, 265 276 fotogramas, 1842 ventanas) + validacion (74 videos, 110 secuencias, 30 301 fotogramas, 208 ventanas) = 850 videos, 1057 secuencias, 295 577 fotogramas, 2050 ventanas. sha256 en `union.json`.
- normalizacion: la del paso 4, ajustada solo con el entrenamiento v2 (la validacion ya estaba normalizada con ella). no se recalcula, asi que calibracion y pruebas usan la misma.
- controles de la union (todos bien, en `union.json`): fotogramas, secuencias y ventanas iguales a los de los dos archivos de origen; ningun video en los dos; los pesos de nivel calculados con solo el entrenamiento son iguales a los de `metricas.json` del paso 4 en los 4 modelos.

## recalibracion del umbral de alerta

- lista: los 52 videos de calibracion del cap. 5 (sin fuego o controlados) menos `1686569285.mp4` (decision del 2026-12-05) = 51 videos. ninguno tiene grupo de escena en entrenamiento ni en validacion.
- regla igual al cap. 5 (`entrenar_cap5.py`): puntaje = riesgo maximo del video (0 si no tiene secuencias); umbral = puntaje numero ceil((n + 1)(1 - alfa)) en orden creciente; alfa 0.1 (principal) y 0.05.
- se calcula para cada semilla y para el ensamble (riesgo medio de las 5 semillas por fotograma).
- control (en `control.json`): con las salidas guardadas del cap. 5 y sus 52 videos, la funcion reproduce exactamente los 20 umbrales registrados (cfc, gru, lstm y mamba, semillas 42 a 46). con los 51 videos, esos 20 umbrales del cap. 5 quedan iguales: sacar `1686569285.mp4` no cambia el umbral de ningun modelo del cap. 5.

## control pendiente (corre solo al inicio del comando)

- gru `gru_l32_t0.003_u64_f1`, semilla 42, solo el entrenamiento, 15 epocas, plan de 120 epocas: las perdidas de las 15 epocas y el f1 de escena en validacion de la epoca 15 tienen que ser iguales a los del paso 4. si no dan igual, el comando se detiene sin entrenar nada.
- no se pudo correr ahora: habia 0.78 gb de memoria comprometida libre (menos de 3.5 gb).

## tiempo estimado

con los tiempos por epoca medidos en el paso 4 (5 semillas de la configuracion elegida), escalados por los pasos por epoca de entrenamiento + validacion (65 / 58 y 9 / 8), mas carga, inferencia en los 48 375 fotogramas de calibracion y arranque.

| parte | por corrida | 5 semillas |
|---|---|---|
| control (gru, 15 epocas) | 21 s | - |
| gru, 15 epocas | 23 s | 1.9 min |
| lstm, 17 epocas | 24 s | 2.0 min |
| cfc, 57 epocas | 6.0 min | 30.2 min |
| mamba, 43 epocas | 6.3 min | 31.4 min |
| total | | 65 a 67 min |

## comando (lo lanza el usuario)

```
python resultados/v2/entrenar_final_v2.py todo
```

- antes de cada corrida mide la memoria comprometida libre (registro en `memoria.jsonl`); si hay menos de 3.5 gb se detiene con un aviso.
- si una corrida falla, la repite sola hasta 2 veces mas (15 s de pausa); cada fallo queda en `fallos.jsonl` y el texto de cada corrida en `datos_ampliacion/v2/final/registros/<modelo>_s<semilla>.txt`.
- si se corta o se detiene por memoria: repetir el mismo comando. salta las corridas que ya tienen `metricas.json` y repite desde la epoca 1 la que quedo a medias.
- al final escribe `umbrales.json`, `resumen.json` y `resumen.md` (tambien con `python resultados/v2/entrenar_final_v2.py resumen`).
- salida: `resultados/v2/final/corridas/<modelo>_s<semilla>/` (`metricas.json`, `historial.csv`, `umbral.json`) y `datos_ampliacion/v2/final/corridas/<modelo>_s<semilla>/` (`final.pt`, `salidas_calibracion.npz`).
