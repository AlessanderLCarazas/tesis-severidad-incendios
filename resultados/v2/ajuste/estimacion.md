# fase 3, paso 4: preparacion del ajuste

fecha: 2026-12-05. solo validacion; ninguna de las dos pruebas se uso ni se proceso. no se lanzo el ajuste completo.

## controles

- vectores: `python resultados/v2/vectores_v2.py --control <carpeta temporal>` arma los vectores con la particion anterior y da `entrenamiento.npz`, `validacion.npz`, `calibracion.npz`, `normalizacion.json` y `normalizacion_contexto.json` identicos a `runs_fuego/escena_v2/` y `resultados/escena_v2/`.
- entrenamiento: `python resultados/v2/ajuste.py control` entrena la gru del cap. 5 (lote 32, tasa 3e-3, factor de incipiente 2.0, 64 unidades, semilla 42, 60 epocas, sin parada temprana) con los datos anteriores y reproduce `resultados/cap5/entrenamientos/control/gru_s42`: f1 de escena igual en las 60 epocas (diferencia maxima 0.0), mejor epoca 52 en los dos, f1 final en validacion 0.6411 en los dos. resultado en `control_cap5.json`.

## vectores de la particion v2

ver `resultados/v2/escena/resumen.md`: entrenamiento 776 videos con secuencias (de 782), 265 276 fotogramas, 1842 ventanas; validacion y calibracion con los mismos videos y fotogramas que en el cap. 5. normalizacion ajustada solo con el entrenamiento nuevo. datos en `datos_ampliacion/escena_v2/`.

## configuraciones (semilla 42)

27 configuraciones (`python resultados/v2/ajuste.py plan`):

- cfc: lote 256, tasa 1e-3, 3e-3 y 1e-2, unidades 64 y 128, factor de incipiente 1.0 y 1.5 (12), mas la del cap. 5 (lote 32, tasa 1e-3, 64 unidades, factor 1.0).
- gru: la del cap. 5 (lote 32, tasa 3e-3, 64 unidades, factor 2.0) y lote 32, tasa 3e-3, unidades 64 y 128, factor 1.0 y 1.5 (5 en total).
- lstm: la del cap. 5 (lote 32, tasa 1e-3, 64 unidades, factor 1.0) y lote 32, tasa 1e-3, unidades 64 y 128, factor 1.0 y 1.5 (4 en total, porque la del cap. 5 coincide con una de la rejilla).
- mamba: la del cap. 5 (lote 32, tasa 3e-3, 64 unidades, factor 2.0) y lote 32, tasa 3e-3, unidades 64 y 128, factor 1.0 y 1.5 (5 en total).
- fijos como en el cap. 5: dropout 0.2, decaimiento 1e-3, recorte 1.0, tope de peso 5.0, histeresis 2 s, variante completa. todo en cuda.
- parada temprana: hasta 120 epocas; la epoca se elige por el f1 de escena en validacion suavizado con 3 epocas (como en el cap. 5) y se para cuando pasan 20 epocas sin mejorar ese maximo. plan de tasa coseno con t_max = 120 epocas.
- eleccion por modelo: mayor f1 final en validacion (por segundo, con histeresis de 2 s, umbrales 0.5, referencia de la ia) con la semilla 42; desempate por f1 suavizado y luego menos parametros. queda en `eleccion.json`.
- despues, la configuracion elegida de cada modelo se entrena con las semillas 43, 44, 45 y 46.

## tiempo medido por epoca (2 epocas, datos v2, cuda)

| caso | s de entrenamiento por epoca | s de validacion por epoca | pasos por epoca | memoria gpu max (mib) |
|---|---|---|---|---|
| cfc lote 256, 64 unidades | 4.5 | 1.5 | 8 | 456 |
| cfc lote 256, 128 unidades | 4.6 | 1.5 | 8 | 686 |
| cfc lote 32, 64 unidades (cap. 5) | 31.4 | 1.6 | 58 | 208 |
| gru lote 32, 64 unidades | 0.9 | 0.1 | 58 | 696 |
| gru lote 32, 128 unidades | 0.9 | 0.1 | 58 | 1254 |
| lstm lote 32, 64 unidades | 0.9 | 0.1 | 58 | 852 |
| lstm lote 32, 128 unidades | 1.1 | 0.1 | 58 | 1648 |
| mamba lote 32, 64 unidades | 4.2 | 0.2 | 58 | 1716 |
| mamba lote 32, 128 unidades | 7.6 | 0.3 | 58 | 3322 |

sobrecarga fija por corrida (arranque, carga de datos, inferencia en validacion y guardado): de 5.5 a 6.5 s (medida con gru, cfc y mamba).

## estimacion del tiempo total

no se sabe de antemano en que epoca para cada corrida; se calculan tres escenarios con los tiempos medidos.

| escenario | rejilla (27 corridas) | semillas (16 corridas) | total |
|---|---|---|---|
| todas paran en la epoca 40 | 1.65 h | 0.58 a 0.75 h | 2.2 a 2.4 h |
| todas paran en la epoca 80 | 3.25 h | 1.13 a 1.47 h | 4.4 a 4.7 h |
| todas llegan a 120 epocas | 4.84 h | 1.68 a 2.19 h | 6.5 a 7.0 h |

- el rango de las semillas depende de si la cfc elegida tiene 64 o 128 unidades y la mamba 64 o 128.
- si la elegida de la cfc fuera la del cap. 5 (lote 32), las semillas tardarian 1.94, 3.86 o 5.77 h en esos escenarios (en vez de 0.58 a 2.19 h).
- la corrida mas larga es la cfc del cap. 5: 33 s por epoca, hasta 66 min.

## comando (lo lanza el usuario)

```
python resultados/v2/ajuste.py todo
```

- corre la rejilla con la semilla 42, guarda `eleccion.json` y entrena las semillas 43 a 46 de la elegida de cada modelo.
- antes de cada corrida mide la memoria comprometida libre (registro en `memoria.jsonl`); si hay menos de 3.5 gb se detiene con un aviso.
- salida: `resultados/v2/ajuste/corridas/<corrida>/` (`metricas.json`, `historial.csv`) y `datos_ampliacion/v2/ajuste/corridas/<corrida>/` (`mejor.pt`, `salidas_validacion.npz`).
- si se corta (o se detiene por memoria): repetir el mismo comando. salta las corridas que ya tienen `metricas.json` y repite desde la epoca 1 la que quedo a medias.
- con `--sin_semillas` corre solo la rejilla.
