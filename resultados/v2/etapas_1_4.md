# fase 3, paso 2: etapas 1 a 4 de los videos nuevos

fecha: 2026-12-05. no se entreno nada. no se uso ninguna prueba para decidir.

## que videos

- lista: `datos_ampliacion/fase3/lista_etapas_1_4.csv` (610 videos, columnas `archivo, clase, conjunto, duracion_s, ancho, alto`), sacada de `datos_ampliacion/fase2/reparto.csv`.
- son los 570 de la fase 1 (400 con fuego y 170 sin fuego) mas los 40 sin fuego de la prueba nueva (decision a + c de la fase 1: los 170 sin fuego van a entrenamiento y la prueba nueva toma 40 sin fuego de origenes de la prueba actual).

| conjunto | con fuego | sin fuego | total |
|---|---|---|---|
| entrenamiento | 300 | 170 | 470 |
| prueba nueva | 100 | 40 | 140 |
| total | 400 | 210 | 610 |

- comprobado: los 610 existen en `real_video/real_video/fire` o `non_fire`, todos tienen metadatos, ninguno esta en `resultados/excluidos.csv` y ninguno estaba ya en `runs_fuego/descriptores_v3/procesados.csv`.
- duracion: 3.17 h de video (481 hasta 720p con 1.92 h, 75 en 1080p con 1.01 h, 54 de mas de 1080p con 0.23 h). los 40 sin fuego de la prueba nueva suman 0.10 h.

## configuracion

- `descriptores_v3.py` con todos sus valores por defecto (los mismos de la corrida de los 603 videos del 2026-11-12, que se lanzo con `python descriptores_v3.py`), sin reduccion del fotograma: 10 fps, yolov8s `runs_fuego/fasdd_v8s_full/weights/best.pt`, conf 0.1, conf_alta 0.25, img 640, bytetrack `dt_tope2_cmc` con `dt_max 2.0`, camara con mascara fuego, factor_humo 2.0, min_humo 0.2, conf_humo 0.25, ventana 3.0, mediana 1.0, min_duracion 1.0, cortes con t_alto 0.85, t_bajo 0.65, separacion 1.0, grilla 64x36.
- el unico cambio del script desde esa corrida (commit `8b4c65f`) es la opcion `--sin_compensacion`, que viene apagada; con ella apagada el codigo hace lo mismo.
- control: se reprocesaron 2 videos de la corrida anterior (`11925055_1920_1080_25fps.mp4`, 1920x1080, con fuego; `1926400076_clip_001.mp4`, 640x360, sin fuego) en una carpeta temporal. `descriptores.csv` (715 filas), `fotogramas.csv` (242), `cortes.csv` (0) y `resumen.csv` (2) quedaron identicos fila por fila a los de `runs_fuego/descriptores_v3/`.

## comando (lo lanza el usuario)

```
python descriptores_v3.py --lista datos_ampliacion/fase3/lista_etapas_1_4.csv --salida datos_ampliacion/descriptores_v3
```

- salida: `datos_ampliacion/descriptores_v3/` (`descriptores.csv`, `fotogramas.csv`, `cortes.csv`, `resumen.csv`, `procesados.csv`). `runs_fuego/descriptores_v3/` no se toca.
- tiempo estimado: de 1.7 a 2.2 h. 1.66 h con los ritmos por resolucion de la corrida de los 603 (0.323, 0.727 y 1.332 s de proceso por s de video hasta 720p, en 1080p y de mas de 1080p); 2.15 h con su ritmo global (6.22 h para 9.15 h de video = 0.680).
- si se corta: repetir el mismo comando. lee `procesados.csv`, quita las filas del video que quedo a medias y sigue con los pendientes (en la corrida de los 603 se comprobo que el resultado queda identico byte a byte al de una corrida sin corte).

## resultado de la corrida

- la lanzo el usuario el 2026-12-05 (archivos de salida escritos entre las 15:33 y las 17:10). 610 videos en 1.62 h de proceso (suma de la columna `segundos` de `procesados.csv`), un poco menos que la estimacion de 1.7 a 2.2 h, porque el ritmo hasta 720p fue menor que en la corrida de los 603.
- ritmo por resolucion (s de proceso por s de video): 0.281 hasta 720p (481 videos), 0.734 en 1080p (75), 1.466 de mas de 1080p (54); global 0.511.
- revision de la salida:
  - `procesados.csv`: 610 filas, 610 videos distintos, 0 faltantes y 0 que no esten en la lista.
  - `fotogramas.csv`: 113 406 filas de los 610 videos; `resumen.csv`: 610 filas; `descriptores.csv`: 197 541 filas de 408 videos y 7 162 trayectorias; `cortes.csv`: 58 cortes en 16 videos editados.
  - para cada video, las muestras y las filas de `procesados.csv` coinciden con las filas de `fotogramas.csv` y `descriptores.csv` (0 diferencias).
  - videos sin ninguna fila de descriptores (sin trayectoria de fuego de al menos el minimo): 161 de los 170 sin fuego de entrenamiento, los 40 sin fuego de la prueba nueva y 1 con fuego de la prueba nueva. de la prueba nueva solo se cuentan filas; no se miro nada mas.
  - videos editados (con cortes): 13 con fuego y 1 sin fuego de entrenamiento, 1 con fuego y 1 sin fuego de la prueba nueva.
