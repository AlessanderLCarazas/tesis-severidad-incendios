# paquete para reescribir los cap. 4 y 5 con los resultados de la fase 3

fecha: 2026-12-06. armado a partir de los archivos que se citan en cada seccion; ningun numero sale de otro lado. no compara con el cap. 5 anterior: todo lo de aqui es el sistema nuevo (particion v2, fuga corregida, modelos reentrenados).

## 0. reglas que siguen todos los numeros

- una sola referencia de evaluacion: las etiquetas de la ia. ningun cuadro, figura ni nota usa etiquetas humanas.
- las dos pruebas se evaluaron una sola vez, con modelos, umbrales, decision y metricas fijados y declarados antes (seccion 7). ninguna prueba se uso para decidir nada.
- resultado principal: media +- desviacion de 5 semillas (42 a 46); el ensamble (promedio por fotograma de las 5 semillas) va como fila extra. las ablaciones usan 3 semillas (42 a 44).
- ic 95 %: bootstrap de videos, 1000 remuestreos, semilla 42. holm al 5 % dentro de la familia de la ia de cada experimento.
- nivel por segundo: nivel por fotograma con los umbrales de coral 0.5 / 0.5, histeresis de 2 s y mayoria de los fotogramas de cada segundo; un segundo sin fotogramas cuenta como controlado.
- ewt = t_inc - t_alerta (segundos): positivo = la alerta llega antes del paso a incontrolado; negativo = despues.
- numeracion supuesta (confirmarla en overleaf): cuadro 4.3, cuadros 5.4 y 5.5, figura 5.1, cuadro 5.6, figura 5.2, cuadro 5.7, cuadro 5.8.

## 1. archivos para la tesis

todos en `resultados/v2/tesis/`. los .tex son solo el `tabular` (como los del cap. 5), con coma decimal, tildes y mayusculas; el cuadro 5.8 trae dos `tabular` en el mismo archivo.

| cuadro o figura | archivo | lo genera |
|---|---|---|
| cuadro 4.3 (datos de cada etapa) | `cuadro_4_3.tex` | `resultados/v2/cuadros_tesis_v2.py` |
| cuadro 5.4 (nivel) | `cuadro_5_4_prueba_anterior_sin_fuga.tex`, `cuadro_5_4_prueba_nueva.tex` | `resultados/v2/cuadros_tesis_v2.py` |
| cuadro 5.5 (alerta) | `cuadro_5_5_prueba_anterior_sin_fuga.tex`, `cuadro_5_5_prueba_nueva.tex` | `resultados/v2/cuadros_tesis_v2.py` |
| figura 5.1 (map contra tiou) | `figura_5_1_prueba_anterior_sin_fuga.pdf`, `figura_5_1_prueba_nueva.pdf` (y .png) | `resultados/v2/cuadros_tesis_v2.py` |
| cuadro 5.6 (ablaciones) | `cuadro_5_6.tex` | `resultados/v2/tesis_ablacion_robustez_figlib.py` |
| figura 5.2 (fotogramas quitados) | `figura_5_2.pdf` (y .png) | `resultados/v2/tesis_ablacion_robustez_figlib.py` |
| cuadro 5.7 (costo por paso del modelo temporal) | `cuadro_5_7.tex` | `resultados/v2/holm_costo_v2.py costo` |
| cuadro 5.8 (figlib) | `cuadro_5_8.tex` (dos `tabular`: (a) alerta y (b) detector por imagen) | `resultados/v2/tesis_ablacion_robustez_figlib.py` |
| holm entre modelos (texto, sin cuadro) | `holm_modelos.md` y `holm_modelos.json` | `resultados/v2/holm_costo_v2.py holm` |

- cuadro 5.6: columnas gru y cfc en la prueba anterior sin fuga y en la prueba nueva (antes eran referencia ia y humana). el `$^{*}$` marca las diferencias significativas con holm; poner en la leyenda: "* significativa con holm sobre las 40 comparaciones".
- figura 5.2: dos paneles (prueba anterior sin fuga y prueba nueva), f1 macro contra el porcentaje de fotogramas quitados, linea = media de 5 semillas, banda = +- 1 desviacion. los 4 modelos, sin reentrenar.
- cuadro 5.7: mismas columnas que `e12_costo.tex` del cap. 5 (modelo, parametros, cpu y gpu, mediana y p95 en ms).
- cuadro 5.8: el cap. 5 no tenia .tex de figlib; se armo con el mismo estilo. un solo archivo con dos `tabular` uno debajo del otro, cada uno con su rotulo en letra pequena: "(a) Alertas del sistema en las secuencias de FIgLib" y "(b) Detector por imagen" (separados con `\par\medskip`). se usa con `\input{cuadro_5_8}` dentro de un solo `table` con `\centering` y una sola leyenda que explique (a) y (b). la parte del detector es la misma imagen por imagen que antes (no depende del modelo temporal).
- `cuadro_5_8_detector.tex` (de una version anterior de este paquete) ya no se usa ni se genera: su contenido esta en la parte (b) de `cuadro_5_8.tex`.

## 2. etiquetado (cap. 4)

fuentes: `datos_ampliacion/fase1/protocolo_etiquetado.md`, `datos_ampliacion/fase2/estado_etiquetado.md`, `datos_ampliacion/fase2/resumen_etiquetado.md`, `resultados/v2/reetiquetado.md`, `resultados/v2/particion/particion.csv` (columna `version_ia`).

### protocolo (v2)

- modelo: claude sonnet 5.5 (`claude-sonnet-5-5`), en subagentes nuevos de claude code, sin contexto previo, con el agente `anotador_severidad` (`.claude/agents/anotador_severidad.md`), que solo tiene las herramientas `Read` y `Write`. la temperatura no se puede fijar (limitacion): por eso se guardan el prompt y todas las respuestas crudas.
- prompt fijo: `prompts/prompt_severidad_v2.txt`. para la ampliacion, la copia `datos_ampliacion/prompts/prompt_severidad_v2.txt` solo cambia las rutas de salida y agrega `datos_ampliacion/` a la lista de carpetas prohibidas (verificado con `diff`: 3 lineas distintas, ninguna de definiciones ni reglas).
- niveles: controlado (la llama queda en su fuente, tamano estable), incipiente (sale de su fuente o crece sostenido, un solo objeto o superficie reducida), incontrolado (varios objetos o superficie extensa, o humo denso en gran parte de la escena).
- reglas: nivel inicial = nivel en la primera foto util; un cambio cuenta solo si se mantiene al menos 2 s; los niveles solo suben (se puede ir directo de controlado a incontrolado); tramo util = primera y ultima foto con fuego visible; `descartar` si no hay fuego real, es animacion o no se puede juzgar.
- pasada 1: 48 fotos por video, uniformes en el tiempo, en dos tiras de 24 (6 x 4, 320 px de ancho, numero de foto y tiempo impresos). lotes de 10 videos barajados con semilla 42.
- pasada 2 (precision del instante): para cada cambio con separacion mayor de 1 s entre fotos de la pasada 1, una foto cada 0.5 s alrededor del cambio (maximo 24). se usa el instante de la pasada 2 si la ia ve el cambio; si no, el de la pasada 1.
- controles: cada json lleva el modelo y una prueba de lectura (tiempos de fotos concretas, tolerancia 0.1 s); el `tiempos.csv` sale de la carpeta del proyecto mientras corren los subagentes; ningun subagente escribio fuera de su carpeta de respuestas.
- los videos sin fuego no se etiquetan: su nivel es la clase del dataset (sin fuego, riesgo 0).

### etiquetas de la ampliacion (400 videos de fuego nuevos)

- pasada 1: 41 lotes, 401 respuestas validas (400 del reparto y 1 que salio del reparto y no se usa), 0 fallas. de 67 200 a 86 200 tokens y de 62 a 127 s por subagente en los lotes de 10 (el lote 41, de 1 video: 26 500 tokens y 19 s).
- pasada 2: 7 cambios marcados en la pasada 1; 3 con separacion <= 1 s (queda el instante de la pasada 1) y 4 con tira densa; la ia vio el cambio en los 4.
- respuestas crudas: `datos_ampliacion/ia_crudo_v2/` (y `precision/`); etiquetas: `datos_ampliacion/etiquetas_ia_ampliacion.csv`.

| tipo segun la ia | entrenamiento | prueba nueva | total |
|---|---|---|---|
| controlado | 193 | 71 | 264 |
| controlado a incipiente | 1 | 1 | 2 |
| incipiente | 18 | 8 | 26 |
| incipiente a incontrolado | 4 | 1 | 5 |
| incontrolado | 81 | 17 | 98 |
| descartado | 3 | 2 | 5 |
| total | 300 | 100 | 400 |

- videos con algun cambio de nivel: 7 de 395 no descartados.

### reetiquetado de los videos con etiqueta v1

- 135 videos de entrenamiento (96), validacion (19) y calibracion (20) tenian etiqueta del protocolo v1 (24 fotos, sin pasada 2); se reetiquetaron con el protocolo v2. cambian de tipo 4 (todos de entrenamiento); ninguno de validacion ni de calibracion; ningun video gana ni pierde un cambio de nivel.

### version de la etiqueta por conjunto (videos de fuego)

| conjunto | protocolo v2 | v2, reetiquetado | v2, ampliacion | protocolo v1 |
|---|---|---|---|---|
| entrenamiento | 112 | 75 | 297 | 0 |
| validacion | 28 | 19 | 0 | 0 |
| calibracion | 25 | 20 | 0 | 0 |
| prueba anterior (102) | 30 | 0 | 0 | 40 |
| prueba nueva | 0 | 0 | 98 | 0 |

- la prueba anterior conserva sus etiquetas (las metas son identicas a las de `resultados/particion/metas.csv`): 40 de sus videos de fuego tienen la etiqueta del protocolo v1 (24 fotos). es una limitacion que hay que declarar.

## 3. particion y fuga corregida (cap. 4)

fuentes: `resultados/v2/particion/resumen.md`, `datos_ampliacion/fase1/resumen_fase1.md`, `datos_ampliacion/fase2/revision_particion_actual.md`, `resultados/fuga/particion_corregida.md`, `resultados/fuga/prueba_excluidos.csv`.

### videos nuevos

- dataset: 1 711 videos de fuego y 757 sin fuego. sin etiquetar al empezar la ampliacion: 1 322 de fuego y 542 sin fuego.
- exclusiones antes de elegir: 33 copias exactas (sha-256), 3 de la misma serie o canal que prueba o validacion, y los sin fuego de origenes que ya estaban en prueba (81), calibracion (76) o validacion (48).
- elegidos: 400 de fuego (todos de al menos 5 s, 400 grupos de origen distintos, 2.61 h; prioridad a los que la curva de area marca como posibles crecimientos) y 170 sin fuego (86 origenes, 0.45 h).
- reparto: 300 de fuego y los 170 sin fuego a entrenamiento; 100 de fuego (de origen nuevo, sin familia de nombre) a la prueba nueva. los 40 sin fuego de la prueba nueva salen de origenes de la prueba anterior (no habia sin fuego de origen nuevo); no tocan entrenamiento, validacion ni calibracion.
- etapas 1 a 4 de los 610 videos (570 + 40): `descriptores_v3.py` con la configuracion de siempre, 1.62 h de proceso para 3.17 h de video (`resultados/v2/etapas_1_4.md`).

### fuga

- revision a ojo de los pares con id cercano de la particion anterior: 74 pares de 61 videos en 19 series. entrenamiento / prueba: 32 pares (6 misma escena, 21 mismo evento, 2 misma sesion, 3 dudosos); otros conjuntos: 42 pares (4, 30, 5, 2 dudosos y 1 solo id). pares de fuga (confirmados y dudosos): 73, en 18 grupos con 60 videos.
- correccion: salen del entrenamiento 28 videos (pasan a `excluido`); validacion, calibracion y prueba no cambian.
- prueba anterior sin fuga: se quitan 16 videos que tienen un par confirmado o dudoso en entrenamiento o validacion (`resultados/fuga/prueba_excluidos.csv`): quedan 86 (54 con fuego y 32 sin fuego).
- grupos de escena v2: 928, por union transitiva del grupo de origen, el origen de `metadatos_videos.csv` y 145 pares con veredicto misma escena, mismo evento, misma sesion o dudoso. al juntar los videos nuevos no aparece ningun grupo nuevo entre entrenamiento y los demas conjuntos.
- grupos que quedan entre conjuntos (ninguno toca el entrenamiento): calibracion / validacion 2 (grupos 157 y 752); calibracion o validacion / videos excluidos de la prueba anterior 5 (no cuentan: esos videos ya estan fuera de la prueba sin fuga); prueba anterior / prueba nueva 28 (solo videos sin fuego: 28 de la anterior y los 40 de la nueva; las dos son pruebas).
- decision (2026-12-05): `1686569285.mp4` sigue en calibracion pero no calibra el umbral, porque comparte grupo de escena con un video de validacion y el modelo final se entrena con entrenamiento + validacion. por eso el umbral usa 51 videos y no 52. el grupo 752 se deja (veredicto directo entre sus dos videos: solo id).

### particion v2

| conjunto | videos | con fuego | sin fuego | grupos de escena | horas |
|---|---|---|---|---|---|
| entrenamiento | 782 | 484 | 298 | 598 | 7.39 |
| validacion | 75 | 47 | 28 | 63 | 0.84 |
| calibracion | 72 | 45 | 27 | 71 | 1.34 |
| prueba anterior (completa) | 102 | 70 | 32 | 96 | 1.42 |
| prueba nueva | 138 | 98 | 40 | 125 | 0.76 |

- entrenamiento: 315 videos de la particion anterior y 467 nuevos. prueba anterior sin fuga: 86 videos.

| tipo segun la ia | entrenamiento | validacion | calibracion | prueba nueva |
|---|---|---|---|---|
| sin fuego | 298 | 28 | 27 | 40 |
| controlado | 299 | 25 | 25 | 71 |
| incipiente | 36 | 4 | 4 | 8 |
| incontrolado | 119 | 12 | 11 | 17 |
| controlado a incipiente | 1 | 0 | 0 | 1 |
| controlado a incontrolado | 3 | 1 | 1 | 0 |
| incipiente a incontrolado | 26 | 5 | 4 | 1 |

- las dos pruebas (fuente: `resultados/v2/prueba/metricas.json`, `pruebas`):

| prueba | con fuego | sin fuego | controlados | pasan a incontrolado durante el video | segundos controlado / incipiente / incontrolado |
|---|---|---|---|---|---|
| anterior sin fuga | 54 | 32 | 27 | 19 | 1 336 / 1 287 / 1 478 |
| nueva | 98 | 40 | 71 | 1 | 1 510 / 145 / 692 |

- consecuencia para la redaccion: en la prueba nueva el incipiente es escaso (145 s, 6 % de los segundos) y solo 1 video pasa a incontrolado, asi que el ewt de la prueba nueva descansa en 1 video. la prueba anterior sin fuga es la que mide el adelanto de la alerta (19 videos).

## 4. vectores de escena y normalizacion (cap. 4)

fuente: `resultados/v2/escena/resumen.md`, `resultados/v2/robustez/resultados.md` (fracciones sin quitar).

- misma construccion de siempre: detecciones con confianza 0.25, edad minima 1.0 s, trayectoria larga de al menos 10 fotogramas, tramos de menos de 10 fotogramas descartados, ventanas de 300 fotogramas con paso 150; 34 columnas por fotograma y contexto de 6 (`s_k, rot, tx, ty, inliers, dt_k`).
- normalizacion (recorte en los percentiles 1 y 99 y estandarizacion) ajustada solo con el entrenamiento: 265 276 fotogramas de 776 videos.

| conjunto | videos con secuencias | secuencias | fotogramas | controlado | incipiente | incontrolado | sin trayectoria | ventanas |
|---|---|---|---|---|---|---|---|---|
| entrenamiento | 776 | 947 | 265 276 | 93 501 | 27 778 | 138 336 | 57 017 | 1 842 |
| validacion | 74 | 110 | 30 301 | 12 492 | 3 041 | 14 199 | 6 496 | 208 |
| calibracion | 71 | 82 | 48 375 | 11 833 | 10 565 | 25 265 | 7 092 | 311 |
| prueba anterior (102 videos) | 100 | 140 | 51 076 | | | | | |
| prueba nueva | 138 | 139 | 27 316 | | | | | |

## 5. ajuste en validacion (cap. 4)

fuentes: `resultados/v2/ajuste/punto_control_3.md`, `eleccion.json`, `epocas_elegidas.json`, `diagnostico_f1.json`.

- todo se mide en validacion: 47 videos con fuego, 2 757 s, 35 grupos de escena (el grupo 818 tiene 1 520 s, el 55 %). f1 macro por segundo, histeresis de 2 s, umbrales 0.5. entrenamiento solo con el conjunto de entrenamiento, semilla 42, parada temprana.
- rejilla (lote l, tasa t, unidades u, factor del peso de incipiente f): 13 configuraciones de cfc, 5 de gru, 4 de lstm y 5 de mamba. regla: mayor f1 final con la semilla 42 (desempate: f1 suavizado y luego menos parametros).

| modelo | configuracion elegida | parametros | f1 final s42 | 5 semillas, umbrales 0.5 | f1 por clase (ctrl / inc / incontr., media 5 semillas) | epocas elegidas |
|---|---|---|---|---|---|---|
| cfc | lote 256, tasa 0.001, 64 unidades, factor 1.5 | 46 133 | 0.5630 | 0.5445 +- 0.0140 | 0.718 / 0.111 / 0.805 | 57 |
| gru | lote 32, tasa 0.003, 64 unidades, factor 1 | 19 829 | 0.6240 | 0.5886 +- 0.0230 | 0.744 / 0.202 / 0.819 | 15 |
| lstm | lote 32, tasa 0.001, 64 unidades, factor 1.5 | 26 293 | 0.6161 | 0.5316 +- 0.0438 | 0.655 / 0.196 / 0.743 | 17 |
| mamba | lote 32, tasa 0.003, 128 unidades, factor 1 | 121 845 | 0.6337 | 0.5842 +- 0.0348 | 0.682 / 0.257 / 0.814 | 43 |

- epocas: mediana de la mejor epoca de las 5 semillas (cfc 75, 77, 32, 43, 57; gru 53, 15, 5, 11, 22; lstm 67, 17, 29, 5, 10; mamba 56, 43, 43, 17, 12).
- umbrales de coral: se probo un par comun (u1, u2) por modelo en una rejilla de 0.10 a 0.90 (289 pares). con validacion cruzada por grupos de escena (5 pliegues) no mejora a 0.5: diferencia (cv grupo menos 0.5) cfc -0.0628 [-0.1733, -0.0221], gru -0.0066 [-0.0672, +0.0169], lstm +0.0050 [-0.0276, +0.0230], mamba -0.0095 [-0.0311, +0.0168] (bootstrap por grupos, 2000 remuestreos). decision del usuario: umbrales 0.5 / 0.5; resultado principal = media de 5 semillas; ensamble como fila extra.
- metricas complementarias en validacion (solo referencia, no se usaron para elegir): f1 binario (controlado contra propagacion) gru 0.789 +- 0.017, lstm 0.719 +- 0.047, cfc 0.746 +- 0.027, mamba 0.753 +- 0.038; f1 de propagacion gru 0.834, lstm 0.783, cfc 0.774, mamba 0.824.

## 6. entrenamiento final y umbral de alerta (cap. 4)

fuentes: `resultados/v2/final/resumen.md`, `resultados/v2/final/corridas/<corrida>/metricas.json`, `resultados/v2/final/umbrales.json`.

- datos: union de entrenamiento + validacion, 850 videos con secuencias y 2 050 ventanas (`datos_ampliacion/escena_v2/entrenamiento_validacion.npz`); plan coseno de 120 epocas cortado en las epocas elegidas; gpu.
- 20 corridas (4 modelos x 5 semillas), 1.02 h de computo en total. pesos en `datos_ampliacion/v2/final/corridas/<modelo>_s<semilla>/final.pt`.

| modelo | epocas | pasos (por epoca) | minutos por corrida |
|---|---|---|---|
| gru | 15 | 975 (65) | 0.2 |
| lstm | 17 | 1 105 (65) | 0.2 |
| cfc | 57 | 513 (9) | 5.4 a 5.9 |
| mamba | 43 | 2 795 (65) | 6.1 a 6.2 |

- umbral de alerta: prediccion conformal a nivel de video con los 51 videos de calibracion sin fuego o controlados; puntaje = riesgo maximo del video (0 si no tiene secuencias); umbral = puntaje numero ceil((n + 1)(1 - alfa)) en orden creciente. alfa principal 0.1 y secundario 0.05.

| modelo | alfa 0.1, semillas 42 a 46 | media +- desv | alfa 0.05, media +- desv | ensamble 0.1 / 0.05 |
|---|---|---|---|---|
| gru | 0.6680, 0.4672, 0.6167, 0.7873, 0.4726 | 0.6024 +- 0.1215 | 0.9861 +- 0.0085 | 0.4485 / 0.9823 |
| lstm | 0.6417, 0.7027, 0.8756, 0.7829, 0.5799 | 0.7165 +- 0.1041 | 0.9421 +- 0.0164 | 0.5254 / 0.9385 |
| cfc | 0.8265, 0.7289, 0.7200, 0.5131, 0.8109 | 0.7199 +- 0.1118 | 0.9492 +- 0.0202 | 0.6714 / 0.9444 |
| mamba | 0.8582, 0.9893, 0.8859, 0.9686, 0.9944 | 0.9393 +- 0.0563 | 0.9961 +- 0.0026 | 0.7343 / 0.9472 |

- decision (fija): umbrales de coral 0.5 / 0.5, histeresis de 2 s, alerta con factor de desactivacion 0.8 y permanencia de 2 s.

## 7. metricas declaradas antes de la prueba (cap. 4)

fuente: `resultados/v2/final/metricas_declaradas.md` (en el commit `76448b9`, 2026-12-06 12:22).

- se fijo antes de procesar ninguna prueba: los 20 modelos (sha-256 de cada `final.pt`), `umbrales.json` (sha-256 `5036d28c...6926`), la decision, las metricas y las dos pruebas. `resultados/v2/evaluar_prueba_v2.py` no procesa ninguna prueba si la declaracion no esta en un commit, y se detiene si un archivo no coincide con su sha-256.
- metrica principal: f1 macro de 3 niveles por segundo con ic 95 %.
- metricas complementarias declaradas: f1 binario por segundo (controlado contra propagacion = incipiente + incontrolado, promedio de las 2 clases) y f1 de propagacion (f1 de la clase propagacion en esa matriz). se agregan porque la alerta responde a controlado contra propagacion y el incipiente es escaso y ambiguo.
- resto: f1 por clase y exactitud; kappa lineal con ic; map de segmentos con tiou 0.3, 0.5 y 0.7; falsas alarmas en videos sin fuego y en controlados; ewt (mediana, alertas antes del cambio y videos sin alerta); ece y brier; error del tiempo al peligro (mae y mediana).
- regla: los resultados de la prueba no cambian nada de lo anterior; se reportan todos.

## 8. resultados en las dos pruebas (cap. 5)

fuentes: `resultados/v2/prueba/metricas.json` (cfc, gru, lstm y mamba; seccion `fase3`) y `resultados/v2/tesis/referencias_v2.json` (referencias). cuadros 5.4 y 5.5 y figura 5.1 en `resultados/v2/tesis/`.

### 8.1 nivel por segundo, prueba anterior sin fuga (54 videos con fuego, 4 101 s)

| modelo | f1 macro [ic 95 %] | kappa lineal [ic 95 %] | f1 binario [ic 95 %] | f1 de propagacion [ic 95 %] | f1 ctrl / inc / incontr. | exactitud | map tiou 0.3 / 0.5 / 0.7 |
|---|---|---|---|---|---|---|---|
| cfc | 0.463 +- 0.011 [0.392, 0.520] | 0.368 +- 0.012 [0.240, 0.486] | 0.633 +- 0.014 [0.544, 0.721] | 0.682 +- 0.025 [0.581, 0.764] | 0.585 / 0.164 / 0.640 | 0.516 +- 0.014 | 0.320 / 0.234 / 0.154 |
| gru | 0.481 +- 0.046 [0.407, 0.547] | 0.358 +- 0.042 [0.230, 0.485] | 0.668 +- 0.028 [0.572, 0.753] | 0.742 +- 0.045 [0.645, 0.819] | 0.594 / 0.283 / 0.567 | 0.499 +- 0.030 | 0.332 / 0.248 / 0.181 |
| lstm | 0.459 +- 0.027 [0.399, 0.504] | 0.314 +- 0.028 [0.194, 0.419] | 0.607 +- 0.022 [0.526, 0.683] | 0.684 +- 0.057 [0.590, 0.754] | 0.530 / 0.255 / 0.592 | 0.480 +- 0.014 | 0.275 / 0.161 / 0.102 |
| mamba | 0.513 +- 0.032 [0.433, 0.584] | 0.406 +- 0.036 [0.274, 0.533] | 0.687 +- 0.033 [0.606, 0.762] | 0.763 +- 0.040 [0.675, 0.830] | 0.610 / 0.317 / 0.612 | 0.524 +- 0.025 | 0.361 / 0.258 / 0.169 |
| cfc ensamble | 0.503 [0.436, 0.560] | 0.409 [0.276, 0.527] | 0.647 [0.555, 0.733] | 0.693 [0.595, 0.773] | 0.601 / 0.235 / 0.671 | 0.543 | 0.302 / 0.235 / 0.169 |
| gru ensamble | 0.483 [0.392, 0.566] | 0.377 [0.226, 0.523] | 0.690 [0.578, 0.783] | 0.758 [0.644, 0.839] | 0.622 / 0.264 / 0.562 | 0.499 | 0.340 / 0.255 / 0.191 |
| lstm ensamble | 0.478 [0.407, 0.529] | 0.346 [0.210, 0.464] | 0.620 [0.527, 0.705] | 0.702 [0.599, 0.781] | 0.537 / 0.271 / 0.625 | 0.490 | 0.279 / 0.182 / 0.104 |
| mamba ensamble | 0.524 [0.434, 0.609] | 0.430 [0.281, 0.573] | 0.695 [0.593, 0.792] | 0.759 [0.653, 0.842] | 0.632 / 0.314 / 0.627 | 0.539 | 0.407 / 0.296 / 0.193 |
| gradient boosting | 0.467 [0.391, 0.554] | 0.315 [0.203, 0.438] | | | | | - / 0.186 / - |
| regresion logistica | 0.488 [0.406, 0.567] | 0.300 [0.163, 0.429] | | | | | - / 0.133 / - |
| regla sin aprendizaje | 0.389 [0.302, 0.476] | 0.177 [0.036, 0.344] | | | | | - / 0.232 / - |
| clase mayoritaria | 0.177 [0.122, 0.216] | 0.000 [0.000, 0.000] | | | | | - / 0.091 / - |

### 8.2 nivel por segundo, prueba nueva (98 videos con fuego, 2 347 s)

| modelo | f1 macro [ic 95 %] | kappa lineal [ic 95 %] | f1 binario [ic 95 %] | f1 de propagacion [ic 95 %] | f1 ctrl / inc / incontr. | exactitud | map tiou 0.3 / 0.5 / 0.7 |
|---|---|---|---|---|---|---|---|
| cfc | 0.538 +- 0.017 [0.386, 0.641] | 0.556 +- 0.045 [0.206, 0.766] | 0.692 +- 0.026 [0.464, 0.842] | 0.681 +- 0.016 [0.326, 0.875] | 0.702 / 0.102 / 0.811 | 0.660 +- 0.027 | 0.526 / 0.499 / 0.453 |
| gru | 0.600 +- 0.027 [0.486, 0.648] | 0.670 +- 0.069 [0.388, 0.794] | 0.777 +- 0.053 [0.636, 0.851] | 0.757 +- 0.043 [0.484, 0.887] | 0.797 / 0.150 / 0.854 | 0.723 +- 0.054 | 0.462 / 0.426 / 0.377 |
| lstm | 0.525 +- 0.019 [0.383, 0.617] | 0.519 +- 0.026 [0.188, 0.722] | 0.640 +- 0.048 [0.431, 0.781] | 0.652 +- 0.025 [0.326, 0.844] | 0.627 / 0.128 / 0.821 | 0.598 +- 0.053 | 0.482 / 0.450 / 0.352 |
| mamba | 0.559 +- 0.032 [0.410, 0.626] | 0.571 +- 0.064 [0.235, 0.738] | 0.711 +- 0.041 [0.545, 0.800] | 0.692 +- 0.034 [0.378, 0.852] | 0.730 / 0.140 / 0.807 | 0.658 +- 0.040 | 0.388 / 0.344 / 0.272 |
| cfc ensamble | 0.545 [0.374, 0.665] | 0.560 [0.201, 0.790] | 0.690 [0.455, 0.846] | 0.681 [0.324, 0.874] | 0.699 / 0.117 / 0.818 | 0.663 | 0.548 / 0.529 / 0.504 |
| gru ensamble | 0.604 [0.493, 0.653] | 0.688 [0.395, 0.810] | 0.782 [0.636, 0.856] | 0.758 [0.475, 0.890] | 0.806 / 0.130 / 0.875 | 0.729 | 0.474 / 0.429 / 0.404 |
| lstm ensamble | 0.502 [0.328, 0.608] | 0.484 [0.149, 0.717] | 0.618 [0.408, 0.774] | 0.638 [0.310, 0.836] | 0.598 / 0.113 / 0.795 | 0.571 | 0.515 / 0.471 / 0.387 |
| mamba ensamble | 0.560 [0.385, 0.649] | 0.565 [0.206, 0.759] | 0.707 [0.525, 0.822] | 0.690 [0.360, 0.863] | 0.724 / 0.154 / 0.803 | 0.657 | 0.434 / 0.392 / 0.351 |
| gradient boosting | 0.548 [0.359, 0.681] | 0.505 [0.152, 0.779] | | | | | - / 0.493 / - |
| regresion logistica | 0.558 [0.382, 0.679] | 0.494 [0.134, 0.772] | | | | | - / 0.464 / - |
| regla sin aprendizaje | 0.700 [0.532, 0.808] | 0.740 [0.437, 0.858] | | | | | - / 0.379 / - |
| clase mayoritaria | 0.152 [0.053, 0.230] | 0.000 [0.000, 0.000] | | | | | - / 0.063 / - |

### 8.3 alerta, tiempo al peligro y calibracion (alfa 0.1)

prueba anterior sin fuga (32 sin fuego, 27 controlados, 19 pasan a incontrolado):

| modelo | falsas alarmas sin fuego | falsas alarmas en controlados | propagacion con alerta | ewt mediana (s) | alerta antes del cambio (de 19) | sin alerta (de 19) | ece | brier | error de tau: mae / mediana (s) |
|---|---|---|---|---|---|---|---|---|---|
| cfc | 0.000 | 0.126 +- 0.038 | 0.785 +- 0.064 | -0.8 +- 8.4 | 7.4 +- 3.5 | 3.6 +- 1.5 | 0.096 +- 0.020 | 0.647 +- 0.005 | 19.5 +- 0.2 / 16.9 +- 0.4 |
| gru | 0.000 | 0.096 +- 0.038 | 0.785 +- 0.054 | -5.0 +- 3.3 | 6.0 +- 1.1 | 3.6 +- 1.2 | 0.182 +- 0.050 | 0.628 +- 0.051 | 19.3 +- 1.7 / 16.4 +- 1.5 |
| lstm | 0.000 | 0.163 +- 0.038 | 0.748 +- 0.043 | -11.7 +- 1.1 | 4.6 +- 1.0 | 4.4 +- 0.8 | 0.106 +- 0.037 | 0.621 +- 0.025 | 20.8 +- 1.6 / 17.7 +- 1.8 |
| mamba | 0.000 | 0.126 +- 0.038 | 0.844 +- 0.043 | -1.1 +- 6.6 | 7.8 +- 3.2 | 2.2 +- 0.7 | 0.237 +- 0.045 | 0.649 +- 0.053 | 33.8 +- 17.7 / 18.3 +- 0.9 |
| cfc ensamble | 0.000 | 0.111 | 0.815 | -10.45 | 6 | 3 | 0.071 | 0.636 | 18.9 / 16.3 |
| gru ensamble | 0.000 | 0.111 | 0.852 | -7.40 | 7 | 2 | 0.140 | 0.592 | 19.2 / 16.7 |
| lstm ensamble | 0.000 | 0.185 | 0.815 | -10.10 | 5 | 3 | 0.081 | 0.602 | 21.3 / 18.1 |
| mamba ensamble | 0.000 | 0.111 | 0.889 | -0.50 | 9 | 1 | 0.150 | 0.571 | 20.2 / 17.0 |
| gradient boosting | 0.000 | 0.222 | | +0.3 | | | 0.214 | | |
| regresion logistica | 0.000 | 0.037 | | -12.7 | | | 0.132 | | |
| regla sin aprendizaje | 0.094 | 0.037 | | -29.0 | | | | | |

prueba nueva (40 sin fuego, 71 controlados, 1 pasa a incontrolado):

| modelo | falsas alarmas sin fuego | falsas alarmas en controlados | propagacion con alerta | ewt mediana (s) | alerta antes del cambio (de 1) | sin alerta (de 1) | ece | brier | error de tau: mae / mediana (s) |
|---|---|---|---|---|---|---|---|---|---|
| cfc | 0.015 +- 0.030 | 0.090 +- 0.046 | 0.733 +- 0.043 | -2.5 +- 0.3 | 0.0 | 0.4 | 0.111 +- 0.035 | 0.358 +- 0.020 | 23.5 +- 11.5 / 27.8 +- 14.7 |
| gru | 0.000 | 0.177 +- 0.051 | 0.815 +- 0.052 | -3.1 +- 0.7 | 0.0 | 0.4 | 0.122 +- 0.017 | 0.305 +- 0.060 | 14.9 +- 3.7 / 17.1 +- 4.1 |
| lstm | 0.000 | 0.076 +- 0.033 | 0.711 +- 0.049 | -2.8 (una corrida con alerta) | 0.0 | 0.8 | 0.181 +- 0.021 | 0.390 +- 0.017 | 6.1 +- 4.0 / 6.1 +- 3.6 |
| mamba | 0.000 | 0.104 +- 0.019 | 0.696 +- 0.054 | -4.4 +- 0.7 | 0.0 | 0.4 | 0.128 +- 0.033 | 0.410 +- 0.055 | 3.5 +- 1.2 / 3.7 +- 1.5 |
| cfc ensamble | 0.000 | 0.085 | 0.741 | -2.77 | 0 | 0 | 0.106 | 0.352 | 16.6 / 19.6 |
| gru ensamble | 0.000 | 0.268 | 0.852 | -3.07 | 0 | 0 | 0.127 | 0.275 | 14.4 / 16.8 |
| lstm ensamble | 0.000 | 0.169 | 0.815 | -2.87 | 0 | 0 | 0.137 | 0.373 | 5.1 / 5.4 |
| mamba ensamble | 0.000 | 0.141 | 0.741 | -4.07 | 0 | 0 | 0.072 | 0.347 | 3.3 / 3.6 |
| gradient boosting | 0.000 | 0.099 | | -2.4 | | | 0.124 | | |
| regresion logistica | 0.000 | 0.042 | | - | | | 0.064 | | |
| regla sin aprendizaje | 0.125 | 0.028 | | - | | | | | |

- el error de tau de la prueba nueva sale de 1 video (el unico que pasa a incontrolado).
- con alfa 0.05 (secundario), prueba anterior sin fuga: falsas alarmas sin fuego 0 en los 4 modelos; en controlados cfc 0.007 +- 0.015, gru 0.015 +- 0.018, lstm 0.000, mamba 0.089 +- 0.038; propagacion con alerta cfc 0.356 +- 0.130, gru 0.422 +- 0.130, lstm 0.393 +- 0.098, mamba 0.756 +- 0.060; ewt mediana cfc -43.7 +- 37.6, gru -36.3 +- 24.6, lstm -28.0 +- 13.8, mamba -7.1 +- 2.3 s.

### 8.4 holm entre modelos (misma familia del cap. 5, solo referencia de la ia)

fuentes: `resultados/v2/tesis/holm_modelos.md` y `holm_modelos.json`; script `resultados/v2/holm_costo_v2.py holm`.

- familia (decidida por el usuario el 2026-12-06): las mismas comparaciones pareadas entre modelos del cap. 5 (bloque "fase F, 5 semillas y Mamba"): gru - cfc, gru - gradient boosting, mamba - gru y mamba - cfc, en f1 macro y kappa lineal, dentro de cada prueba. con una sola referencia (ia) y dos pruebas son 16 comparaciones (8 por prueba).
- metodo (el mismo del cap. 5): bootstrap pareado por video, los dos modelos con los mismos remuestreos (1000, semilla 42); cada modelo temporal con sus 5 semillas promediadas en cada remuestreo, gradient boosting con su unica corrida; p bilateral con aproximacion normal; holm al 5 %.
- holm principal: sobre las 16. como chequeo, holm dentro de cada prueba (8): cambia los p pero no el resultado.
- controles: las 20 corridas de cada prueba reproducen `resultados/v2/prueba/metricas.json` (460 valores por prueba, diferencia 0); gradient boosting reproduce `referencias_v2.json` (21 valores por prueba, diferencia 0); los puntos e ic de f1 y kappa de los 5 modelos son los de los cuadros 5.4 (diferencia 0).
- resultado: **0 de 16 significativas con holm** (0 de 8 en cada prueba con holm dentro de la prueba).

| prueba | comparacion | metrica | x | y | diferencia x - y [ic 95 %] | p | p holm (16) | p holm (8, dentro de la prueba) |
|---|---|---|---|---|---|---|---|---|
| anterior sin fuga | gru - cfc | f1 | 0.481 | 0.463 | +0.018 [-0.037, +0.069] | 0.507 | 1.000 | 1.000 |
| anterior sin fuga | gru - gradient boosting | f1 | 0.481 | 0.467 | +0.014 [-0.067, +0.091] | 0.725 | 1.000 | 1.000 |
| anterior sin fuga | mamba - gru | f1 | 0.513 | 0.481 | +0.032 [-0.025, +0.081] | 0.241 | 1.000 | 1.000 |
| anterior sin fuga | mamba - cfc | f1 | 0.513 | 0.463 | +0.050 [-0.011, +0.109] | 0.103 | 1.000 | 0.821 |
| anterior sin fuga | gru - cfc | kappa | 0.358 | 0.368 | -0.010 [-0.102, +0.083] | 0.828 | 1.000 | 1.000 |
| anterior sin fuga | gru - gradient boosting | kappa | 0.358 | 0.315 | +0.044 [-0.066, +0.159] | 0.468 | 1.000 | 1.000 |
| anterior sin fuga | mamba - gru | kappa | 0.406 | 0.358 | +0.047 [-0.033, +0.123] | 0.235 | 1.000 | 1.000 |
| anterior sin fuga | mamba - cfc | kappa | 0.406 | 0.368 | +0.038 [-0.047, +0.122] | 0.380 | 1.000 | 1.000 |
| nueva | gru - cfc | f1 | 0.600 | 0.538 | +0.062 [-0.027, +0.143] | 0.171 | 1.000 | 0.907 |
| nueva | gru - gradient boosting | f1 | 0.600 | 0.548 | +0.052 [-0.082, +0.177] | 0.440 | 1.000 | 1.000 |
| nueva | mamba - gru | f1 | 0.559 | 0.600 | -0.041 [-0.094, -0.006] | 0.065 | 0.980 | 0.458 |
| nueva | mamba - cfc | f1 | 0.559 | 0.538 | +0.021 [-0.074, +0.081] | 0.602 | 1.000 | 1.000 |
| nueva | gru - cfc | kappa | 0.670 | 0.556 | +0.114 [-0.038, +0.245] | 0.151 | 1.000 | 0.907 |
| nueva | gru - gradient boosting | kappa | 0.670 | 0.505 | +0.165 [-0.061, +0.350] | 0.169 | 1.000 | 0.907 |
| nueva | mamba - gru | kappa | 0.571 | 0.670 | -0.099 [-0.193, -0.034] | 0.017 | 0.274 | 0.137 |
| nueva | mamba - cfc | kappa | 0.571 | 0.556 | +0.015 [-0.151, +0.111] | 0.826 | 1.000 | 1.000 |

- x e y son las medias de las 5 semillas (gradient boosting: una corrida), las mismas de las secciones 8.1 y 8.2.
- antes de corregir, 2 de 16 ic no contienen el cero: mamba - gru en la prueba nueva, en f1 y en kappa (gru mejor que mamba). con holm no queda ninguna. en f1 el ic (percentil) no contiene el cero pero el p normal es 0.065: la distribucion bootstrap de esa diferencia es asimetrica; se reportan los dos tal como salen.
- lectura literal: en ninguna de las dos pruebas hay una diferencia entre modelos que sobreviva a holm. el orden de los modelos cambia de una prueba a otra (mamba arriba en la anterior sin fuga, gru arriba en la nueva).
- `holm_ia.json` (16 comparaciones de la fase 3 contra el cap. 5 anterior, 0 significativas) queda solo como registro; no es la familia de este capitulo.

## 9. ablaciones (cuadro 5.6)

fuentes: `resultados/v2/ablaciones/resultados.md` y `resultados.json`; script `resultados/v2/ablaciones_v2.py`.

- gru y cfc con la configuracion elegida y sus epocas (15 y 57), entrenados con entrenamiento + validacion como los modelos finales, semillas 42 a 44; se quita una pieza a la vez y se recalibra el umbral de alerta con los mismos 51 videos. 60 entrenamientos, 3.28 h de computo (suma de `s_total`).
- sistema completo = modelos finales con las semillas 42 a 44 (por eso su f1 difiere un poco del de 5 semillas: gru prueba anterior 0.479 +- 0.055 contra 0.481 +- 0.046).
- control: la variante completa con semilla 42 entrenada con el script de ablaciones da los mismos pesos, salidas de calibracion y umbral que los modelos finales (gru y cfc, diferencia 0). el sistema completo reproduce `metricas.json` (138 valores por prueba, diferencia 0).
- variantes (entradas: 34 columnas y contexto de 6 en el sistema completo):
  - a. sin contexto de camara en la compuerta: la compuerta solo recibe dt (contexto 1);
  - b. dt constante de 0.1 s;
  - c. sin compuerta;
  - d. umbral de alerta fijo 0.5 (sin reentrenar; no cambia el nivel, solo la alerta);
  - e. sin cada grupo de descriptores: deteccion (d1, quedan 32 columnas), tamano y crecimiento (d2 a d4, 28), posicion y movimiento (d5 a d7, 28), comportamiento en el tiempo (d8 y d9, 30), humo (d10 a d12, 28), escena (d13, 32), estadisticas de deteccion del fotograma (30).
  - f. sin compensacion de camara: no se corrio (requiere reprocesar los videos).
- diferencia = f1 macro de la variante menos el del sistema completo (media de 3 semillas), ic pareado; holm sobre 40 comparaciones (10 variantes x 2 modelos x 2 pruebas, f1 macro, referencia de la ia).

| variante | gru anterior sin fuga | gru nueva | cfc anterior sin fuga | cfc nueva |
|---|---|---|---|---|
| sistema completo (f1) | 0.479 +- 0.055 | 0.600 +- 0.034 | 0.464 +- 0.014 | 0.529 +- 0.002 |
| a. sin contexto de camara | +0.009 [-0.024, +0.042] | +0.011 [-0.033, +0.051] | -0.028 [-0.064, +0.019] | +0.024 [-0.033, +0.079] |
| b. dt constante | -0.073 [-0.161, +0.001] | -0.027 [-0.069, +0.030] | -0.049 [-0.071, -0.021] * | +0.021 [-0.001, +0.044] |
| c. sin compuerta | -0.036 [-0.086, +0.011] | +0.009 [-0.030, +0.060] | -0.021 [-0.049, +0.010] | +0.027 [-0.003, +0.052] |
| d. umbral fijo 0.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| e. sin deteccion | +0.006 [-0.027, +0.043] | +0.009 [-0.022, +0.043] | -0.038 [-0.076, +0.008] | -0.005 [-0.038, +0.032] |
| e. sin tamano y crecimiento | -0.011 [-0.042, +0.023] | -0.018 [-0.048, +0.017] | -0.042 [-0.073, -0.005] | +0.024 [-0.007, +0.054] |
| e. sin posicion y movimiento | -0.026 [-0.092, +0.029] | -0.039 [-0.084, +0.006] | -0.021 [-0.061, +0.017] | +0.022 [-0.008, +0.056] |
| e. sin comportamiento en el tiempo | +0.000 [-0.043, +0.041] | -0.016 [-0.049, +0.021] | -0.026 [-0.049, -0.001] | +0.041 [+0.000, +0.082] |
| e. sin humo | +0.069 [+0.022, +0.120] | +0.009 [-0.052, +0.063] | -0.014 [-0.058, +0.052] | +0.025 [-0.008, +0.055] |
| e. sin escena | +0.018 [-0.014, +0.043] | -0.014 [-0.041, +0.012] | -0.037 [-0.055, -0.014] * | +0.035 [-0.007, +0.082] |
| e. sin estadisticas de deteccion del fotograma | +0.006 [-0.023, +0.035] | -0.018 [-0.040, +0.005] | -0.031 [-0.059, +0.002] | +0.022 [-0.032, +0.065] |

- holm: 2 de 40 significativas (*), las dos con cfc en la prueba anterior sin fuga: dt constante -0.049 (p de holm 0.0066) y sin escena -0.037 (p de holm 0.0149). sin corregir, 6 intervalos no incluyen el cero.
- lectura literal: en la prueba anterior sin fuga, a la cfc le hace falta el dt real y el descriptor de escena (d13); en la prueba nueva ninguna pieza cambia el f1 de forma significativa, y en la cfc casi todas las diferencias son positivas (ninguna sobrevive a holm). gru sin humo sube +0.069 en la prueba anterior (p de holm 0.226, no significativa).
- kappa: descriptivo, con su diferencia e ic para cada comparacion en `resultados.md` (por ejemplo, cfc dt constante en la prueba anterior -0.064 [-0.103, -0.021]).
- d. umbral fijo 0.5 contra el conformal (alfa 0.1, semillas 42 a 44):

| prueba | modelo | falsas alarmas sin fuego: conformal / fijo | en controlados: conformal / fijo | ewt mediana (s): conformal / fijo | antes del cambio: conformal / fijo | sin alerta: conformal / fijo |
|---|---|---|---|---|---|---|
| anterior sin fuga | gru | 0.000 / 0.000 (de 32) | 0.123 / 0.136 (de 27) | -3.6 / +0.1 | 6.3 / 8.3 de 19 | 3.3 / 3.3 |
| anterior sin fuga | cfc | 0.000 / 0.000 (de 32) | 0.111 / 0.296 (de 27) | -2.0 / +2.1 | 6.0 / 9.3 de 19 | 4.0 / 1.0 |
| nueva | gru | 0.000 / 0.000 (de 40) | 0.207 / 0.235 (de 71) | -2.1 / -2.0 | 0.0 / 0.0 de 1 | 0.7 / 0.7 |
| nueva | cfc | 0.000 / 0.058 (de 40) | 0.080 / 0.338 (de 71) | -2.5 / -2.2 | 0.0 / 0.0 de 1 | 0.3 / 0.0 |

- con el umbral fijo la cfc adelanta la alerta, pero sus falsas alarmas en controlados suben de 0.111 a 0.296 (prueba anterior) y de 0.080 a 0.338 (prueba nueva), y aparecen falsas alarmas sin fuego en la prueba nueva (0.058).

## 10. robustez: fotogramas quitados (figura 5.2)

fuentes: `resultados/v2/robustez/resultados.md` y `resultados.json`; script `resultados/v2/robustez_v2.py`.

- los 20 modelos finales sin reentrenar ni recalibrar. cada fotograma muestreado (salvo el primero) se quita con probabilidad 0.25, 0.5 o 0.75 (`descriptores_v3.py --quitar`, semilla 42 + crc32 del nombre); el dt real absorbe los huecos. prueba anterior: descriptores de `runs_fuego/robustez/`; prueba nueva: calculados ahora en `datos_ampliacion/v2/robustez/` (138 videos por fraccion).
- control: sin quitar, los vectores son iguales a los de la evaluacion principal, las salidas de los 20 modelos tienen diferencia 0 con las guardadas y las metricas reproducen `metricas.json` (380 valores por prueba, diferencia 0).

| prueba | quitado | fotogramas en secuencias | dt mediano (s) | dt percentil 95 (s) |
|---|---|---|---|---|
| anterior (102 videos) | 0 % | 51 076 | 0.100 | 0.120 |
| anterior | 25 % | 38 247 | 0.100 | 0.300 |
| anterior | 50 % | 25 488 | 0.167 | 0.500 |
| anterior | 75 % | 12 750 | 0.300 | 1.100 |
| nueva | 0 % | 27 316 | 0.100 | 0.125 |
| nueva | 25 % | 20 481 | 0.100 | 0.292 |
| nueva | 50 % | 13 681 | 0.125 | 0.500 |
| nueva | 75 % | 7 036 | 0.292 | 1.047 |

f1 macro (media +- desviacion de 5 semillas; caida = valor con fotogramas quitados menos sin quitar, ic pareado):

| prueba | modelo | 0 % | 25 % | 50 % | 75 % | caida al 75 % [ic 95 %] |
|---|---|---|---|---|---|---|
| anterior sin fuga | cfc | 0.463 +- 0.011 | 0.454 +- 0.012 | 0.457 +- 0.024 | 0.459 +- 0.049 | -0.004 [-0.036, +0.029] |
| anterior sin fuga | gru | 0.481 +- 0.046 | 0.456 +- 0.035 | 0.466 +- 0.036 | 0.409 +- 0.056 | -0.072 [-0.147, +0.003] |
| anterior sin fuga | lstm | 0.459 +- 0.027 | 0.452 +- 0.031 | 0.455 +- 0.035 | 0.448 +- 0.040 | -0.011 [-0.058, +0.033] |
| anterior sin fuga | mamba | 0.513 +- 0.032 | 0.457 +- 0.035 | 0.433 +- 0.057 | 0.379 +- 0.055 | -0.134 [-0.197, -0.063] * |
| nueva | cfc | 0.538 +- 0.017 | 0.529 +- 0.021 | 0.513 +- 0.019 | 0.506 +- 0.020 | -0.033 [-0.063, -0.002] |
| nueva | gru | 0.600 +- 0.027 | 0.579 +- 0.046 | 0.564 +- 0.054 | 0.510 +- 0.057 | -0.090 [-0.145, -0.018] |
| nueva | lstm | 0.525 +- 0.019 | 0.505 +- 0.027 | 0.490 +- 0.022 | 0.481 +- 0.028 | -0.044 [-0.071, -0.016] |
| nueva | mamba | 0.559 +- 0.032 | 0.597 +- 0.027 | 0.582 +- 0.022 | 0.552 +- 0.028 | -0.007 [-0.047, +0.049] |

caida relativa de f1 = (f1 sin quitar - f1 con quitados) / f1 sin quitar; diferencia = la del modelo menos la de la cfc (positiva = la cfc cae menos):

| prueba | comparacion | 25 % | 50 % | 75 % |
|---|---|---|---|---|
| anterior sin fuga | gru - cfc | +3.2 pp [-4.4, +11.5] | +1.8 pp [-9.5, +12.8] | +14.0 pp [+1.7, +25.9] |
| anterior sin fuga | lstm - cfc | -0.5 pp [-3.6, +3.1] | -0.5 pp [-5.1, +4.7] | +1.4 pp [-4.5, +8.8] |
| anterior sin fuga | mamba - cfc | +9.1 pp [+0.9, +18.3] | +14.4 pp [-0.5, +26.0] | +25.3 pp [+11.6, +36.2] * |
| nueva | gru - cfc | +1.8 pp [-4.8, +5.5] | +1.3 pp [-7.0, +6.0] | +8.8 pp [-2.3, +17.1] |
| nueva | lstm - cfc | +2.1 pp [-0.5, +5.8] | +2.0 pp [-2.7, +9.0] | +2.3 pp [-3.0, +8.2] |
| nueva | mamba - cfc | -8.5 pp [-19.8, -3.7] | -8.9 pp [-22.0, -1.7] | -4.8 pp [-17.7, +2.4] |

- holm sobre 42 comparaciones de f1 (24 caidas: 4 modelos x 3 fracciones x 2 pruebas; 18 caidas relativas frente a la cfc): 2 significativas (*), las dos de mamba al 75 % en la prueba anterior sin fuga (su caida, -0.134, y su caida relativa frente a la cfc, +25.3 pp). sin corregir, 15 intervalos no incluyen el cero. kappa: descriptivo.
- lectura literal: en la prueba anterior sin fuga la cfc no cae (-0.004 al 75 %) y mamba cae de forma significativa; en la prueba nueva todos caen un poco (cfc -0.033, gru -0.090, lstm -0.044 al 75 %, ninguna significativa con holm) y mamba no cae (sube al 25 % y 50 %).
- alerta con fotogramas quitados (alfa 0.1): las falsas alarmas sin fuego siguen en 0 en la prueba anterior para los 4 modelos y en todas las fracciones; en la prueba nueva solo la cfc tiene alguna (0.015 al 0 % y 25 %, 0.005 al 50 %, 0 al 75 %). la fraccion de videos en propagacion con alerta baja con los fotogramas quitados (prueba anterior al 75 %: cfc 0.659, gru 0.748, lstm 0.667, mamba 0.519). segundos sin ningun fotograma al 75 %: 255 de 4 101 (anterior) y 99 de 2 347 (nueva). tablas completas en `resultados.md`.

## 11. figlib (cuadro 5.8)

fuentes: `resultados/v2/figlib/resumen.md`, `resumen.json`, `diagnostico_dt.json`; script `resultados/v2/figlib_v2.py`.

- las mismas 60 secuencias de figlib (hpwren) de `resultados/figlib/muestra60_lista.csv` (orden al azar con semilla 42, sin nocturnas ni en blanco y negro): 4 721 imagenes, una por minuto, 2 381 desde la aparicion del humo (desfase >= 0). una imagen de 0 bytes se omite.
- sistema en vivo completo (yolov8s a 640, bytetrack, camara, descriptores, vector de escena) con los 20 modelos finales y su umbral de alerta con alfa 0.1. dt tomado del nombre de cada imagen. sin reentrenar ni recalibrar.
- controles: el sistema en vivo con los modelos nuevos reproduce las salidas por lotes en un video de calibracion (200 fotogramas; diferencia maxima 6.0e-07 en p1, 6.6e-07 en p2, 9.5e-07 en riesgo, 2.5e-06 s en tau); el detector y las trayectorias de las 4 721 imagenes son identicos a la corrida anterior de figlib (0 celdas distintas).

detector por imagen (positiva si el desfase es >= 0; ic por bootstrap de secuencias, 1000 remuestreos):

| detector | imagen | confianza | recall [ic 95 %] | precision [ic 95 %] |
|---|---|---|---|---|
| humo | 640 | 0.25 | 0.221 [0.148, 0.301] | 0.748 [0.644, 0.868] |
| humo | 640 | 0.10 | 0.415 [0.327, 0.504] | 0.675 [0.604, 0.762] |
| fuego | 640 | 0.25 | 0.000 (1 de 2 381) | 1 de 1 |
| fuego | 640 | 0.10 | 0.004 (9 de 2 381) | 9 de 9 |
| humo (diagnostico) | 1280 | 0.25 | 0.201 [0.130, 0.277] | 0.854 [0.735, 0.968] |
| humo (diagnostico) | 1280 | 0.10 | 0.367 [0.277, 0.462] | 0.831 [0.738, 0.942] |

- secuencias con trayectorias de humo: 45 %; de fuego: 0 % (ninguna imagen tiene una trayectoria de fuego).

alerta (media y desviacion de las 5 semillas):

| modelo | corridas con alguna alerta | falsas alarmas antes de la aparicion del humo | secuencias con alerta despues de la aparicion | minutos hasta la primera alerta (mediana) |
|---|---|---|---|---|
| cfc | 0 de 5 | 0.0 % | 0.0 % | - |
| gru | 1 de 5 (s43) | 20.0 % +- 40.0 | 20.0 % +- 40.0 | 0.0 |
| lstm | 1 de 5 (s46) | 0.7 % +- 1.3 | 0.7 % +- 1.3 | 0.0 |
| mamba | 1 de 5 (s43) | 2.7 % +- 5.3 | 3.3 % +- 6.7 | 0.0 |
| regla de humo en 2 imagenes seguidas (confianza 0.25) | - | 18.3 % | 50.0 % | 8.9 |

- por corrida: gru_s43 alerta en las 60 secuencias desde la primera imagen; mamba_s43 en 296 imagenes (falsas alarmas en 8 de 60 secuencias, alerta despues de la aparicion en 10); lstm_s46 en 99 imagenes (2 de 60). ninguna de esas alertas tiene una trayectoria de fuego detras.
- diagnostico del dt (`diagnostico_dt.json`): en la primera imagen de cada secuencia (sin historia), el mismo vector de descriptores (diferencia 0) con el dt real (60 s) y con dt = 0.1 s. gru_s43 (umbral 0.467, el mas bajo de las 20 corridas): riesgo mediano 0.530 con dt = 60 s y 0.147 con dt = 0.1 s; alerta en 60 de 60 secuencias con dt real y en 0 de 60 con dt = 0.1 s. ninguna otra corrida alerta en la primera imagen con ninguno de los dos dt.
- lectura literal: en figlib no se forman trayectorias de fuego (el humo es lejano y el detector casi no ve llama), asi que la cfc nunca alerta; las pocas alertas de gru, lstm y mamba vienen de un dt de 60 s, muy fuera del rango de los videos (muestreados a unos 10 fps, dt de 0.1 s), y no del humo. es un cambio de dominio (humo a kilometros, una imagen por minuto).

## 12. eficiencia (cuadro 5.7)

fuentes: `resultados/v2/tesis/costo_v2.json` y `cuadro_5_7.tex` (script `resultados/v2/holm_costo_v2.py costo`), `resultados/v2/final/corridas/<corrida>/metricas.json`, `resultados/v2/prueba/inferencia.json`, `resultados/v2/figlib/resumen.json`.

### 12.1 costo por paso en vivo (cuadro 5.7)

- metodo igual al de `e12_costo.tex` del cap. 5: un paso recurrente con lote 1 (un fotograma nuevo con el estado anterior), entrada aleatoria, dt de 0.1 s, sin gradiente; 200 pasos de calentamiento y 2 000 medidos; mediana y percentil 95 en ms. cfc, gru y lstm con `metricas_sistema.medir`; mamba con su paso recurrente (`cache_inicial` y `paso`). un modelo por tipo (semilla 42).
- equipo: rtx 3050 ti laptop (4 gb), 8 hilos de cpu, pytorch 2.5.1+cu121. medido el 2026-12-06 con 9.95 gb de memoria libre y la gpu sin otra carga.

| modelo | parametros | cpu, mediana (ms) | cpu, p95 (ms) | gpu, mediana (ms) | gpu, p95 (ms) |
|---|---|---|---|---|---|
| cfc | 46 133 | 0.184 | 0.223 | 0.717 | 0.896 |
| gru | 19 829 | 0.158 | 0.198 | 0.397 | 0.468 |
| lstm | 26 293 | 0.281 | 0.348 | 0.432 | 0.661 |
| mamba | 121 845 | 0.697 | 0.802 | 1.033 | 1.368 |

- cfc, gru y lstm tienen 64 unidades; mamba, 128 (configuracion elegida en el ajuste, seccion 5).
- control del metodo: en la misma sesion se midieron tambien los modelos de semilla 42 del cap. 5 anterior; tienen los mismos parametros que `e12_costo.tex` y tiempos parecidos a los de entonces (cpu, mediana: cfc 0.181, gru 0.156, lstm 0.322, mamba 0.588 ms). la medicion varia hasta unos 0.09 ms entre sesiones con el mismo modelo (lstm en cpu: 0.234 en e12 y 0.322 hoy), asi que diferencias de ese tamano entre filas no se deben leer.
- lectura literal: un paso del modelo temporal cuesta menos de 0.3 ms en cpu para cfc, gru y lstm y menos de 0.8 ms para mamba; en gpu todos estan entre 0.4 y 1.1 ms (con lote 1 la gpu no es mas rapida que la cpu). a 10 fps hay 100 ms por fotograma; el paso mas lento (mamba en gpu) usa 1.03 ms en mediana y 1.37 ms en p95, es decir, alrededor del 1 % de ese tiempo.
- alcance: el cuadro mide solo el modelo temporal. el detector, el seguimiento, la camara y los descriptores son los mismos del cap. 5 (no se reentrenaron ni cambiaron); los fps del sistema completo no se midieron de nuevo con los modelos nuevos.

### 12.2 entrenamiento e inferencia por lotes

| modelo | parametros | memoria gpu maxima al entrenar (mib) | s por epoca (union, gpu) | min por corrida | inferencia por lotes en gpu, prueba anterior (51 076 fotogramas, mediana de 5 corridas) |
|---|---|---|---|---|---|
| gru | 19 829 | 178 | 0.71 | 0.20 | 0.148 s |
| lstm | 26 293 | 184 a 186 | 0.75 | 0.24 | 0.157 s |
| cfc | 46 133 | 416 | 5.73 | 5.67 | 1.648 s |
| mamba | 121 845 | 2 556 a 2 560 | 8.48 | 6.15 | 0.469 s |

- la inferencia por lotes procesa muchas secuencias en paralelo: no es la velocidad en vivo (para eso, seccion 12.1).
- sistema en vivo con los 20 modelos a la vez en figlib: 18.7 s por secuencia de unas 80 imagenes, pero incluye 2 pasadas extra de yolo por imagen (a 640 y 1280) para las columnas del detector; no sirve como medida de velocidad.

## 13. limitaciones que salen de estos datos

- referencia unica: etiquetas de la ia, sin temperatura fija (no reproducibles exactamente; prompt y respuestas crudas guardados).
- prueba anterior: 40 videos de fuego con etiqueta del protocolo v1 (24 fotos).
- prueba nueva: incipiente escaso (145 s) y 1 solo video que pasa a incontrolado: el ewt y el error de tau de esa prueba salen de 1 video.
- validacion dominada por un grupo de escena (55 % de los segundos).
- los 40 sin fuego de la prueba nueva comparten origen con sin fuego de la prueba anterior (28 grupos); no tocan el entrenamiento.
- la ablacion f (sin compensacion de camara) no se corrio con los modelos nuevos.
- figlib: dt de 60 s fuera del rango de entrenamiento; ninguna trayectoria de fuego.

## 14. decisiones

tomadas por el usuario el 2026-12-06:

1. holm de las pruebas: la misma familia de comparaciones pareadas entre modelos del cap. 5, dentro de cada prueba y solo con la referencia de la ia (16 comparaciones). calculada en la seccion 8.4: 0 de 16 significativas.
2. eficiencia en vivo: medida con los modelos nuevos igual que el e12 del cap. 5; va como cuadro 5.7 (seccion 12.1).
3. cuadro 5.8: dos `tabular` dentro del mismo cuadro (`cuadro_5_8.tex`, seccion 1).

pendiente:

4. numeracion de cuadros y figuras: confirmarla en overleaf.
