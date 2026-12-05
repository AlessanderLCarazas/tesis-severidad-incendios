# reduccion del tamano de imagen: tablas

generado por `python herramientas/reduccion/resumen.py`. solo validacion; la prueba no se uso.

## b. procesamiento de videos (etapas 1 a 4, mas modelo y decision)

10 videos de validacion; `cv2.resize` del fotograma al leerlo (incluido en la lectura); yolo con imgsz 640 como en el sistema. ms por fotograma procesado (muestreo a 10 fps). detecciones: suma en todos los fotogramas, a confianza 0.25 (la del vector de escena) y 0.1 (la del seguimiento). diferencia del vector de escena: media del valor absoluto de la diferencia de los 34 valores normalizados, fotograma a fotograma, contra r = 1.0. f1 macro por segundo con la referencia de la ia, media de las 3 cfc congeladas (s42, s43, s44).

| video | resolucion | duracion (s) | tipo |
|---|---|---|---|
| FULLY INVOLVED CAR FIRE Point Pleasant Boro New Jersey 8_25_22.mp4 | 1920x1080 | 41.9 | incontrolado |
| 00e18d86-3389d8dc.mp4 | 640x360 | 50.0 | controlado |
| 13228967_3840_2160_30fps.mp4 | 3840x2160 | 21.6 | incipiente_a_incontrolado |
| 240_F_1670528410_XlsEbjHkmfGeuln5cbplT2e43f0Kl6VL_ST.mp4 | 426x240 | 40.6 | incontrolado |
| 700_F_303452063_DBcVYNLVswXUhWRri46wUIq1tKnt1lG5_ST.mp4 | 700x394 | 18.9 | controlado |
| 13269425_2160_3840_30fps.mp4 | 2160x3840 | 30.8 | controlado |
| 2099424839.mp4 | 640x338 | 32.4 | controlado |
| 700_F_554170114_8MT8ADwUbsqa9SoMZsAssdcOdP2vtXCS_ST.mp4 | 700x370 | 23.1 | controlado |
| AUTOBRAND LELYSTAD - BRANDWEER - UITRUK - PRIO 1.mp4 | 1920x1080 | 55.5 | incipiente |
| 12862954_3840_2160_24fps.mp4 | 3840x2160 | 28.2 | incontrolado |

| reduccion | ms lectura | ms camara | ms yolo | ms total | det fuego (0.25) | det humo (0.25) | det fuego (0.1) | det humo (0.1) | dif media del vector | f1 macro cfc |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 5.8 | 32.8 | 25.5 | 66.4 | 5062 | 1285 | 11134 | 2471 | 0.0000 | 0.780 |
| 0.9 | 12.2 | 37.8 | 31.0 | 83.4 | 4954 | 1269 | 10758 | 2434 | 0.0779 | 0.724 |
| 0.8 | 11.1 | 33.6 | 27.9 | 75.0 | 4940 | 1264 | 10683 | 2427 | 0.0748 | 0.732 |
| 0.7 | 10.8 | 32.3 | 27.1 | 72.7 | 4925 | 1256 | 10602 | 2419 | 0.0788 | 0.724 |
| 0.5 | 8.4 | 27.6 | 25.2 | 63.5 | 4742 | 1222 | 10121 | 2280 | 0.0919 | 0.754 |

| reduccion | ms seguimiento | ms descriptores | ms vector | ms modelo | ms decision | f1 por semilla (s42 / s43 / s44) | tramos |
|---|---|---|---|---|---|---|---|
| 1.0 | 1.22 | 0.41 | 0.28 | 0.44 | 0.011 | 0.914 / 0.707 / 0.719 | 11 |
| 0.9 | 1.26 | 0.43 | 0.28 | 0.46 | 0.012 | 0.921 / 0.669 / 0.582 | 11 |
| 0.8 | 1.24 | 0.42 | 0.28 | 0.45 | 0.012 | 0.917 / 0.628 / 0.650 | 11 |
| 0.7 | 1.26 | 0.43 | 0.29 | 0.46 | 0.012 | 0.926 / 0.621 / 0.626 | 11 |
| 0.5 | 1.21 | 0.41 | 0.28 | 0.45 | 0.011 | 0.914 / 0.669 / 0.677 | 11 |

control a r = 1.0 (f1 en vivo contra el f1 con las salidas congeladas de validacion, mismos 10 videos):

- cfc_s42: congeladas 0.9144, en vivo 0.9144
- cfc_s43: congeladas 0.7069, en vivo 0.7069
- cfc_s44: congeladas 0.7193, en vivo 0.7193
- fotogramas: 3433 en las salidas congeladas y 3433 en vivo.

## c. cfc rapida (3 epocas, sin guardar pesos)

mismo bucle que `entrenar_cap5.py` (tasa 1e-3, factor de incipiente 1.0, 64 unidades, semilla 42) con los datos actuales (`runs_fuego/escena_v2`). tiempo total = carga de datos + 3 epocas de entrenamiento + validacion en cada epoca. f1 macro de escena por segundo en validacion.

| dispositivo | lote | pasos por epoca | s de entrenamiento | s de validacion | s total | f1 macro (epoca 3) | f1 macro (mejor de 3) | memoria gpu max (mib) |
|---|---|---|---|---|---|---|---|---|
| cpu (8 hilos) | 32 | 40 | 37.7 | 2.7 | 42.0 | 0.456 | 0.456 | sin registro |
| cpu (8 hilos) | 256 | 5 | 12.5 | 2.7 | 16.5 | 0.423 | 0.423 | sin registro |
| cuda | 32 | 40 | 71.6 | 4.9 | 77.9 | 0.458 | 0.458 | 186 |
| cuda | 256 | 5 | 9.2 | 4.8 | 15.4 | 0.424 | 0.424 | 418 |

## memoria antes de cada prueba con gpu

| prueba | memoria comprometida libre (gb) | gpu libre (mib) |
|---|---|---|
| detector img640 | 3.31 | 3962.0 |
| detector img640 | 4.43 | 3962.0 |
| detector img640 | 4.12 | 3962.0 |
| detector img576 | 7.25 | 3962.0 |
| detector img512 | 5.09 | 3962.0 |
| detector img448 | 4.98 | 3962.0 |
| videos (sistema con yolo en gpu) | 3.81 | 3962.0 |
| videos (sistema con yolo en gpu) | 1.93 | 3962.0 |
| videos (sistema con yolo en gpu) | 3.91 | 3962.0 |
| cfc cuda lote 32 | 4.02 | 3962.0 |
| cfc cuda lote 256 | 4.3 | 3962.0 |

