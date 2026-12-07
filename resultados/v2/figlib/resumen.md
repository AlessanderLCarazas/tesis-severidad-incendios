# figlib con los modelos de la fase 3 (cuadro 5.8)

generado con `python resultados/v2/figlib_v2.py todo`. sin reentrenar ni recalibrar nada. mismas 60 secuencias de `resultados/figlib/muestra60_lista.csv` (orden al azar con semilla 42, sin nocturnas ni en blanco y negro), una imagen por minuto, dt tomado del nombre de cada imagen. sistema en vivo completo (yolov8s a 640, bytetrack, camara, descriptores, vector de escena) con los 20 modelos finales (`datos_ampliacion/v2/final/corridas/`), la normalizacion del paso 4 y el umbral de alerta de cada corrida (alfa 0.1).

- secuencias: 60; imagenes: 4721; desde la aparicion del humo (desfase >= 0): 2381.
- secuencias con trayectorias de humo: 45 %; de fuego: 0 %.
- tiempo medio por secuencia: 18.7 s.

## detector por imagen (positiva si el desfase es >= 0; prediccion positiva si hay una caja de la clase con esa confianza)

| detector | imagen | confianza | recall [ic 95 %] | precision [ic 95 %] | vp | fp | fn |
|---|---|---|---|---|---|---|---|
| humo | 640 | 0.25 | 0.221 [0.148, 0.301] | 0.748 [0.644, 0.868] | 526 | 177 | 1855 |
| humo | 640 | 0.10 | 0.415 [0.327, 0.504] | 0.675 [0.604, 0.762] | 988 | 475 | 1393 |
| fuego | 640 | 0.25 | 0.000 [0.000, 0.001] | 1.000 [1.000, 1.000] | 1 | 0 | 2380 |
| fuego | 640 | 0.10 | 0.004 [0.000, 0.011] | 1.000 [1.000, 1.000] | 9 | 0 | 2372 |
| humo | 1280 | 0.25 | 0.201 [0.130, 0.277] | 0.854 [0.735, 0.968] | 478 | 82 | 1903 |
| humo | 1280 | 0.10 | 0.367 [0.277, 0.462] | 0.831 [0.738, 0.942] | 873 | 178 | 1508 |
| fuego | 1280 | 0.25 | 0.001 [0.000, 0.003] | 0.750 [0.500, 1.000] | 3 | 1 | 2378 |
| fuego | 1280 | 0.10 | 0.003 [0.000, 0.007] | 0.462 [0.000, 1.000] | 6 | 7 | 2375 |

## alerta (media y desviacion de las 5 semillas)

| modelo | falsas alarmas antes de la aparicion del humo | secuencias con alerta despues de la aparicion | minutos hasta la primera alerta (mediana) |
|---|---|---|---|
| cfc | 0.0 % +- 0.0 | 0.0 % +- 0.0 | - |
| gru | 20.0 % +- 40.0 | 20.0 % +- 40.0 | 0.0 |
| lstm | 0.7 % +- 1.3 | 0.7 % +- 1.3 | 0.0 |
| mamba | 2.7 % +- 5.3 | 3.3 % +- 6.7 | 0.0 |
| regla_humo | 18.3 % +- 0.0 | 50.0 % +- 0.0 | 8.9 |

- regla_humo = referencia sin modelo temporal: alerta cuando el detector ve humo con confianza >= 0.25 en 2 imagenes seguidas.

## controles

- sistema en vivo con los modelos nuevos contra las salidas por lotes en el video de calibracion 700_F_1494533358_eWzr9DLa4nOtv6IhBGmfbIY4rCYf1nur_ST.mp4 (200 fotogramas): dif max p1 6.0e-07, p2 6.6e-07, riesgo 9.5e-07, tau 2.5e-06 s.
- detector, desfases y trayectorias por imagen contra `resultados/figlib/muestra60/imagenes.csv` (no dependen del modelo temporal): 4721 imagenes, celdas distintas 0, secuencias distintas 0.
