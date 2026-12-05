# reduccion del tamano de imagen y entrenamiento rapido: resumen de b y c

fecha: 2026-12-05. solo validacion; la prueba no se uso. tablas completas en `tablas.md`, figura en `figura_tiempo_resultado.png`, scripts en `herramientas/reduccion/`. el experimento a (detector) esta en `detector/img*.json` y no entra en este resumen.

## b. reducir el fotograma al leer el video

que se hizo: 10 videos de validacion de 8 resoluciones distintas (de 426x240 a 3840x2160, 343 s en total; 5 controlados, 3 incontrolados, 1 incipiente y 1 con cambio de incipiente a incontrolado). cada fotograma leido se reduce con `cv2.resize(frame, (int(ancho * r), int(alto * r)))` y pasa por el sistema completo (yolo, camara, seguimiento, descriptores, vector de escena, cfc congelada y decision). control: con r = 1.0 el f1 en vivo es igual al de las salidas congeladas de validacion en las 3 semillas, con los mismos 3433 fotogramas.

| reduccion | ms por fotograma (total) | cambio de tiempo contra r = 1.0 | detecciones de fuego (conf 0.25) | detecciones de humo (conf 0.25) | diferencia media del vector | f1 macro cfc |
|---|---|---|---|---|---|---|
| 1.0 | 66.4 | - | 5062 | 1285 | 0 | 0.780 |
| 0.9 | 83.4 | +26 % | 4954 (-2.1 %) | 1269 (-1.2 %) | 0.078 | 0.724 |
| 0.8 | 75.0 | +13 % | 4940 (-2.4 %) | 1264 (-1.6 %) | 0.075 | 0.732 |
| 0.7 | 72.7 | +9 % | 4925 (-2.7 %) | 1256 (-2.3 %) | 0.079 | 0.724 |
| 0.5 | 63.5 | -4 % | 4742 (-6.3 %) | 1222 (-4.9 %) | 0.092 | 0.754 |

en palabras simples:

- reducir el fotograma no ahorra tiempo en este sistema. con 0.9, 0.8 y 0.7 tarda mas que sin reducir, y con 0.5 solo ahorra 2.9 ms por fotograma (4 %).
- la razon: el video igual se decodifica a su tamano original, el `resize` agrega trabajo (la lectura pasa de 5.8 ms a entre 8.4 y 12.2 ms), yolo siempre trabaja a 640 y la camara siempre reduce a 960 de ancho por dentro. las dos etapas que mas tardan (camara 32.8 ms y yolo 25.5 ms con r = 1.0) casi no cambian.
- que 0.9 tarde mas que 0.8 y 0.7 no tiene una explicacion clara, porque hacen casi el mismo trabajo; puede ser variacion entre corridas (hay una sola corrida por cada r).
- los resultados si cambian un poco: se pierden entre 1 % y 6 % de las detecciones, el vector de escena se mueve en promedio entre 0.075 y 0.092 desviaciones estandar (ya con 0.9) y el f1 macro baja entre 0.026 y 0.056. la caida no crece de forma ordenada con la reduccion y viene de 2 de las 3 semillas (s43 y s44); con 10 videos es una senal debil.
- conclusion de b: no conviene reducir el fotograma al leerlo; no ahorra tiempo y empeora un poco el resultado.

## c. entrenar la cfc rapido

que se hizo: la cfc con los datos actuales de entrenamiento, 3 epocas, el mismo bucle de `entrenar_cap5.py` (tasa 1e-3, 64 unidades, semilla 42), en cpu (8 hilos) y en cuda, con lote 32 y 256. no se guardaron pesos.

| dispositivo | lote | pasos por epoca | s de entrenamiento | s totales | f1 macro en validacion (epoca 3) |
|---|---|---|---|---|---|
| cpu | 32 | 40 | 37.7 | 42.0 | 0.456 |
| cpu | 256 | 5 | 12.5 | 16.5 | 0.423 |
| cuda | 32 | 40 | 71.6 | 77.9 | 0.458 |
| cuda | 256 | 5 | 9.2 | 15.4 | 0.424 |

en palabras simples:

- con lote 32 la gpu es casi 2 veces mas lenta que la cpu (71.6 s contra 37.7 s de entrenamiento): los lotes son chicos y la cfc avanza paso a paso en el tiempo, asi que la gpu pasa mas tiempo esperando que calculando.
- con lote 256 la gpu ya gana, pero por poco: 9.2 s contra 12.5 s de entrenamiento (15.4 s contra 16.5 s en total).
- la configuracion actual (cpu, lote 32) tarda 42.0 s; cuda con lote 256 tarda 15.4 s, es decir 63 % menos tiempo total (76 % menos en la parte de entrenamiento).
- pero con el mismo numero de epocas el lote 256 da 8 veces menos pasos (5 contra 40 por epoca) y el f1 queda mas bajo: 0.423 contra 0.456 en cpu, y 0.424 contra 0.458 en cuda. para que el lote 256 llegue al mismo resultado hace falta subir la tasa de aprendizaje o entrenar mas epocas (eso es lo que se prueba en el paso 4 de la fase 3, con tasas de 1e-3 a 1e-2).
- con el mismo lote, cpu y cuda dan casi el mismo f1 (diferencia de 0.001 a 0.002), como se espera con la misma semilla.
- estos f1 son de solo 3 epocas; no se comparan con el modelo final (que entrena hasta 60 epocas).

## memoria

- antes de cada prueba con gpu se midio la memoria comprometida libre del sistema (minimo 4 gb en a; 3.5 gb en b y c, segun lo pedido). registro en `memoria.jsonl`.
- se cerro chrome dos veces (con autorizacion). vs code y msedgewebview2 no se tocaron. el servicio mysql80 aparece detenido (cierre limpio, codigo 0); ya no estaba en la lista de procesos antes del segundo cierre de chrome y no es un proceso de chrome, asi que no lo detuvo este experimento. no se volvio a iniciar.
- ninguna prueba fallo por memoria.
