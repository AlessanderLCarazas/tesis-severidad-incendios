# fase 3: metricas complementarias declaradas antes de evaluar la prueba

fecha: 2026-12-06.

estado al escribir esto: ninguna de las dos pruebas (la prueba nueva y la prueba anterior limpia) se proceso en la fase 3. no existen sus vectores de escena v2 (`datos_ampliacion/escena_v2/` solo tiene entrenamiento, validacion, calibracion y la union de entrenamiento y validacion) ni salidas de los 20 modelos del paso 5 sobre ellas. las dos metricas de abajo nunca se calcularon en una prueba, ni con los modelos de la fase 3 ni con los del cap. 5; solo en validacion (`resultados/v2/ajuste/diagnostico_f1.md`).

## 1. las dos metricas complementarias

1. **f1 binario por segundo**: f1 macro de 2 clases, controlado contra propagacion. propagacion = incipiente + incontrolado (definicion de la tesis).
2. **f1 de propagacion**: el f1 de la clase propagacion en esa misma matriz.

son complementarias: el resultado principal sigue siendo el f1 macro de 3 niveles por segundo.

como se calculan:

- con la misma salida del f1 macro principal: nivel por fotograma con los umbrales de coral 0.5 / 0.5, histeresis de 2 s y nivel de cada segundo por mayoria de sus fotogramas. los segundos sin ningun fotograma procesado cuentan como controlado, igual que en el cap. 5.
- en cada segundo, la referencia y la prediccion pasan a 2 clases: 0 = controlado, 1 = incipiente o incontrolado. la matriz de 2 x 2 se suma sobre todos los videos de fuego de la prueba, igual que la matriz de 3 x 3 del f1 macro.
- f1 de cada clase = 2 vp / (total de la fila + total de la columna). f1 binario = promedio de los 2. f1 de propagacion = el de la clase 1.
- se reportan igual que el f1 macro:
  - media y desviacion de las 5 semillas, con el ensamble como fila extra;
  - ic 95 % por bootstrap de videos, con los mismos 1000 remuestreos (semilla 42);
  - por referencia: la de la ia en las dos pruebas, y tambien la humana en la prueba anterior limpia.
- en la prueba anterior limpia tambien se calculan para los 20 modelos del cap. 5 (salidas congeladas), para compararlos.

por que se agregan: la alerta responde a la pregunta controlado contra propagacion, y el nivel incipiente es escaso y ambiguo en las propias etiquetas. en el nivel inicial de 40 videos, el f1 de incipiente entre humano e ia es 0.500 (ver `diagnostico_f1.md`).

valores en validacion (paso 4, `resultados/v2/ajuste/diagnostico_f1.json`): modelos entrenados solo con entrenamiento, configuracion elegida, media +- desviacion de 5 semillas. son solo de referencia; no se usaron para elegir nada.

| modelo | f1 macro 3 niveles | f1 binario | f1 de propagacion |
|---|---|---|---|
| gru | 0.589 +- 0.023 | 0.789 +- 0.017 | 0.834 |
| lstm | 0.532 +- 0.044 | 0.719 +- 0.047 | 0.783 |
| cfc | 0.545 +- 0.014 | 0.746 +- 0.027 | 0.774 |
| mamba | 0.584 +- 0.035 | 0.753 +- 0.038 | 0.824 |

## 2. lo que queda fijo antes de la prueba

- **modelos**: los 20 del paso 5 (gru, lstm, cfc y mamba con las semillas 42 a 46), entrenados con entrenamiento + validacion y las epocas elegidas. sha256 en la seccion 3. la evaluacion se detiene si algun archivo no coincide.
- **umbral de alerta**: `resultados/v2/final/umbrales.json`, sha256 `5036d28cc1aef250b208005ae43c54bc45819e4fcc9879baf4c0b45cf8876926`. tiene el umbral de cada semilla y el del ensamble, calculados con 51 videos de calibracion; alfa 0.1 es el principal y 0.05 el secundario.
- **decision** (configuracion congelada del cap. 5): umbrales de coral 0.5 / 0.5, histeresis de 2 s, factor de desactivacion 0.8 y permanencia de la alerta de 2 s.
- **resultado principal**: media y desviacion de las 5 semillas. el ensamble va como fila extra: media por fotograma de p1, p2 y riesgo de las 5 semillas, y tau promediado en log(1 + tau).
- **metricas principales** (las del cap. 5):
  - f1 macro por segundo con ic 95 %, f1 por clase y exactitud;
  - kappa lineal con ic 95 %;
  - map con tiou 0.3, 0.5 y 0.7;
  - falsas alarmas, en videos sin fuego y en videos controlados;
  - ewt: mediana, alertas antes del cambio y videos sin alerta;
  - ece y brier;
  - error del tiempo al peligro, con mae y mediana.
- **pruebas** (cada una se evalua una sola vez):
  - prueba nueva: 138 videos nuevos, 98 con fuego y 40 sin fuego. referencia de la ia.
  - prueba anterior limpia: 86 videos, los 102 de la prueba anterior menos los 16 de `resultados/fuga/prueba_excluidos.csv`. referencias de la ia (54 videos de fuego) y humana (53), mas 32 videos sin fuego.
- **vectores de escena de las pruebas**: la misma construccion de `vectores_v2.py` y la normalizacion del paso 4, ajustada solo con el entrenamiento v2.
  - control: la prueba anterior armada con la normalizacion del cap. 5 tiene que ser identica a `runs_fuego/escena_v2/prueba.npz`.
- **comparacion con el cap. 5**: en la prueba anterior limpia, con las salidas congeladas de sus 20 modelos (cfc, gru, lstm y mamba, semillas 42 a 46) y las mismas metricas.
  - diferencias pareadas (fase 3 - cap. 5) con los mismos remuestreos de videos y correccion de holm.
  - control: los numeros del cap. 5 tienen que reproducir `resultados/cap5/bloque2.json` (prueba completa) y `resultados/fuga/metricas_prueba_limpia.json` (prueba limpia).
- **script**: `resultados/v2/evaluar_prueba_v2.py`. no procesa ninguna prueba si este archivo no esta en un commit o tiene cambios sin commit.
- **regla**: los resultados de la prueba no cambian nada de lo anterior (modelos, semillas, umbrales, metricas ni etiquetas). se reportan todos, salgan como salgan.

## 3. sha256 de los pesos (`datos_ampliacion/v2/final/corridas/<corrida>/final.pt`)

| corrida | sha256 |
|---|---|
| gru_s42 | `5bb98c922befcef7386761c65aca4dd14136f46f839ca806b27e444fe3f4fe06` |
| gru_s43 | `2bd23c890f5643f106dfaed72970b0a4557916945ccc8b484cbef767571ffe96` |
| gru_s44 | `ef0dcb915511d7b880be4853ced5a42621f73454d0a39f08860b9afaf1cf12cc` |
| gru_s45 | `6a62b05cc0da6b8e214daa5cb1152674889c2106414daaa64469a83355cb412e` |
| gru_s46 | `791a99da51b25003e0431a1ee954c961893bf05bccf60063b0bbb5854ac3c76f` |
| lstm_s42 | `c05d35c29cbad482c0535cf5e45bb1ae3d1d89832bf1167b635d2e634e1dde9b` |
| lstm_s43 | `8708028d5e7018257758020c68eb9e276113c03324ec3ca02d767fdba26ae9b7` |
| lstm_s44 | `4b6298c737ebb81d41e87f86e63c8beb00cb6fed5cdf09653c9f9ed887a2b513` |
| lstm_s45 | `38871f9430edb6dfe0774cc0c94f209e38db9525e85bf1d0bbf263ef9cb12272` |
| lstm_s46 | `7de64098227c01648c4d085510ffabaf9fe59cc402a63171a43e7ae7c882a10c` |
| cfc_s42 | `9b59a16bc0435b799fda9858a5d9ae99de1d8f36d0cf084a40782d03d6967e7d` |
| cfc_s43 | `46b3651db4a50aab1f3c909b9b50933d407e12af1b4a9a77e1203f619637ecb4` |
| cfc_s44 | `754153322ec5713c9ceb39a488085bb4870a6c417c1ff4438544237af19c3786` |
| cfc_s45 | `97ab566b7a5e91b67af28141609cb158e82f9ee5008322e9c4786306d80cd088` |
| cfc_s46 | `156b3eaaa767a5aa2201efc1bf90ef17bf6e1c9501dd99393682af181ad2845f` |
| mamba_s42 | `283c5bee40ab656f3885611791250a2538775c00150a7ee31069fbb192e59808` |
| mamba_s43 | `285a68ca1bd6b945f55d4ef5b7de322613397e42761bb339ffb24ba9ab87693f` |
| mamba_s44 | `3dd5352bf4d594e52e5e210805d7f1083c662738519ddd16e6d48b9c7f8912a1` |
| mamba_s45 | `fb59b53579924f49333c68e1b5688935a7d9d359e75a32b5da5861f2c776f1c5` |
| mamba_s46 | `7d6c59d384d0b6f33fc31b423dad44164cdd2029c65508e5e68b210dca71097f` |
