# fase 3, paso 6: evaluacion unica en la prueba nueva y en la prueba anterior limpia

fecha: 2026-12-06. generado con `python resultados/v2/evaluar_prueba_v2.py evaluar`. cada prueba se evaluo una sola vez, con todo fijado antes en `resultados/v2/final/metricas_declaradas.md` (commit 76448b9 del 2026-12-06).

- decision (configuracion congelada del cap. 5): umbrales de coral 0.5 / 0.5, histeresis de 2 s, nivel de cada segundo por mayoria de sus fotogramas, alerta conformal con los umbrales del paso 5 (alfa 0.1 principal y 0.05), factor de desactivacion 0.8 y permanencia de la alerta de 2 s.
- cada modelo: media +- desviacion de las 5 semillas (42 a 46). ensamble (fila extra): media por fotograma de p1, p2 y riesgo de las 5 semillas, tau promediado en log(1 + tau) y el umbral de alerta del ensamble del paso 5.
- ic 95 %: bootstrap de videos (1000 remuestreos, semilla 42, los mismos del cap. 5); con 5 semillas se promedia la metrica de las semillas dentro de cada remuestreo.
- metricas complementarias declaradas antes de la prueba: f1 binario por segundo (controlado contra propagacion = incipiente + incontrolado) y f1 de propagacion.

## pruebas

| prueba | referencia | videos de fuego | videos sin fuego | controlados | con cambio a incontrolado | segundos controlado / incipiente / incontrolado |
|---|---|---|---|---|---|---|
| prueba anterior limpia | ia | 54 | 32 | 27 | 19 | 1336 / 1287 / 1478 |
| prueba anterior limpia | humana | 53 | 32 | 25 | 15 | 1406 / 2026 / 632 |
| prueba nueva | ia | 98 | 40 | 71 | 1 | 1510 / 145 / 692 |

## 1. nivel por segundo (3 niveles)

### prueba anterior limpia, referencia ia

| modelo | f1 macro [ic 95 %] | f1 controlado | f1 incipiente | f1 incontrolado | exactitud | kappa lineal [ic 95 %] | map tiou 0.3 | map 0.5 | map 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| gru (5 semillas) | 0.481 +- 0.046 [0.407, 0.547] | 0.594 +- 0.038 | 0.283 +- 0.103 | 0.567 +- 0.040 | 0.499 +- 0.030 | 0.358 +- 0.042 [0.230, 0.485] | 0.332 +- 0.023 | 0.248 +- 0.024 | 0.181 +- 0.023 |
| gru ensamble | 0.483 [0.392, 0.566] | 0.622 | 0.264 | 0.562 | 0.499 | 0.377 [0.226, 0.523] | 0.340 | 0.255 | 0.191 |
| lstm (5 semillas) | 0.459 +- 0.027 [0.399, 0.504] | 0.530 +- 0.026 | 0.255 +- 0.070 | 0.592 +- 0.038 | 0.480 +- 0.014 | 0.314 +- 0.028 [0.194, 0.419] | 0.275 +- 0.007 | 0.161 +- 0.019 | 0.102 +- 0.015 |
| lstm ensamble | 0.478 [0.407, 0.529] | 0.537 | 0.271 | 0.625 | 0.490 | 0.346 [0.210, 0.464] | 0.279 | 0.182 | 0.104 |
| cfc (5 semillas) | 0.463 +- 0.011 [0.392, 0.520] | 0.585 +- 0.008 | 0.164 +- 0.036 | 0.640 +- 0.018 | 0.516 +- 0.014 | 0.368 +- 0.012 [0.240, 0.486] | 0.320 +- 0.025 | 0.234 +- 0.026 | 0.154 +- 0.021 |
| cfc ensamble | 0.503 [0.436, 0.560] | 0.601 | 0.235 | 0.671 | 0.543 | 0.409 [0.276, 0.527] | 0.302 | 0.235 | 0.169 |
| mamba (5 semillas) | 0.513 +- 0.032 [0.433, 0.584] | 0.610 +- 0.029 | 0.317 +- 0.068 | 0.612 +- 0.023 | 0.524 +- 0.025 | 0.406 +- 0.036 [0.274, 0.533] | 0.361 +- 0.028 | 0.258 +- 0.008 | 0.169 +- 0.026 |
| mamba ensamble | 0.524 [0.434, 0.609] | 0.632 | 0.314 | 0.627 | 0.539 | 0.430 [0.281, 0.573] | 0.407 | 0.296 | 0.193 |

### prueba anterior limpia, referencia humana

| modelo | f1 macro [ic 95 %] | f1 controlado | f1 incipiente | f1 incontrolado | exactitud | kappa lineal [ic 95 %] | map tiou 0.3 | map 0.5 | map 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| gru (5 semillas) | 0.514 +- 0.041 [0.439, 0.587] | 0.637 +- 0.025 | 0.387 +- 0.091 | 0.519 +- 0.034 | 0.519 +- 0.035 | 0.403 +- 0.040 [0.290, 0.518] | 0.218 +- 0.040 | 0.081 +- 0.020 | 0.050 +- 0.024 |
| gru ensamble | 0.527 [0.436, 0.615] | 0.675 | 0.396 | 0.509 | 0.533 | 0.430 [0.293, 0.558] | 0.226 | 0.082 | 0.032 |
| lstm (5 semillas) | 0.486 +- 0.034 [0.418, 0.541] | 0.601 +- 0.016 | 0.337 +- 0.093 | 0.520 +- 0.029 | 0.491 +- 0.024 | 0.364 +- 0.022 [0.271, 0.450] | 0.206 +- 0.029 | 0.103 +- 0.016 | 0.039 +- 0.020 |
| lstm ensamble | 0.499 [0.428, 0.562] | 0.605 | 0.347 | 0.546 | 0.495 | 0.383 [0.277, 0.486] | 0.219 | 0.102 | 0.030 |
| cfc (5 semillas) | 0.470 +- 0.027 [0.389, 0.534] | 0.637 +- 0.014 | 0.227 +- 0.056 | 0.545 +- 0.029 | 0.490 +- 0.021 | 0.393 +- 0.026 [0.275, 0.502] | 0.233 +- 0.029 | 0.145 +- 0.059 | 0.073 +- 0.028 |
| cfc ensamble | 0.502 [0.412, 0.576] | 0.655 | 0.270 | 0.582 | 0.516 | 0.432 [0.304, 0.548] | 0.220 | 0.139 | 0.056 |
| mamba (5 semillas) | 0.558 +- 0.008 [0.478, 0.625] | 0.654 +- 0.013 | 0.448 +- 0.031 | 0.573 +- 0.024 | 0.556 +- 0.009 | 0.451 +- 0.013 [0.343, 0.558] | 0.276 +- 0.030 | 0.135 +- 0.036 | 0.087 +- 0.037 |
| mamba ensamble | 0.605 [0.518, 0.672] | 0.712 | 0.495 | 0.608 | 0.608 | 0.518 [0.402, 0.622] | 0.335 | 0.146 | 0.076 |

### prueba nueva, referencia ia

| modelo | f1 macro [ic 95 %] | f1 controlado | f1 incipiente | f1 incontrolado | exactitud | kappa lineal [ic 95 %] | map tiou 0.3 | map 0.5 | map 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| gru (5 semillas) | 0.600 +- 0.027 [0.486, 0.648] | 0.797 +- 0.063 | 0.150 +- 0.016 | 0.854 +- 0.038 | 0.723 +- 0.054 | 0.670 +- 0.069 [0.388, 0.794] | 0.462 +- 0.017 | 0.426 +- 0.010 | 0.377 +- 0.020 |
| gru ensamble | 0.604 [0.493, 0.653] | 0.806 | 0.130 | 0.875 | 0.729 | 0.688 [0.395, 0.810] | 0.474 | 0.429 | 0.404 |
| lstm (5 semillas) | 0.525 +- 0.019 [0.383, 0.617] | 0.627 +- 0.072 | 0.128 +- 0.021 | 0.821 +- 0.044 | 0.598 +- 0.053 | 0.519 +- 0.026 [0.188, 0.722] | 0.482 +- 0.029 | 0.450 +- 0.028 | 0.352 +- 0.030 |
| lstm ensamble | 0.502 [0.328, 0.608] | 0.598 | 0.113 | 0.795 | 0.571 | 0.484 [0.149, 0.717] | 0.515 | 0.471 | 0.387 |
| cfc (5 semillas) | 0.538 +- 0.017 [0.386, 0.641] | 0.702 +- 0.037 | 0.102 +- 0.041 | 0.811 +- 0.041 | 0.660 +- 0.027 | 0.556 +- 0.045 [0.206, 0.766] | 0.526 +- 0.016 | 0.499 +- 0.025 | 0.453 +- 0.020 |
| cfc ensamble | 0.545 [0.374, 0.665] | 0.699 | 0.117 | 0.818 | 0.663 | 0.560 [0.201, 0.790] | 0.548 | 0.529 | 0.504 |
| mamba (5 semillas) | 0.559 +- 0.032 [0.410, 0.626] | 0.730 +- 0.048 | 0.140 +- 0.019 | 0.807 +- 0.045 | 0.658 +- 0.040 | 0.571 +- 0.064 [0.235, 0.738] | 0.388 +- 0.018 | 0.344 +- 0.016 | 0.272 +- 0.039 |
| mamba ensamble | 0.560 [0.385, 0.649] | 0.724 | 0.154 | 0.803 | 0.657 | 0.565 [0.206, 0.759] | 0.434 | 0.392 | 0.351 |

## 2. metricas complementarias (declaradas antes de la prueba)

| prueba | referencia | modelo | f1 binario por segundo [ic 95 %] | f1 de propagacion [ic 95 %] |
|---|---|---|---|---|
| prueba anterior limpia | ia | gru (5 semillas) | 0.668 +- 0.028 [0.572, 0.753] | 0.742 +- 0.045 [0.645, 0.819] |
| prueba anterior limpia | ia | gru ensamble | 0.690 [0.578, 0.783] | 0.758 [0.644, 0.839] |
| prueba anterior limpia | ia | lstm (5 semillas) | 0.607 +- 0.022 [0.526, 0.683] | 0.684 +- 0.057 [0.590, 0.754] |
| prueba anterior limpia | ia | lstm ensamble | 0.620 [0.527, 0.705] | 0.702 [0.599, 0.781] |
| prueba anterior limpia | ia | cfc (5 semillas) | 0.633 +- 0.014 [0.544, 0.721] | 0.682 +- 0.025 [0.581, 0.764] |
| prueba anterior limpia | ia | cfc ensamble | 0.647 [0.555, 0.733] | 0.693 [0.595, 0.773] |
| prueba anterior limpia | ia | mamba (5 semillas) | 0.687 +- 0.033 [0.606, 0.762] | 0.763 +- 0.040 [0.675, 0.830] |
| prueba anterior limpia | ia | mamba ensamble | 0.695 [0.593, 0.792] | 0.759 [0.653, 0.842] |
| prueba anterior limpia | humana | gru (5 semillas) | 0.699 +- 0.024 [0.619, 0.758] | 0.760 +- 0.045 [0.668, 0.822] |
| prueba anterior limpia | humana | gru ensamble | 0.728 [0.640, 0.798] | 0.781 [0.693, 0.844] |
| prueba anterior limpia | humana | lstm (5 semillas) | 0.662 +- 0.020 [0.586, 0.720] | 0.722 +- 0.050 [0.635, 0.781] |
| prueba anterior limpia | humana | lstm ensamble | 0.670 [0.582, 0.741] | 0.736 [0.640, 0.803] |
| prueba anterior limpia | humana | cfc (5 semillas) | 0.675 +- 0.010 [0.585, 0.743] | 0.713 +- 0.015 [0.615, 0.781] |
| prueba anterior limpia | humana | cfc ensamble | 0.691 [0.597, 0.763] | 0.727 [0.634, 0.795] |
| prueba anterior limpia | humana | mamba (5 semillas) | 0.718 +- 0.012 [0.653, 0.772] | 0.783 +- 0.022 [0.697, 0.840] |
| prueba anterior limpia | humana | mamba ensamble | 0.758 [0.686, 0.817] | 0.805 [0.725, 0.858] |
| prueba nueva | ia | gru (5 semillas) | 0.777 +- 0.053 [0.636, 0.851] | 0.757 +- 0.043 [0.484, 0.887] |
| prueba nueva | ia | gru ensamble | 0.782 [0.636, 0.856] | 0.758 [0.475, 0.890] |
| prueba nueva | ia | lstm (5 semillas) | 0.640 +- 0.048 [0.431, 0.781] | 0.652 +- 0.025 [0.326, 0.844] |
| prueba nueva | ia | lstm ensamble | 0.618 [0.408, 0.774] | 0.638 [0.310, 0.836] |
| prueba nueva | ia | cfc (5 semillas) | 0.692 +- 0.026 [0.464, 0.842] | 0.681 +- 0.016 [0.326, 0.875] |
| prueba nueva | ia | cfc ensamble | 0.690 [0.455, 0.846] | 0.681 [0.324, 0.874] |
| prueba nueva | ia | mamba (5 semillas) | 0.711 +- 0.041 [0.545, 0.800] | 0.692 +- 0.034 [0.378, 0.852] |
| prueba nueva | ia | mamba ensamble | 0.707 [0.525, 0.822] | 0.690 [0.360, 0.863] |

## 3. alerta (alfa 0.1), confiabilidad y tiempo al peligro

| prueba | referencia | modelo | falsas alarmas sin fuego | falsas alarmas en controlados | ewt mediana (s) | alerta antes del cambio | sin alerta | ece | brier | mae del tiempo al peligro (s) | mediana del error (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prueba anterior limpia | ia | gru (5 semillas) | 0.000 +- 0.000 (de 32) | 0.096 +- 0.038 (de 27) | -5.0 +- 3.3 | 6.0 de 19 | 3.6 | 0.182 +- 0.050 | 0.628 +- 0.051 | 19.3 +- 1.7 | 16.4 +- 1.5 |
| prueba anterior limpia | ia | gru ensamble | 0.000 (de 32) | 0.111 (de 27) | -7.4 | 7.0 de 19 | 2.0 | 0.140 | 0.592 | 19.2 | 16.7 |
| prueba anterior limpia | ia | lstm (5 semillas) | 0.000 +- 0.000 (de 32) | 0.163 +- 0.038 (de 27) | -11.7 +- 1.1 | 4.6 de 19 | 4.4 | 0.106 +- 0.037 | 0.621 +- 0.025 | 20.8 +- 1.6 | 17.7 +- 1.8 |
| prueba anterior limpia | ia | lstm ensamble | 0.000 (de 32) | 0.185 (de 27) | -10.1 | 5.0 de 19 | 3.0 | 0.081 | 0.602 | 21.3 | 18.1 |
| prueba anterior limpia | ia | cfc (5 semillas) | 0.000 +- 0.000 (de 32) | 0.126 +- 0.038 (de 27) | -0.8 +- 8.4 | 7.4 de 19 | 3.6 | 0.096 +- 0.020 | 0.647 +- 0.005 | 19.5 +- 0.2 | 16.9 +- 0.4 |
| prueba anterior limpia | ia | cfc ensamble | 0.000 (de 32) | 0.111 (de 27) | -10.4 | 6.0 de 19 | 3.0 | 0.071 | 0.636 | 18.9 | 16.3 |
| prueba anterior limpia | ia | mamba (5 semillas) | 0.000 +- 0.000 (de 32) | 0.126 +- 0.038 (de 27) | -1.1 +- 6.6 | 7.8 de 19 | 2.2 | 0.237 +- 0.045 | 0.649 +- 0.053 | 33.8 +- 17.7 | 18.3 +- 0.9 |
| prueba anterior limpia | ia | mamba ensamble | 0.000 (de 32) | 0.111 (de 27) | -0.5 | 9.0 de 19 | 1.0 | 0.150 | 0.571 | 20.2 | 17.0 |
| prueba anterior limpia | humana | gru (5 semillas) | 0.000 +- 0.000 (de 32) | 0.104 +- 0.041 (de 25) | +29.3 +- 11.4 | 10.4 de 15 | 2.2 | 0.219 +- 0.046 | 0.657 +- 0.043 | 62.6 +- 5.3 | 43.7 +- 6.7 |
| prueba anterior limpia | humana | gru ensamble | 0.000 (de 32) | 0.120 (de 25) | +27.1 | 12.0 de 15 | 2.0 | 0.194 | 0.622 | 64.8 | 46.7 |
| prueba anterior limpia | humana | lstm (5 semillas) | 0.000 +- 0.000 (de 32) | 0.144 +- 0.032 (de 25) | +24.0 +- 2.6 | 11.6 de 15 | 2.2 | 0.184 +- 0.021 | 0.693 +- 0.014 | 65.8 +- 2.1 | 47.4 +- 3.0 |
| prueba anterior limpia | humana | lstm ensamble | 0.000 (de 32) | 0.160 (de 25) | +27.1 | 13.0 de 15 | 2.0 | 0.151 | 0.674 | 67.1 | 49.8 |
| prueba anterior limpia | humana | cfc (5 semillas) | 0.000 +- 0.000 (de 32) | 0.104 +- 0.032 (de 25) | +30.8 +- 20.1 | 12.4 de 15 | 2.0 | 0.183 +- 0.030 | 0.757 +- 0.017 | 62.2 +- 2.0 | 43.6 +- 2.0 |
| prueba anterior limpia | humana | cfc ensamble | 0.000 (de 32) | 0.080 (de 25) | +24.5 | 13.0 de 15 | 2.0 | 0.153 | 0.746 | 63.9 | 44.9 |
| prueba anterior limpia | humana | mamba (5 semillas) | 0.000 +- 0.000 (de 32) | 0.112 +- 0.039 (de 25) | +43.3 +- 16.4 | 12.6 de 15 | 1.6 | 0.236 +- 0.032 | 0.661 +- 0.035 | 63.7 +- 2.4 | 46.8 +- 1.7 |
| prueba anterior limpia | humana | mamba ensamble | 0.000 (de 32) | 0.080 (de 25) | +42.1 | 14.0 de 15 | 1.0 | 0.156 | 0.583 | 64.2 | 47.5 |
| prueba nueva | ia | gru (5 semillas) | 0.000 +- 0.000 (de 40) | 0.177 +- 0.051 (de 71) | -3.1 +- 0.7 | 0.0 de 1 | 0.4 | 0.122 +- 0.017 | 0.305 +- 0.060 | 14.9 +- 3.7 | 17.1 +- 4.1 |
| prueba nueva | ia | gru ensamble | 0.000 (de 40) | 0.268 (de 71) | -3.1 | 0.0 de 1 | 0.0 | 0.127 | 0.275 | 14.4 | 16.8 |
| prueba nueva | ia | lstm (5 semillas) | 0.000 +- 0.000 (de 40) | 0.076 +- 0.033 (de 71) | -2.8 | 0.0 de 1 | 0.8 | 0.181 +- 0.021 | 0.390 +- 0.017 | 6.1 +- 4.0 | 6.1 +- 3.6 |
| prueba nueva | ia | lstm ensamble | 0.000 (de 40) | 0.169 (de 71) | -2.9 | 0.0 de 1 | 0.0 | 0.137 | 0.373 | 5.1 | 5.4 |
| prueba nueva | ia | cfc (5 semillas) | 0.015 +- 0.030 (de 40) | 0.090 +- 0.046 (de 71) | -2.5 +- 0.3 | 0.0 de 1 | 0.4 | 0.111 +- 0.035 | 0.358 +- 0.020 | 23.5 +- 11.5 | 27.8 +- 14.7 |
| prueba nueva | ia | cfc ensamble | 0.000 (de 40) | 0.085 (de 71) | -2.8 | 0.0 de 1 | 0.0 | 0.106 | 0.352 | 16.6 | 19.6 |
| prueba nueva | ia | mamba (5 semillas) | 0.000 +- 0.000 (de 40) | 0.104 +- 0.019 (de 71) | -4.4 +- 0.7 | 0.0 de 1 | 0.4 | 0.128 +- 0.033 | 0.410 +- 0.055 | 3.5 +- 1.2 | 3.7 +- 1.5 |
| prueba nueva | ia | mamba ensamble | 0.000 (de 40) | 0.141 (de 71) | -4.1 | 0.0 de 1 | 0.0 | 0.072 | 0.347 | 3.3 | 3.6 |

- ewt = instante del cambio a incontrolado de la referencia menos el instante de la primera alerta (positivo = la alerta llega antes); mediana por corrida y despues media de las semillas.
- tiempo al peligro: error absoluto por fotograma, solo en los fotogramas anteriores al cambio a incontrolado de los videos con ese cambio (prueba anterior limpia, referencia ia: 19 videos, 5504 fotogramas; prueba anterior limpia, referencia humana: 15 videos, 10203 fotogramas; prueba nueva, referencia ia: 1 videos, 12 fotogramas).

## 4. alerta con alfa 0.05

| prueba | referencia | modelo | falsas alarmas sin fuego | falsas alarmas en controlados | ewt mediana (s) | alerta antes del cambio | sin alerta |
|---|---|---|---|---|---|---|---|
| prueba anterior limpia | ia | gru (5 semillas) | 0.000 +- 0.000 | 0.015 +- 0.018 | -36.3 +- 24.6 | 2.2 de 19 | 10.6 |
| prueba anterior limpia | ia | gru ensamble | 0.000 | 0.000 | -79.5 | 2.0 de 19 | 10.0 |
| prueba anterior limpia | ia | lstm (5 semillas) | 0.000 +- 0.000 | 0.000 +- 0.000 | -28.0 +- 13.8 | 2.0 de 19 | 11.6 |
| prueba anterior limpia | ia | lstm ensamble | 0.000 | 0.000 | -53.7 | 2.0 de 19 | 11.0 |
| prueba anterior limpia | ia | cfc (5 semillas) | 0.000 +- 0.000 | 0.007 +- 0.015 | -43.7 +- 37.6 | 1.4 de 19 | 12.0 |
| prueba anterior limpia | ia | cfc ensamble | 0.000 | 0.000 | -71.2 | 1.0 de 19 | 11.0 |
| prueba anterior limpia | ia | mamba (5 semillas) | 0.000 +- 0.000 | 0.089 +- 0.038 | -7.1 +- 2.3 | 5.4 de 19 | 3.8 |
| prueba anterior limpia | ia | mamba ensamble | 0.000 | 0.037 | -9.7 | 4.0 de 19 | 5.0 |
| prueba anterior limpia | humana | gru (5 semillas) | 0.000 +- 0.000 | 0.016 +- 0.020 | +11.9 +- 12.7 | 5.4 de 15 | 6.8 |
| prueba anterior limpia | humana | gru ensamble | 0.000 | 0.000 | +6.7 | 5.0 de 15 | 6.0 |
| prueba anterior limpia | humana | lstm (5 semillas) | 0.000 +- 0.000 | 0.000 +- 0.000 | +11.1 +- 4.6 | 4.4 de 15 | 7.6 |
| prueba anterior limpia | humana | lstm ensamble | 0.000 | 0.000 | +4.9 | 4.0 de 15 | 7.0 |
| prueba anterior limpia | humana | cfc (5 semillas) | 0.000 +- 0.000 | 0.008 +- 0.016 | +1.1 +- 9.5 | 3.8 de 15 | 8.2 |
| prueba anterior limpia | humana | cfc ensamble | 0.000 | 0.000 | -10.5 | 3.0 de 15 | 7.0 |
| prueba anterior limpia | humana | mamba (5 semillas) | 0.000 +- 0.000 | 0.088 +- 0.039 | +20.8 +- 2.0 | 11.0 de 15 | 2.0 |
| prueba anterior limpia | humana | mamba ensamble | 0.000 | 0.040 | +18.1 | 9.0 de 15 | 2.0 |
| prueba nueva | ia | gru (5 semillas) | 0.000 +- 0.000 | 0.008 +- 0.007 | - | 0.0 de 1 | 1.0 |
| prueba nueva | ia | gru ensamble | 0.000 | 0.000 | - | 0.0 de 1 | 1.0 |
| prueba nueva | ia | lstm (5 semillas) | 0.000 +- 0.000 | 0.003 +- 0.006 | - | 0.0 de 1 | 1.0 |
| prueba nueva | ia | lstm ensamble | 0.000 | 0.000 | - | 0.0 de 1 | 1.0 |
| prueba nueva | ia | cfc (5 semillas) | 0.000 +- 0.000 | 0.000 +- 0.000 | - | 0.0 de 1 | 1.0 |
| prueba nueva | ia | cfc ensamble | 0.000 | 0.000 | - | 0.0 de 1 | 1.0 |
| prueba nueva | ia | mamba (5 semillas) | 0.000 +- 0.000 | 0.059 +- 0.011 | -4.6 +- 0.3 | 0.0 de 1 | 0.6 |
| prueba nueva | ia | mamba ensamble | 0.000 | 0.028 | - | 0.0 de 1 | 1.0 |

## 5. comparacion con el cap. 5 en la prueba anterior limpia

mismos videos, mismas referencias y mismos remuestreos. cap. 5: salidas congeladas de sus 20 modelos (5 semillas por modelo). fase 3: los 20 modelos del paso 5. diferencia = fase 3 - cap. 5 (media de las 5 semillas); ic pareado por bootstrap de videos; valor p por la aproximacion normal del bootstrap y correccion de holm sobre las 32 comparaciones.

### 5.1 metricas por segundo

| modelo | referencia | metrica | cap. 5 | fase 3 | diferencia [ic 95 %] | p | p de holm | ic sin el cero tras holm |
|---|---|---|---|---|---|---|---|---|
| gru | ia | f1 macro | 0.513 +- 0.016 | 0.481 +- 0.046 | -0.032 [-0.091, +0.035] | 0.3284 | 1.0000 | no |
| gru | ia | kappa lineal | 0.351 +- 0.032 | 0.358 +- 0.042 | +0.007 [-0.077, +0.103] | 0.8809 | 1.0000 | no |
| gru | ia | f1 binario | 0.687 +- 0.006 | 0.668 +- 0.028 | -0.019 [-0.077, +0.052] | 0.5619 | 1.0000 | no |
| gru | ia | f1 de propagacion | 0.793 +- 0.011 | 0.742 +- 0.045 | -0.051 [-0.106, +0.014] | 0.0893 | 1.0000 | no |
| gru | humana | f1 macro | 0.508 +- 0.018 | 0.514 +- 0.041 | +0.006 [-0.060, +0.068] | 0.8444 | 1.0000 | no |
| gru | humana | kappa lineal | 0.368 +- 0.037 | 0.403 +- 0.040 | +0.035 [-0.053, +0.115] | 0.4310 | 1.0000 | no |
| gru | humana | f1 binario | 0.691 +- 0.016 | 0.699 +- 0.024 | +0.007 [-0.058, +0.072] | 0.8209 | 1.0000 | no |
| gru | humana | f1 de propagacion | 0.792 +- 0.015 | 0.760 +- 0.045 | -0.032 [-0.082, +0.022] | 0.2455 | 1.0000 | no |
| lstm | ia | f1 macro | 0.435 +- 0.018 | 0.459 +- 0.027 | +0.024 [-0.021, +0.069] | 0.3026 | 1.0000 | no |
| lstm | ia | kappa lineal | 0.291 +- 0.029 | 0.314 +- 0.028 | +0.023 [-0.033, +0.085] | 0.4448 | 1.0000 | no |
| lstm | ia | f1 binario | 0.597 +- 0.028 | 0.607 +- 0.022 | +0.010 [-0.032, +0.055] | 0.6581 | 1.0000 | no |
| lstm | ia | f1 de propagacion | 0.648 +- 0.056 | 0.684 +- 0.057 | +0.036 [-0.007, +0.089] | 0.1507 | 1.0000 | no |
| lstm | humana | f1 macro | 0.454 +- 0.011 | 0.486 +- 0.034 | +0.032 [-0.002, +0.071] | 0.1008 | 1.0000 | no |
| lstm | humana | kappa lineal | 0.340 +- 0.029 | 0.364 +- 0.022 | +0.025 [-0.021, +0.086] | 0.3625 | 1.0000 | no |
| lstm | humana | f1 binario | 0.656 +- 0.031 | 0.662 +- 0.020 | +0.005 [-0.025, +0.038] | 0.7391 | 1.0000 | no |
| lstm | humana | f1 de propagacion | 0.695 +- 0.055 | 0.722 +- 0.050 | +0.028 [-0.004, +0.067] | 0.1231 | 1.0000 | no |
| cfc | ia | f1 macro | 0.431 +- 0.011 | 0.463 +- 0.011 | +0.032 [-0.015, +0.081] | 0.1900 | 1.0000 | no |
| cfc | ia | kappa lineal | 0.285 +- 0.029 | 0.368 +- 0.012 | +0.083 [+0.013, +0.164] | 0.0328 | 1.0000 | no |
| cfc | ia | f1 binario | 0.601 +- 0.011 | 0.633 +- 0.014 | +0.033 [-0.015, +0.084] | 0.1833 | 1.0000 | no |
| cfc | ia | f1 de propagacion | 0.669 +- 0.015 | 0.682 +- 0.025 | +0.013 [-0.031, +0.061] | 0.5807 | 1.0000 | no |
| cfc | humana | f1 macro | 0.448 +- 0.041 | 0.470 +- 0.027 | +0.022 [-0.020, +0.059] | 0.2962 | 1.0000 | no |
| cfc | humana | kappa lineal | 0.328 +- 0.054 | 0.393 +- 0.026 | +0.065 [-0.006, +0.136] | 0.0801 | 1.0000 | no |
| cfc | humana | f1 binario | 0.658 +- 0.030 | 0.675 +- 0.010 | +0.017 [-0.032, +0.064] | 0.4710 | 1.0000 | no |
| cfc | humana | f1 de propagacion | 0.712 +- 0.012 | 0.713 +- 0.015 | +0.002 [-0.046, +0.047] | 0.9393 | 1.0000 | no |
| mamba | ia | f1 macro | 0.503 +- 0.019 | 0.513 +- 0.032 | +0.011 [-0.039, +0.069] | 0.7102 | 1.0000 | no |
| mamba | ia | kappa lineal | 0.357 +- 0.034 | 0.406 +- 0.036 | +0.048 [-0.008, +0.116] | 0.1399 | 1.0000 | no |
| mamba | ia | f1 binario | 0.671 +- 0.018 | 0.687 +- 0.033 | +0.015 [-0.029, +0.067] | 0.5242 | 1.0000 | no |
| mamba | ia | f1 de propagacion | 0.798 +- 0.014 | 0.763 +- 0.040 | -0.035 [-0.073, +0.007] | 0.0829 | 1.0000 | no |
| mamba | humana | f1 macro | 0.543 +- 0.022 | 0.558 +- 0.008 | +0.016 [-0.035, +0.071] | 0.5713 | 1.0000 | no |
| mamba | humana | kappa lineal | 0.400 +- 0.025 | 0.451 +- 0.013 | +0.051 [-0.012, +0.121] | 0.1345 | 1.0000 | no |
| mamba | humana | f1 binario | 0.704 +- 0.014 | 0.718 +- 0.012 | +0.014 [-0.031, +0.064] | 0.5514 | 1.0000 | no |
| mamba | humana | f1 de propagacion | 0.813 +- 0.014 | 0.783 +- 0.022 | -0.030 [-0.069, +0.009] | 0.1293 | 1.0000 | no |

### 5.2 alerta (alfa 0.1), confiabilidad y tiempo al peligro (cap. 5 / fase 3)

| modelo | referencia | falsas alarmas sin fuego | falsas alarmas en controlados | ewt mediana (s) | alerta antes del cambio | ece | mae del tiempo al peligro (s) | mediana del error (s) | map 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| gru | ia | 0.000 +- 0.000 / 0.000 +- 0.000 | 0.193 +- 0.064 / 0.096 +- 0.038 | -15.3 +- 13.2 / -5.0 +- 3.3 | 5.4 / 6.0 de 19 | 0.280 +- 0.028 / 0.182 +- 0.050 | 26.0 +- 2.2 / 19.3 +- 1.7 | 20.5 +- 2.0 / 16.4 +- 1.5 | 0.258 +- 0.020 / 0.248 +- 0.024 |
| gru | humana | 0.000 +- 0.000 / 0.000 +- 0.000 | 0.160 +- 0.072 / 0.104 +- 0.041 | +20.9 +- 9.7 / +29.3 +- 11.4 | 9.6 / 10.4 de 15 | 0.303 +- 0.020 / 0.219 +- 0.046 | 58.2 +- 1.2 / 62.6 +- 5.3 | 39.7 +- 3.0 / 43.7 +- 6.7 | 0.108 +- 0.022 / 0.081 +- 0.020 |
| lstm | ia | 0.000 +- 0.000 / 0.000 +- 0.000 | 0.252 +- 0.064 / 0.163 +- 0.038 | -1.6 +- 5.7 / -11.7 +- 1.1 | 6.4 / 4.6 de 19 | 0.239 +- 0.014 / 0.106 +- 0.037 | 21.4 +- 1.9 / 20.8 +- 1.6 | 18.8 +- 2.9 / 17.7 +- 1.8 | 0.205 +- 0.016 / 0.161 +- 0.019 |
| lstm | humana | 0.000 +- 0.000 / 0.000 +- 0.000 | 0.232 +- 0.047 / 0.144 +- 0.032 | +29.0 +- 5.4 / +24.0 +- 2.6 | 9.6 / 11.6 de 15 | 0.303 +- 0.020 / 0.184 +- 0.021 | 59.7 +- 2.3 / 65.8 +- 2.1 | 41.3 +- 2.6 / 47.4 +- 3.0 | 0.123 +- 0.026 / 0.103 +- 0.016 |
| cfc | ia | 0.000 +- 0.000 / 0.000 +- 0.000 | 0.222 +- 0.052 / 0.126 +- 0.038 | -6.4 +- 4.9 / -0.8 +- 8.4 | 7.0 / 7.4 de 19 | 0.173 +- 0.013 / 0.096 +- 0.020 | 19.2 +- 1.8 / 19.5 +- 0.2 | 16.5 +- 1.3 / 16.9 +- 0.4 | 0.169 +- 0.033 / 0.234 +- 0.026 |
| cfc | humana | 0.000 +- 0.000 / 0.000 +- 0.000 | 0.200 +- 0.067 / 0.104 +- 0.032 | +28.9 +- 8.9 / +30.8 +- 20.1 | 11.4 / 12.4 de 15 | 0.241 +- 0.021 / 0.183 +- 0.030 | 63.3 +- 2.9 / 62.2 +- 2.0 | 45.8 +- 3.1 / 43.6 +- 2.0 | 0.117 +- 0.048 / 0.145 +- 0.059 |
| mamba | ia | 0.000 +- 0.000 / 0.000 +- 0.000 | 0.074 +- 0.000 / 0.126 +- 0.038 | -5.7 +- 3.7 / -1.1 +- 6.6 | 5.4 / 7.8 de 19 | 0.195 +- 0.028 / 0.237 +- 0.045 | 88.8 +- 53.4 / 33.8 +- 17.7 | 22.6 +- 3.3 / 18.3 +- 0.9 | 0.205 +- 0.017 / 0.258 +- 0.008 |
| mamba | humana | 0.000 +- 0.000 / 0.000 +- 0.000 | 0.080 +- 0.000 / 0.112 +- 0.039 | +29.0 +- 15.6 / +43.3 +- 16.4 | 9.8 / 12.6 de 15 | 0.186 +- 0.023 / 0.236 +- 0.032 | 77.5 +- 18.6 / 63.7 +- 2.4 | 41.3 +- 1.9 / 46.8 +- 1.7 | 0.094 +- 0.039 / 0.135 +- 0.036 |

## controles

- pesos y umbrales: los 20 archivos `final.pt` y `umbrales.json` tienen el sha256 de la declaracion.
- vectores: la prueba anterior armada con la normalizacion del cap. 5 es identica a `runs_fuego/escena_v2/prueba.npz` (si); con la normalizacion del paso 4 solo cambian x y c (si).
- cap. 5 en la prueba anterior completa contra `resultados/cap5/bloque2.json`: 920 valores, diferencia maxima 0.00e+00.
- cap. 5 en la prueba anterior limpia contra `resultados/fuga/metricas_prueba_limpia.json`: 160 valores, diferencia maxima 0.00e+00.
- referencias de la prueba anterior limpia (videos, segundos, metas y videos sin fuego) iguales a las del cap. 5: si; tiempo al peligro de referencia igual: si.
- tiempo de la evaluacion: 0.7 min.
