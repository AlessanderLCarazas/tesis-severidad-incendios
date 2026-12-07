# holm entre modelos con la familia del cap. 5 (solo referencia de la ia)

- familia: comparaciones pareadas entre modelos del cap. 5 (bloque fase F, 5 semillas y Mamba): gru - cfc, gru - gradient boosting, mamba - gru y mamba - cfc, en f1 macro y kappa, solo referencia de la ia, dentro de cada prueba (anterior sin fuga y nueva).
- metodo: bootstrap pareado por video con los mismos pesos para los dos modelos (1000 remuestreos, semilla 42, pesos_bootstrap de evaluacion_cap5.py), modelos temporales con sus 5 semillas promediadas (muestras_modelo), gradient boosting una corrida; p bilateral con aproximacion normal (p_normal); holm de evaluacion_cap5.py con alfa 0.05.
- familia de las 16 comparaciones (8 por prueba); p_holm_prueba repite holm dentro de cada prueba (8).
- controles: las 20 corridas de cada prueba reproducen `resultados/v2/prueba/metricas.json`, gradient boosting reproduce `resultados/v2/tesis/referencias_v2.json` y los puntos e ic de f1 y kappa de cada modelo son los del cuadro 5.4 (diferencia maxima 0.0e+00).
- resultado: 0 de 16 significativas tras holm con la familia de 16; dentro de cada prueba: prueba anterior sin fuga 0 de 8, prueba nueva 0 de 8; ic sin el cero antes de corregir: 2 de 16.

| prueba | comparacion | metrica | x | y | diferencia x - y [ic 95 %] | p | p holm (16) | p holm (8, dentro de la prueba) |
|---|---|---|---|---|---|---|---|---|
| prueba anterior sin fuga | gru - cfc | f1 | 0.481 | 0.463 | +0.018 [-0.037; +0.069] | 0.5071 | 1.0000 | 1.0000 |
| prueba anterior sin fuga | gru - gradient boosting | f1 | 0.481 | 0.467 | +0.014 [-0.067; +0.091] | 0.7254 | 1.0000 | 1.0000 |
| prueba anterior sin fuga | mamba - gru | f1 | 0.513 | 0.481 | +0.032 [-0.025; +0.081] | 0.2407 | 1.0000 | 1.0000 |
| prueba anterior sin fuga | mamba - cfc | f1 | 0.513 | 0.463 | +0.050 [-0.011; +0.109] | 0.1027 | 1.0000 | 0.8213 |
| prueba anterior sin fuga | gru - cfc | kappa | 0.358 | 0.368 | -0.010 [-0.102; +0.083] | 0.8280 | 1.0000 | 1.0000 |
| prueba anterior sin fuga | gru - gradient boosting | kappa | 0.358 | 0.315 | +0.044 [-0.066; +0.159] | 0.4684 | 1.0000 | 1.0000 |
| prueba anterior sin fuga | mamba - gru | kappa | 0.406 | 0.358 | +0.047 [-0.033; +0.123] | 0.2353 | 1.0000 | 1.0000 |
| prueba anterior sin fuga | mamba - cfc | kappa | 0.406 | 0.368 | +0.038 [-0.047; +0.122] | 0.3803 | 1.0000 | 1.0000 |
| prueba nueva | gru - cfc | f1 | 0.600 | 0.538 | +0.062 [-0.027; +0.143] | 0.1710 | 1.0000 | 0.9073 |
| prueba nueva | gru - gradient boosting | f1 | 0.600 | 0.548 | +0.052 [-0.082; +0.177] | 0.4399 | 1.0000 | 1.0000 |
| prueba nueva | mamba - gru | f1 | 0.559 | 0.600 | -0.041 [-0.094; -0.006] | 0.0654 | 0.9805 | 0.4575 |
| prueba nueva | mamba - cfc | f1 | 0.559 | 0.538 | +0.021 [-0.074; +0.081] | 0.6020 | 1.0000 | 1.0000 |
| prueba nueva | gru - cfc | kappa | 0.670 | 0.556 | +0.114 [-0.038; +0.245] | 0.1512 | 1.0000 | 0.9073 |
| prueba nueva | gru - gradient boosting | kappa | 0.670 | 0.505 | +0.165 [-0.061; +0.350] | 0.1691 | 1.0000 | 0.9073 |
| prueba nueva | mamba - gru | kappa | 0.571 | 0.670 | -0.099 [-0.193; -0.034] | 0.0171 | 0.2739 | 0.1370 |
| prueba nueva | mamba - cfc | kappa | 0.571 | 0.556 | +0.015 [-0.151; +0.111] | 0.8263 | 1.0000 | 1.0000 |

\* significativa con alfa 0.05 despues de holm.

## la misma familia en el cap. 5 (solo las 8 de la ia; en el cap. 5 el bloque tenia 16 con la referencia humana)

| comparacion | diferencia [ic 95 %] | p | significativa tras holm en el bloque |
|---|---|---|---|
| gru - cfc, f1, ia (5 semillas) | +0.068 [-0.004; +0.135] | 0.0527 | no |
| gru - gradient boosting, f1, ia (5 semillas) | +0.084 [-0.002; +0.158] | 0.0467 | no |
| mamba - gru, f1, ia (5 semillas) | -0.000 [-0.058; +0.050] | 0.9892 | no |
| mamba - cfc, f1, ia (5 semillas) | +0.067 [-0.010; +0.140] | 0.0813 | no |
| gru - cfc, kappa, ia (5 semillas) | +0.053 [-0.045; +0.147] | 0.2838 | no |
| gru - gradient boosting, kappa, ia (5 semillas) | +0.092 [-0.044; +0.223] | 0.1771 | no |
| mamba - gru, kappa, ia (5 semillas) | +0.015 [-0.073; +0.101] | 0.7388 | no |
| mamba - cfc, kappa, ia (5 semillas) | +0.068 [-0.040; +0.173] | 0.2159 | no |
