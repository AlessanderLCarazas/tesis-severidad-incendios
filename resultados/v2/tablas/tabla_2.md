# tabla 2. prueba anterior sin fuga: f1 macro y kappa

| modelo | f1 ia antes | f1 ia despues | kappa ia antes | kappa ia despues | f1 humana antes | f1 humana despues | kappa humana antes | kappa humana despues |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gru | 0.513 | 0.481 | 0.351 | 0.358 | 0.508 | 0.514 | 0.368 | 0.403 |
| lstm | 0.435 | 0.459 | 0.291 | 0.314 | 0.454 | 0.486 | 0.340 | 0.364 |
| cfc | 0.431 | 0.463 | 0.285 | 0.368 | 0.448 | 0.470 | 0.328 | 0.393 |
| mamba | 0.503 | 0.513 | 0.357 | 0.406 | 0.543 | 0.558 | 0.400 | 0.451 |

* antes = cap. 5, despues = fase 3; media de 5 semillas; f1 = f1 macro
* diferencias significativas (holm): 0 de 16
