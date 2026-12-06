# tabla 2. prueba anterior sin fuga, etiquetas de la ia: f1 y kappa

| modelo | f1 antes | f1 despues | kappa antes | kappa despues | f1 binario antes | f1 binario despues | f1 propagacion antes | f1 propagacion despues |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gru | 0.513 | 0.481 | 0.351 | 0.358 | 0.687 | 0.668 | 0.793 | 0.742 |
| lstm | 0.435 | 0.459 | 0.291 | 0.314 | 0.597 | 0.607 | 0.648 | 0.684 |
| cfc | 0.431 | 0.463 | 0.285 | 0.368 | 0.601 | 0.633 | 0.669 | 0.682 |
| mamba | 0.503 | 0.513 | 0.357 | 0.406 | 0.671 | 0.687 | 0.798 | 0.763 |

* antes = cap. 5, despues = fase 3; media de 5 semillas; diferencias significativas (holm, familia de la ia): 0 de 16
* f1 = f1 macro de 3 niveles; f1 binario = controlado contra propagacion; f1 propagacion = f1 de esa clase
