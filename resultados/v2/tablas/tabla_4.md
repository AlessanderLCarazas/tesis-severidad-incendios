# tabla 4. prueba nueva, etiquetas de la ia (fase 3)

| modelo | f1 | kappa | f1 binario | f1 propagacion | falsas alarmas sin fuego |
| :--- | ---: | ---: | ---: | ---: | ---: |
| gru | 0.600 | 0.670 | 0.777 | 0.757 | 0.0 % |
| lstm | 0.525 | 0.519 | 0.640 | 0.652 | 0.0 % |
| cfc | 0.538 | 0.556 | 0.692 | 0.681 | 1.5 % |
| mamba | 0.559 | 0.571 | 0.711 | 0.692 | 0.0 % |

* solo fase 3 (el cap. 5 no se evaluo en esta prueba); 98 videos con fuego y 40 sin fuego; media de 5 semillas; alfa 0.1
* f1 = f1 macro de 3 niveles; f1 binario = controlado contra propagacion; f1 propagacion = f1 de esa clase
