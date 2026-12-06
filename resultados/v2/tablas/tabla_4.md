# tabla 4. prueba nueva, etiquetas de la ia (fase 3)

| modelo | f1 | kappa | f1 binario | falsas alarmas sin fuego |
| :--- | ---: | ---: | ---: | ---: |
| gru | 0.600 | 0.670 | 0.777 | 0.0 % |
| lstm | 0.525 | 0.519 | 0.640 | 0.0 % |
| cfc | 0.538 | 0.556 | 0.692 | 1.5 % |
| mamba | 0.559 | 0.571 | 0.711 | 0.0 % |

* solo fase 3 (el cap. 5 no se evaluo en esta prueba); media de 5 semillas; alerta con alfa 0.1
* f1 = f1 macro; f1 binario = controlado contra propagacion; 98 videos con fuego y 40 sin fuego
