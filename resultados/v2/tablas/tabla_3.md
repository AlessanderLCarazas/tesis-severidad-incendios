# tabla 3. prueba anterior sin fuga, etiquetas de la ia

| modelo | falsas sin fuego antes | falsas sin fuego despues | falsas en controlados antes | falsas en controlados despues | ece antes | ece despues | error tau (s) antes | error tau (s) despues |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gru | 0.0 % | 0.0 % | 19.3 % | 9.6 % | 0.280 | 0.182 | 20.479 | 16.433 |
| lstm | 0.0 % | 0.0 % | 25.2 % | 16.3 % | 0.239 | 0.106 | 18.807 | 17.702 |
| cfc | 0.0 % | 0.0 % | 22.2 % | 12.6 % | 0.173 | 0.096 | 16.510 | 16.949 |
| mamba | 0.0 % | 0.0 % | 7.4 % | 12.6 % | 0.195 | 0.237 | 22.625 | 18.298 |

* antes = cap. 5, despues = fase 3; media de 5 semillas; alerta con alfa 0.1
* falsas = falsas alarmas; menos es mejor en todas las columnas
