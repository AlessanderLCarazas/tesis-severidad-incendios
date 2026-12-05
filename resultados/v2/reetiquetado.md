# reetiquetado con el protocolo v2 de los videos de entrenamiento, validacion y calibracion con etiqueta v1

generado por `python resultados/v2/reetiquetar.py comparar`. etiquetas nuevas en `datos_ampliacion/reetiquetado/etiquetas_ia_reetiquetado.csv` (aparte; `resultados/etiquetas_ia.csv` no se toca). comparacion por video en `datos_ampliacion/reetiquetado/comparacion_v1_v2.csv`.

videos en la lista: 135 | con etiqueta v2 valida: 135 | sin etiqueta v2: 0

## cambia la etiqueta (tipo: descartado, nivel inicial y cambios)

| conjunto | videos | cambian |
|---|---|---|
| entrenamiento | 96 | 4 |
| validacion | 19 | 0 |
| calibracion | 20 | 0 |
| total | 135 | 4 |

## cambia el nivel inicial

| conjunto | videos | cambian |
|---|---|---|
| entrenamiento | 96 | 4 |
| validacion | 19 | 0 |
| calibracion | 20 | 0 |
| total | 135 | 4 |

## cambia el nivel maximo

| conjunto | videos | cambian |
|---|---|---|
| entrenamiento | 96 | 4 |
| validacion | 19 | 0 |
| calibracion | 20 | 0 |
| total | 135 | 4 |

## tipo v1 contra tipo v2

| v1 \ v2 | controlado | incipiente | incontrolado |
|---|---|---|---|
| controlado | 94 | 1 | 0 |
| incipiente | 1 | 5 | 0 |
| incontrolado | 1 | 1 | 32 |

## cambios de nivel

| conjunto | videos con cambio v1 | videos con cambio v2 | cambios v1 | cambios v2 | cambios nuevos |
|---|---|---|---|---|---|
| entrenamiento | 0 | 0 | 0 | 0 | 0 |
| validacion | 0 | 0 | 0 | 0 | 0 |
| calibracion | 0 | 0 | 0 | 0 | 0 |
| total | 0 | 0 | 0 | 0 | 0 |

videos de calibracion que hoy calibran el umbral (`calibra_umbral` = si): 13; con v2 dejan de ser controlados sin cambio: 0

## videos que cambian de etiqueta

| video | conjunto | tipo v1 | tipo v2 | motivo v2 |
|---|---|---|---|---|
| 2059427371.mp4 | entrenamiento | controlado | incipiente | quema abierta de paja y carton en el suelo, sin fuente delimitada, un solo monton que se consume. |
| 240_F_1238741685_0xAv4eqbTOkvpWEu2GclQ02AWdPDGJWE_ST.mp4 | entrenamiento | incontrolado | incipiente | monton de madera y desechos ardiendo junto a un muro, sin contencion, de tamano estable; un solo foco. |
| 240_F_1423397833_DYXXpUYFOnbRYvgFCNZe9T9Ubevejqdd_ST.mp4 | entrenamiento | incipiente | controlado | hoguera ceremonial de una torre de madera, quema planificada con personas cerca, tamano estable y sin propagacion. |
| 240_F_1576088520_EZ9YsImp0nG5iWMdFfbktAcp43iccmO0_ST.mp4 | entrenamiento | incontrolado | controlado | brasas y llamas pequenas en un monton de ramas, estables, sin propagacion visible. |
