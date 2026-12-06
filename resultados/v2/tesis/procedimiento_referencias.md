# fase 3: referencias con la particion v2 (procedimiento fijado antes de evaluar las pruebas)

fecha: 2026-12-06 16:26:01. lo escribe `python resultados/v2/cuadros_tesis_v2.py referencias` antes de entrenar las referencias y antes de leer las pruebas.

estado al escribir esto: el control del cap. 5 paso (`resultados/v2/tesis/control_cap5.json`). el codigo de este script reproduce `bloque2.json`, `metricas_prueba_limpia.json`, `e9_nivel.tex`, `e9_alerta.tex` y `b8_tiempo_peligro_5s.tex`, los modelos guardados de gradient boosting y regresion logistica con sus umbrales, las salidas, umbrales y busqueda de la regla, y la clase mayoritaria del cap. 5. ninguna de las 4 referencias se entreno ni se evaluo antes con la particion v2.

## que se entrena y con que

- gradient boosting: `HistGradientBoostingClassifier(class_weight="balanced", random_state=42)`; regresion logistica: `LogisticRegression(class_weight="balanced", max_iter=3000, random_state=42)`. son los del cap. 5 (`fase_e_final.py`).
- entrada de los dos: media por segundo del vector de escena normalizado (la normalizacion del paso 4, ajustada solo con el entrenamiento v2), de `datos_ampliacion/escena_v2/entrenamiento_validacion.npz` (entrenamiento + validacion v2).
- etiquetas: en los videos sin fuego, controlado en todos los segundos; en los de fuego, el nivel de la ia en cada segundo del tramo util.
- prediccion: la clase mas probable de cada segundo; riesgo = 0.5 p(incipiente) + p(incontrolado).
- regla sin aprendizaje: el procedimiento de `regla_cap5.py` con el area de deteccion de fuego y de humo sin normalizar, en los fotogramas de tramos con al menos 10 fotogramas. candidatos: 0 y los percentiles 5 a 95 (cada 5) por fotograma; todas las combinaciones con umbral incipiente <= incontrolado en fuego y en humo; se ordenan por f1 macro por segundo sin histeresis y las 50 mejores se vuelven a medir con la histeresis de 2 s; gana la de mayor f1. en el cap. 5 la busqueda se hizo en validacion; aqui se hace en los videos de fuego de entrenamiento + validacion v2 con etiquetas de la ia. riesgo de la regla: max(area de fuego / umbral incontrolado de fuego, area de humo / umbral incontrolado de humo), sin tope.
- clase mayoritaria: el nivel con mas segundos en las etiquetas de la ia de entrenamiento + validacion v2; riesgo 0, sin alerta.
- umbral de alerta (gradient boosting, regresion logistica y regla): conformal por video con el riesgo maximo de los 51 videos de calibracion del paso 5 (los 52 del cap. 5 sin 1686569285.mp4), alfa 0.1 (principal) y 0.05.
- decision: la configuracion congelada del cap. 5 (histeresis de 2 s, factor de desactivacion 0.8, permanencia de la alerta de 2 s).

## como se evaluan

- una sola vez, en la prueba anterior sin fuga (86 videos: los 102 de la prueba anterior menos los 16 de `resultados/fuga/prueba_excluidos.csv`) y en la prueba nueva (138 videos), con los escenarios del paso 6 (`escenario` de `evaluar_prueba_v2.py`) y las funciones `decidir` y `medir` de `evaluacion_cap5.py`.
- una sola referencia en las dos pruebas: las etiquetas de la ia (regla de la tesis desde el 2026-12-06).
- antes de medir las referencias se comprueba que esos escenarios reproducen las 5 semillas de la gru de `resultados/v2/prueba/metricas.json` (metricas por corrida e ic).
- ic 95 %: bootstrap de videos con los mismos 1000 remuestreos (semilla 42) del paso 6.
- nada se ajusta con las pruebas y los resultados no cambian nada de lo anterior. el script no vuelve a evaluar si ya existe `resultados/v2/tesis/referencias_v2.json`.
