# fase 3, paso 3: particion nueva

generado por `python resultados/v2/particion_v2.py`. no se entreno nada; la prueba anterior y la prueba nueva no se usaron para decidir.

## conjuntos

| conjunto | videos | con fuego | sin fuego | de la particion actual | nuevos | grupos de escena | horas | cuentan para el umbral conformal |
|---|---|---|---|---|---|---|---|---|
| entrenamiento | 782 | 484 | 298 | 315 | 467 | 598 | 7.39 | - |
| validacion | 75 | 47 | 28 | 75 | 0 | 63 | 0.84 | - |
| calibracion | 72 | 45 | 27 | 72 | 0 | 71 | 1.34 | 52 |
| prueba | 102 | 70 | 32 | 102 | 0 | 96 | 1.42 | - |
| prueba_nueva | 138 | 98 | 40 | 0 | 138 | 125 | 0.76 | - |

prueba anterior limpia (sin los 16 de `resultados/fuga/prueba_excluidos.csv`): 86 videos.

umbral conformal en el paso 5: 51 videos de calibracion (los 52 de la tabla menos 1; ver decisiones al final).

## tipo de video por conjunto (segun la ia)

| tipo | entrenamiento | validacion | calibracion | prueba | prueba_nueva | excluido | fuera |
|---|---|---|---|---|---|---|---|
| sin_fuego | 298 | 28 | 27 | 32 | 40 | 0 | 0 |
| controlado | 299 | 25 | 25 | 30 | 71 | 11 | 1 |
| incipiente | 36 | 4 | 4 | 5 | 8 | 3 | 1 |
| incontrolado | 119 | 12 | 11 | 9 | 17 | 14 | 1 |
| controlado_a_incipiente | 1 | 0 | 0 | 5 | 1 | 0 | 0 |
| controlado_a_incontrolado | 3 | 1 | 1 | 6 | 0 | 0 | 0 |
| incipiente_a_incontrolado | 26 | 5 | 4 | 15 | 1 | 0 | 3 |
| descartado | 0 | 0 | 0 | 0 | 0 | 0 | 11 |

## salida del entrenamiento por fuga

- por los grupos de fuga de la fase 2 (`particion_corregida.csv`): 28 videos.
- por grupos nuevos al juntar con los videos nuevos (paso 3): 0 videos.

| motivo | videos |
|---|---|
| mismo grupo de fuga que prueba | 8 |
| mismo grupo de fuga que validacion | 5 |
| mismo grupo de fuga que calibracion y fuera y prueba | 5 |
| mismo grupo de fuga que calibracion | 4 |
| mismo grupo de fuga que prueba y validacion | 4 |
| mismo grupo de fuga que calibracion y prueba | 2 |

## comprobacion de grupos de escena o evento

- grupos de escena: 928, armados con el grupo de origen de cada video, su origen en `metadatos_videos.csv` y los 145 pares con veredicto misma_escena, mismo_evento, misma_sesion o dudoso de `revision_particion_actual.csv` y `revision_visual.csv` (union transitiva; los videos excluidos o fuera tambien unen grupos).
- la prueba anterior se cuenta en dos partes: `prueba` (limpia) y `prueba_no_limpia` (los excluidos de la prueba limpia).

| conjuntos del grupo | grupos | ids de grupo |
|---|---|---|
| calibracion / prueba_no_limpia | 3 | 44, 122, 447 |
| calibracion / prueba_no_limpia / validacion | 1 | 53 |
| calibracion / validacion | 2 | 157, 752 |
| prueba / prueba_nueva | 28 | 136, 155, 159, 188, 198, 199, 206, 216, 236, 240, 275, 276, 278, 321, 355, 356, 362, 363, 411, 430, 443, 457, 578, 598, 607, 890, 894, 897 |
| prueba_no_limpia / validacion | 1 | 121 |

videos de los grupos entre la prueba anterior y la prueba nueva: prueba sin_fuego 28, prueba_nueva sin_fuego 40.

grupo 44 (calibracion / prueba_no_limpia):

- 12857999_3840_2160_24fps.mp4 (prueba_no_limpia)
- 12858009_3840_2160_24fps.mp4 (calibracion)
- 12858021_3840_2160_24fps.mp4 (prueba_no_limpia)
- 12858041_3840_2160_24fps.mp4 (prueba_no_limpia)
- enlace: 12857999_3840_2160_24fps.mp4 - 12858009_3840_2160_24fps.mp4: mismo_evento
- enlace: 12857999_3840_2160_24fps.mp4 - 12858015_3840_2160_24fps.mp4: mismo_evento
- enlace: 12858009_3840_2160_24fps.mp4 - 12858015_3840_2160_24fps.mp4: mismo_evento
- enlace: 12858009_3840_2160_24fps.mp4 - 12858021_3840_2160_24fps.mp4: mismo_evento
- enlace: 12858009_3840_2160_24fps.mp4 - 12858041_3840_2160_24fps.mp4: mismo_evento
- enlace: 12858015_3840_2160_24fps.mp4 - 12858021_3840_2160_24fps.mp4: mismo_evento
- enlace: 12858015_3840_2160_24fps.mp4 - 12858041_3840_2160_24fps.mp4: mismo_evento

grupo 53 (calibracion / prueba_no_limpia / validacion):

- 13228831_3840_2160_30fps.mp4 (calibracion)
- 13228967_3840_2160_30fps.mp4 (validacion)
- 13229149_3840_2160_30fps.mp4 (prueba_no_limpia)
- enlace: 13228831_3840_2160_30fps.mp4 - 13228967_3840_2160_30fps.mp4: mismo_evento
- enlace: 13228831_3840_2160_30fps.mp4 - 13229149_3840_2160_30fps.mp4: mismo_evento
- enlace: 13228955_3840_2160_30fps.mp4 - 13228831_3840_2160_30fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 13228955_3840_2160_30fps.mp4 - 13228967_3840_2160_30fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 13228967_3840_2160_30fps.mp4 - 13229149_3840_2160_30fps.mp4: mismo_evento

grupo 121 (prueba_no_limpia / validacion):

- 14294874_3840_2160_24fps.mp4 (validacion)
- 14294952_3840_2160_24fps.mp4 (prueba_no_limpia)
- enlace: 14294874_3840_2160_24fps.mp4 - 14294880_3840_2160_24fps.mp4: mismo_evento
- enlace: 14294874_3840_2160_24fps.mp4 - 14294945_3840_2160_24fps.mp4: mismo_evento
- enlace: 14294874_3840_2160_24fps.mp4 - 14294952_3840_2160_24fps.mp4: mismo_evento
- enlace: 14294874_3840_2160_24fps.mp4 - 14294964_3840_2160_24fps.mp4: mismo_evento
- enlace: 14294874_3840_2160_24fps.mp4 - 14294970_3840_2160_24fps.mp4: mismo_evento
- enlace: 14294880_3840_2160_24fps.mp4 - 14294952_3840_2160_24fps.mp4: mismo_evento
- enlace: 14294886_3840_2160_24fps.mp4 - 14294874_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14294886_3840_2160_24fps.mp4 - 14294952_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14294945_3840_2160_24fps.mp4 - 14294952_3840_2160_24fps.mp4: misma_escena
- enlace: 14294952_3840_2160_24fps.mp4 - 14294964_3840_2160_24fps.mp4: mismo_evento
- enlace: 14294952_3840_2160_24fps.mp4 - 14294970_3840_2160_24fps.mp4: mismo_evento

grupo 122 (calibracion / prueba_no_limpia):

- 14296616_3840_2160_24fps.mp4 (calibracion)
- 14296658_3840_2160_24fps.mp4 (prueba_no_limpia)
- 14296770_3840_2160_24fps.mp4 (calibracion)
- 14296810_3840_2160_24fps.mp4 (prueba_no_limpia)
- 14297190_3840_2160_24fps.mp4 (prueba_no_limpia)
- enlace: 14296616_3840_2160_24fps.mp4 - 14296658_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296616_3840_2160_24fps.mp4 - 14296665_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296616_3840_2160_24fps.mp4 - 14296688_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296616_3840_2160_24fps.mp4 - 14296742_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296616_3840_2160_24fps.mp4 - 14296810_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296616_3840_2160_24fps.mp4 - 14296820_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296616_3840_2160_24fps.mp4 - 14297190_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296616_3840_2160_24fps.mp4 - 14297196_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296625_3840_2160_24fps.mp4 - 14296616_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296625_3840_2160_24fps.mp4 - 14296658_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296658_3840_2160_24fps.mp4 - 14296665_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296658_3840_2160_24fps.mp4 - 14296688_3840_2160_24fps.mp4: misma_escena
- enlace: 14296658_3840_2160_24fps.mp4 - 14296742_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296658_3840_2160_24fps.mp4 - 14296770_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296658_3840_2160_24fps.mp4 - 14296820_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296658_3840_2160_24fps.mp4 - 14297196_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296665_3840_2160_24fps.mp4 - 14296770_3840_2160_24fps.mp4: misma_escena
- enlace: 14296665_3840_2160_24fps.mp4 - 14296810_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296665_3840_2160_24fps.mp4 - 14297190_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296687_3840_2160_24fps.mp4 - 14296658_3840_2160_24fps - Copy.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296687_3840_2160_24fps.mp4 - 14296658_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296688_3840_2160_24fps.mp4 - 14296770_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296688_3840_2160_24fps.mp4 - 14296810_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296688_3840_2160_24fps.mp4 - 14297190_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296694_3840_2160_24fps.mp4 - 14296688_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296742_3840_2160_24fps.mp4 - 14296770_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296742_3840_2160_24fps.mp4 - 14296810_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296742_3840_2160_24fps.mp4 - 14297190_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296770_3840_2160_24fps.mp4 - 14296810_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296770_3840_2160_24fps.mp4 - 14296820_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296770_3840_2160_24fps.mp4 - 14297190_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296770_3840_2160_24fps.mp4 - 14297196_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296784_3840_2160_24fps.mp4 - 14296770_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296784_3840_2160_24fps.mp4 - 14296810_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296810_3840_2160_24fps.mp4 - 14296820_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296810_3840_2160_24fps.mp4 - 14297196_3840_2160_24fps.mp4: mismo_evento
- enlace: 14296814_3840_2160_24fps.mp4 - 14296810_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296814_3840_2160_24fps.mp4 - 14296820_3840_2160_24fps.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 14296820_3840_2160_24fps.mp4 - 14297190_3840_2160_24fps.mp4: mismo_evento
- enlace: 14297190_3840_2160_24fps.mp4 - 14297196_3840_2160_24fps.mp4: misma_escena

grupo 157 (calibracion / validacion):

- 1686569285.mp4 (calibracion)
- 1686572328.mp4 (validacion)
- enlace: 1686569285.mp4 - 1686572328.mp4: misma_escena

grupo 447 (calibracion / prueba_no_limpia):

- 2354872182.mp4 (prueba_no_limpia)
- 2354874363.mp4 (calibracion)
- 2354874365.mp4 (prueba_no_limpia)
- enlace: 2354872168.mp4 - 2354872182.mp4: misma_sesion
- enlace: 2354872168.mp4 - 2354874363.mp4: misma_sesion
- enlace: 2354872168.mp4 - 2354874365.mp4: mismo_evento
- enlace: 2354872182.mp4 - 2354874363.mp4: misma_sesion
- enlace: 2354874363.mp4 - 2354874365.mp4: misma_sesion

grupo 752 (calibracion / validacion):

- 700_F_303452063_DBcVYNLVswXUhWRri46wUIq1tKnt1lG5_ST.mp4 (validacion)
- 700_F_303452720_g6OKyDpIzVME6cABMY6Fk8YQMps4uhAQ_ST.mp4 (calibracion)
- enlace: 700_F_303452655_g63A0DJPDdTHFjhTQMjg5Sot16BCKoBr_ST.mp4 - 700_F_303452720_g6OKyDpIzVME6cABMY6Fk8YQMps4uhAQ_ST.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 700_F_303452664_xlalTrWJLHoRutauBA5ClVgssAmJPfsC_ST.mp4 - 700_F_303452720_g6OKyDpIzVME6cABMY6Fk8YQMps4uhAQ_ST.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 700_F_303452722_hrPWfKGcBFtNiTtG3SdV5xCfpTKTEeRl_ST.mp4 - 700_F_303452720_g6OKyDpIzVME6cABMY6Fk8YQMps4uhAQ_ST.mp4: mismo_evento (uno de los dos ya no esta en ningun conjunto)
- enlace: 700_F_303459098_3Y73k0mBcWUqjKVexx8chYy2ZV5QIXaB_ST.mp4 - 700_F_303452063_DBcVYNLVswXUhWRri46wUIq1tKnt1lG5_ST.mp4: misma_sesion (uno de los dos ya no esta en ningun conjunto)
- enlace: 700_F_303459098_3Y73k0mBcWUqjKVexx8chYy2ZV5QIXaB_ST.mp4 - 700_F_303452720_g6OKyDpIzVME6cABMY6Fk8YQMps4uhAQ_ST.mp4: misma_sesion (uno de los dos ya no esta en ningun conjunto)

- familias de nombre en dos conjuntos: ninguna.
- videos en conjuntos sin descriptores: 0.
- metas de la prueba anterior identicas a `resultados/particion/metas.csv`: si.
- filas de metas: 1239 (ia ia_v2_ampliacion: 395, ia ia_v2: 195, ia ia_v2_reetiquetado: 114, dataset detectiumfire: 425, ia ia_v1: 40, humano aleCa: 40, humano aleCa_cambios: 30).

## cambios de tipo por el reetiquetado v2

| video | tipo v1 | tipo v2 | conjunto |
|---|---|---|---|
| 2059427371.mp4 | controlado | incipiente | entrenamiento |
| 240_F_1238741685_0xAv4eqbTOkvpWEu2GclQ02AWdPDGJWE_ST.mp4 | incontrolado | incipiente | entrenamiento |
| 240_F_1423397833_DYXXpUYFOnbRYvgFCNZe9T9Ubevejqdd_ST.mp4 | incipiente | controlado | entrenamiento |
| 240_F_1576088520_EZ9YsImp0nG5iWMdFfbktAcp43iccmO0_ST.mp4 | incontrolado | controlado | entrenamiento |

## decisiones del usuario (2026-12-05)

- `1686569285.mp4` sigue en calibracion (`particion.csv` y `metas.csv` no cambian), pero **no se usa para recalibrar el umbral de alerta en el paso 5**: el paso 5 entrena con entrenamiento + validacion y este video comparte el grupo de escena 157 (misma_escena) con `1686572328.mp4 (validacion)`.
- videos para el umbral conformal en el paso 5: 51 (de 52). en el paso 4 no cambia nada, porque ahi solo se usa validacion.
- el grupo 752 se deja como esta: `700_F_303452063_DBcVYNLVswXUhWRri46wUIq1tKnt1lG5_ST.mp4 (validacion)` y `700_F_303452720_g6OKyDpIzVME6cABMY6Fk8YQMps4uhAQ_ST.mp4 (calibracion)`. veredicto directo entre los dos: solo_id (escenas distintas); solo se unen a traves de `700_F_303459098_3Y73k0mBcWUqjKVexx8chYy2ZV5QIXaB_ST.mp4 (misma_sesion con los 2)`, que ya no esta en ningun conjunto.

