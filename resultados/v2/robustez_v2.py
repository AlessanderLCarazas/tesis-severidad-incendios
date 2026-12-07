import os
import sys
import csv
import json
import time
import argparse

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(RAIZ)

import numpy as np

from ajuste import ejecutar

MODELOS = ["gru", "lstm", "cfc", "mamba"]
SEMILLAS = [42, 43, 44, 45, 46]
FRACCIONES = ["completa", "quitar_25", "quitar_50", "quitar_75"]
QUITAR = {"quitar_25": 0.25, "quitar_50": 0.5, "quitar_75": 0.75}
PORCENTAJE = {"completa": 0, "quitar_25": 25, "quitar_50": 50, "quitar_75": 75}
PRUEBAS = {"anterior_limpia": "prueba", "nueva": "prueba_nueva"}
TITULO = {"anterior_limpia": "prueba anterior sin fuga", "nueva": "prueba nueva"}
CARPETA_CAP5 = {f: os.path.join("runs_fuego", "robustez", f) for f in QUITAR}
TRABAJO = os.path.join("datos_ampliacion", "v2", "robustez")
SALIDA = os.path.join("resultados", "v2", "robustez")
MEMORIA = os.path.join(SALIDA, "memoria.jsonl")
LISTA_NUEVA = os.path.join(TRABAJO, "lista_prueba_nueva.csv")
PARTICION = os.path.join("resultados", "v2", "particion", "particion.csv")
ESCENA = os.path.join("datos_ampliacion", "escena_v2")
FINAL = os.path.join("datos_ampliacion", "v2", "final", "corridas")
METRICAS_V2 = os.path.join("resultados", "v2", "prueba", "metricas.json")
CONFIG_CAP5 = os.path.join("resultados", "configuracion_final.json")
ALFAS = ["0.1", "0.05"]
TIOU = ["0.3", "0.5", "0.7"]
TOL = 1e-9


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def leer_json(ruta):
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def escribir_json(ruta, d):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, ruta)


def nombres_corridas(modelos=MODELOS):
    return [f"{m}_s{s}" for m in modelos for s in SEMILLAS]


def carpeta_fraccion(conjunto, fr, ensayo):
    if fr == "completa" or ensayo:
        return None
    return CARPETA_CAP5[fr] if conjunto == "prueba" else os.path.join(TRABAJO, fr)


def conjuntos_de(ensayo):
    return {esc: "calibracion" for esc in PRUEBAS} if ensayo else dict(PRUEBAS)


def ruta_vectores(conjunto, fr, ensayo):
    return os.path.join(TRABAJO, "ensayo" if ensayo else "", "vectores", f"{conjunto}_{fr}.npz")


def ruta_salidas(conjunto, fr, n, ensayo):
    return os.path.join(TRABAJO, "ensayo" if ensayo else "", "salidas", f"{conjunto}_{fr}", f"{n}.npz")


def modo_lista(a):
    particion = leer_csv(PARTICION)
    videos = sorted(r["archivo"] for r in particion if r["conjunto"] == "prueba_nueva")
    os.makedirs(TRABAJO, exist_ok=True)
    with open(LISTA_NUEVA, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo"])
        for v in videos:
            w.writerow([v])
    print(f"lista de la prueba nueva: {len(videos)} videos en {LISTA_NUEVA}", flush=True)


def modo_descriptores(a):
    from comun import revisar_memoria
    if not os.path.exists(LISTA_NUEVA):
        modo_lista(a)
    esperados = {r["archivo"] for r in leer_csv(LISTA_NUEVA)}
    for fr, q in QUITAR.items():
        destino = os.path.join(TRABAJO, fr)
        hechos = {r["archivo"] for r in leer_csv(os.path.join(destino, "procesados.csv"))} if os.path.exists(os.path.join(destino, "procesados.csv")) else set()
        if esperados <= hechos:
            print(f"{fr}: ya hecho ({len(hechos)} videos)", flush=True)
            continue
        try:
            revisar_memoria(f"descriptores de la prueba nueva con {fr}", a.min_libre_gb, MEMORIA)
        except SystemExit:
            print("alto por memoria: libera memoria y vuelve a correr el mismo comando; sigue donde quedo", flush=True)
            raise SystemExit(3)
        cmd = [sys.executable, "-B", "descriptores_v3.py", "--lista", LISTA_NUEVA, "--quitar", str(q), "--semilla", "42", "--salida", destino]
        codigo = ejecutar(cmd, os.path.join(TRABAJO, "registros", f"descriptores_{fr}.txt"), f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}")
        if codigo != 0:
            raise SystemExit(f"fallo descriptores_v3.py con {fr} (codigo {codigo}); vuelve a correr el mismo comando, retoma donde quedo")
        hechos = {r["archivo"] for r in leer_csv(os.path.join(destino, "procesados.csv"))}
        if not esperados <= hechos:
            raise SystemExit(f"{fr}: faltan {len(esperados - hechos)} videos en {destino}")
    print("descriptores con fotogramas quitados listos para la prueba nueva", flush=True)


def comparar_npz(ruta_a, ruta_b, ignorar=()):
    x, y = np.load(ruta_a), np.load(ruta_b)
    claves = sorted(k for k in x.files if k not in ignorar)
    return {"claves": claves, "faltan": [k for k in claves if k not in y.files],
            "distintas": [k for k in claves if k in y.files and not np.array_equal(x[k], y[k])]}


def modo_vectores(a):
    from comun import revisar_memoria
    from normalizacion import Normalizador
    from evaluar_prueba_v2 import crudo_prueba, guardar_npz, NORM_X, NORM_C
    revisar_memoria("vectores de la robustez" + (" (ensayo)" if a.ensayo else ""), a.min_libre_gb, MEMORIA)
    norm_x, norm_c = Normalizador.cargar(NORM_X), Normalizador.cargar(NORM_C)
    particion = {r["archivo"]: r for r in leer_csv(PARTICION)}
    resumen = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "ensayo": a.ensayo, "conjuntos": {}, "control": {}}
    for esc, conjunto in conjuntos_de(a.ensayo).items():
        if conjunto in resumen["conjuntos"]:
            continue
        resumen["conjuntos"][conjunto] = {}
        videos = sorted(v for v, r in particion.items() if r["conjunto"] == conjunto)
        for fr in FRACCIONES:
            carpeta = carpeta_fraccion(conjunto, fr, a.ensayo)
            part = particion if carpeta is None else {v: dict(r, carpeta_descriptores=carpeta) for v, r in particion.items()}
            if carpeta is not None:
                hechos = {r["archivo"] for r in leer_csv(os.path.join(carpeta, "procesados.csv"))}
                if not set(videos) <= hechos:
                    raise SystemExit(f"faltan {len(set(videos) - hechos)} videos de {conjunto} en {carpeta}; corre primero el modo descriptores")
            crudo, info = crudo_prueba(conjunto, part, a, False)
            ruta = ruta_vectores(conjunto, fr, a.ensayo)
            st = guardar_npz(crudo, ruta, norm_x, norm_c, False, a)
            del crudo
            carpeta_real = carpeta or particion[videos[0]]["carpeta_descriptores"].replace("/", os.sep)
            cortes = [r for r in leer_csv(os.path.join(carpeta_real, "cortes.csv")) if r["archivo"] in set(videos)]
            fot = [r for r in leer_csv(os.path.join(carpeta_real, "fotogramas.csv")) if r["archivo"] in set(videos)]
            z = np.load(ruta)
            st.update({"carpeta": carpeta_real.replace("\\", "/"), "videos_conjunto": len(videos), "fotogramas_procesados": len(fot),
                       "tramos_cortos": info["tramos_cortos"], "cortes": len(cortes), "videos_con_corte": len({r["archivo"] for r in cortes}),
                       "dt_mediana": float(np.median(z["dt"])), "dt_p95": float(np.percentile(z["dt"], 95))})
            resumen["conjuntos"][conjunto][fr] = st
            print(f"{conjunto} {fr}: {st['videos']} videos con secuencias | {st['secuencias']} secuencias | {st['fotogramas']} fotogramas | "
                  f"tramos cortos {st['tramos_cortos']} | dt mediano {st['dt_mediana']:.3f} s", flush=True)
            if fr == "completa":
                ignorar = ("seq_ref_humano",) if conjunto == "prueba" else ()
                c = comparar_npz(ruta, os.path.join(ESCENA, f"{conjunto}.npz"), ignorar)
                c["igual"] = not c["faltan"] and not c["distintas"]
                resumen["control"][conjunto] = c
                print(f"control: vectores de {conjunto} sin quitar contra {ESCENA}/{conjunto}.npz: {'igual' if c['igual'] else 'distinto ' + str(c)}", flush=True)
                if not c["igual"]:
                    escribir_json(os.path.join(SALIDA, "ensayo" if a.ensayo else "", "vectores.json"), resumen)
                    raise SystemExit("los vectores sin quitar no reproducen los de la evaluacion de la fase 3; no se sigue")
    escribir_json(os.path.join(SALIDA, "ensayo" if a.ensayo else "", "vectores.json"), resumen)


def modo_inferir(a):
    from comun import revisar_memoria
    revisar_memoria("inferencia de la robustez" + (" (ensayo)" if a.ensayo else ""), a.min_libre_gb, MEMORIA)
    import torch
    from evaluar_prueba_v2 import revisar_pesos, cargar_red, cargar_conjunto, inferir_con
    if not torch.cuda.is_available():
        raise SystemExit("no hay cuda")
    control = revisar_pesos()
    print(f"pesos de los {control['pesos_iguales']} modelos finales y umbrales.json con el sha256 declarado", flush=True)
    conjuntos = sorted(set(conjuntos_de(a.ensayo).values()))
    dif_completa = {}
    for conjunto in conjuntos:
        for fr in FRACCIONES:
            pendientes = [n for n in nombres_corridas(a.modelos) if fr == "completa" or not os.path.exists(ruta_salidas(conjunto, fr, n, a.ensayo))]
            if not pendientes:
                print(f"{conjunto} {fr}: ya hecho", flush=True)
                continue
            torch.cuda.empty_cache()
            datos = cargar_conjunto(ruta_vectores(conjunto, fr, a.ensayo))
            t0 = time.time()
            for n in pendientes:
                ruta = ruta_salidas(conjunto, fr, n, a.ensayo)
                modelo, tipo = cargar_red(n)
                d = inferir_con(modelo, tipo, *datos)
                del modelo
                torch.cuda.empty_cache()
                if fr == "completa":
                    z = np.load(os.path.join(FINAL, n, f"salidas_{conjunto}.npz"))
                    alineado = np.array_equal(d["t"], z["t"]) and np.array_equal(d["archivo"], z["archivo"])
                    dif_completa[f"{n}|{conjunto}"] = max(float(np.max(np.abs(d[k].astype(np.float64) - z[k]))) for k in ("p1", "p2", "riesgo", "tau")) \
                        if alineado else float("inf")
                    if os.path.exists(ruta):
                        continue
                os.makedirs(os.path.dirname(ruta), exist_ok=True)
                tmp = ruta[:-4] + ".tmp.npz"
                np.savez_compressed(tmp, **d)
                os.replace(tmp, ruta)
            del datos
            torch.cuda.empty_cache()
            print(f"{conjunto} {fr}: salidas de {len(pendientes)} modelos | {time.time() - t0:.0f} s", flush=True)
    peor = max(dif_completa.values()) if dif_completa else 0.0
    escribir_json(os.path.join(SALIDA, "ensayo" if a.ensayo else "", "inferencia.json"),
                  {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "control_pesos": control, "dif_completa_contra_salidas_finales": dif_completa, "dif_max": peor})
    print(f"control: salidas sin quitar contra las salidas guardadas de los modelos finales: dif max {peor:.2e}", flush=True)
    if peor > 0.0:
        raise SystemExit("las salidas sin quitar no reproducen las de los modelos finales; no se sigue")


def dif(x, y):
    if x is None or y is None:
        return 0.0 if x is None and y is None else float("inf")
    return abs(float(x) - float(y))


def control_completa(res, guardado):
    peor, n = 0.0, 0
    for nombre, r in res.items():
        x, y = r["ia"], guardado[nombre]["ia"]
        pares = [(x["f1"], y["f1"]), (x["kappa"], y["kappa"]), (x["exactitud"], y["exactitud"])] + list(zip(x["f1_clase"], y["f1_clase"]))
        pares += [(x["map"][u]["promedio"], y["map"][u]["promedio"]) for u in TIOU]
        for alfa in ALFAS:
            pares += [(x["alerta"][alfa][k], y["alerta"][alfa][k]) for k in ("fpr_sin_fuego", "fpr_controlado", "ewt_mediana", "antes_del_cambio", "sin_alerta")]
        for u, w in pares:
            n += 1
            peor = max(peor, dif(u, w))
    return {"comparaciones": n, "dif_max": peor, "igual": peor <= TOL}


def media(xs):
    v = [x for x in xs if x is not None]
    return (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else None) if v else (None, None)


def modo_evaluar(a):
    from comun import revisar_memoria
    revisar_memoria("evaluacion de la robustez" + (" (ensayo)" if a.ensayo else ""), a.min_libre_gb, MEMORIA)
    from evaluar_prueba_v2 import escenario, METAS, EXCLUIDOS, umbrales_v2
    from evaluacion_cap5 import decidir, medir, pred_modelo, pesos_bootstrap, muestras_modelo, ic, p_normal, holm
    from evaluar_robustez import nivel_mantenido, segundos_vacios
    from salidas_congeladas import leer_config
    inicio = time.time()
    dec = leer_config(CONFIG_CAP5)["decision"]
    umbrales = umbrales_v2()
    particion = {r["archivo"]: r for r in leer_csv(PARTICION)}
    excl = sorted(r["archivo"] for r in leer_csv(EXCLUIDOS))
    no_limpios = sorted(v for v, r in particion.items() if r["conjunto"] == "prueba" and r["prueba_limpia"] != "si")
    if excl != no_limpios:
        raise SystemExit("prueba_excluidos.csv no coincide con la columna prueba_limpia de la particion v2")
    conjuntos = conjuntos_de(a.ensayo)
    res, info = {}, {}
    for esc, conjunto in conjuntos.items():
        fuera = excl if (esc == "anterior_limpia" and not a.ensayo) else ()
        res[esc], info[esc] = {}, {}
        for fr in FRACCIONES:
            e = escenario(esc, conjunto, particion, METAS, ruta_vectores(conjunto, fr, a.ensayo), ("ia",), fuera)
            res[esc][fr] = {}
            for n in nombres_corridas(a.modelos):
                m, s = n.split("_s")
                z = np.load(ruta_salidas(conjunto, fr, n, a.ensayo))
                if not (np.array_equal(z["t"], e["t"]) and np.array_equal(z["archivo"], e["archivo"])):
                    raise SystemExit(f"salidas de {n} en {conjunto} {fr} no alineadas con los vectores")
                pred = pred_modelo(e["t"], e["archivo"], z["p1"], z["p2"], z["riesgo"], z["tau"], e["cache"])
                final, t_alerta = decidir(pred, umbrales[m]["por_semilla"][s], dec)
                r = medir(pred, final, t_alerta, e["refs"], e["sin_fuego"], None, False)
                ref = e["refs"]["ia"]
                mant = nivel_mantenido({"pred": pred, "final": final}, ref, ref["nivel"])
                vacios, total = segundos_vacios({"pred": pred}, ref)
                r["ia"].update({"f1_mantenido": mant["f1"], "kappa_mantenido": mant["kappa"], "segundos_vacios": vacios, "segundos_referencia": total})
                res[esc][fr][n] = r
            info[esc] = {"refs": e["refs"], "sin_fuego": e["sin_fuego"]}
            print(f"{TITULO[esc]} {fr}: medidas {len(res[esc][fr])} corridas", flush=True)
    controles = {}
    if not a.ensayo:
        guardado = leer_json(METRICAS_V2)["corridas"]
        controles["completa_contra_metricas_v2"] = {esc: control_completa(res[esc]["completa"], guardado[esc]) for esc in conjuntos}
        for esc, x in controles["completa_contra_metricas_v2"].items():
            print(f"control: {TITULO[esc]} sin quitar contra resultados/v2/prueba/metricas.json: {x['comparaciones']} valores, dif max {x['dif_max']:.2e}", flush=True)
        if not all(x["igual"] for x in controles["completa_contra_metricas_v2"].values()):
            escribir_json(os.path.join(SALIDA, "controles_fallidos.json"), controles)
            raise SystemExit("la prueba sin quitar no reproduce resultados/v2/prueba/metricas.json; no se evaluan las fracciones")
    puntos, muestras, pruebas = {}, {}, []
    for esc in conjuntos:
        pesos = pesos_bootstrap(info[esc]["refs"], 1000, 42)["ia"]
        for m in a.modelos:
            for fr in FRACCIONES:
                b = muestras_modelo([res[esc][fr][f"{m}_s{s}"]["ia"]["conf_videos"] for s in SEMILLAS], pesos)
                puntos[(esc, m, fr)] = {"f1": b["f1"][0], "kappa": b["kappa"][0], "f1_sd": b["f1_sd"], "kappa_sd": b["kappa_sd"]}
                muestras[(esc, m, fr)] = {"f1": b["f1"][1], "kappa": b["kappa"][1]}
        for m in a.modelos:
            for fr in FRACCIONES[1:]:
                for k in ("f1", "kappa"):
                    d_p = puntos[(esc, m, fr)][k] - puntos[(esc, m, "completa")][k]
                    d_s = muestras[(esc, m, fr)][k] - muestras[(esc, m, "completa")][k]
                    pruebas.append({"prueba": esc, "tipo": "caida", "modelo": m, "fraccion": fr, "metrica": k, "punto": float(d_p), "ic": ic(d_s),
                                    "p": p_normal(d_p, d_s), "en_holm": k == "f1"})
        for otro in [m for m in a.modelos if m != "cfc"]:
            for fr in FRACCIONES[1:]:
                for k in ("f1", "kappa"):
                    def rel(m, fuente):
                        return (fuente[(esc, m, "completa")][k] - fuente[(esc, m, fr)][k]) / fuente[(esc, m, "completa")][k]
                    d_p = rel(otro, puntos) - rel("cfc", puntos)
                    d_s = rel(otro, muestras) - rel("cfc", muestras)
                    pruebas.append({"prueba": esc, "tipo": "caida_relativa_menos_cfc", "modelo": otro, "fraccion": fr, "metrica": k, "punto": float(d_p),
                                    "ic": ic(d_s), "p": p_normal(d_p, d_s), "en_holm": k == "f1"})
    familia = [x for x in pruebas if x["en_holm"]]
    holm(familia)
    for x in pruebas:
        if not x["en_holm"]:
            x["significativa_sin_correccion"] = not (x["ic"][0] <= 0.0 <= x["ic"][1])
    alerta = {}
    for esc in conjuntos:
        for m in a.modelos:
            for fr in FRACCIONES:
                rs = [res[esc][fr][f"{m}_s{s}"]["ia"] for s in SEMILLAS]
                for alfa in ALFAS:
                    al = [r["alerta"][alfa] for r in rs]
                    alerta[f"{esc}|{m}|{fr}|{alfa}"] = {k: media([x[k] for x in al]) for k in ("fpr_sin_fuego", "fpr_controlado", "propagacion_con_alerta", "ewt_mediana",
                                                                                         "antes_del_cambio", "sin_alerta")}
                    alerta[f"{esc}|{m}|{fr}|{alfa}"].update({k: al[0][k] for k in ("n_sin_fuego", "n_controlado", "n_cambio")})
    nivel = {}
    for esc in conjuntos:
        for m in a.modelos:
            for fr in FRACCIONES:
                rs = [res[esc][fr][f"{m}_s{s}"]["ia"] for s in SEMILLAS]
                nivel[f"{esc}|{m}|{fr}"] = {"f1": media([r["f1"] for r in rs]), "kappa": media([r["kappa"] for r in rs]),
                                            "f1_incipiente": media([r["f1_clase"][1] for r in rs]), "f1_mantenido": media([r["f1_mantenido"] for r in rs]),
                                            "kappa_mantenido": media([r["kappa_mantenido"] for r in rs]), "segundos_vacios": rs[0]["segundos_vacios"],
                                            "segundos_referencia": rs[0]["segundos_referencia"]}
    vec = leer_json(os.path.join(SALIDA, "ensayo" if a.ensayo else "", "vectores.json"))
    salida = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "ensayo": a.ensayo, "modelos": a.modelos, "decision": dec, "controles": controles,
              "pruebas": {esc: {"conjunto": conjuntos[esc], "titulo": TITULO[esc], "videos_fuego": len(info[esc]["refs"]["ia"]["nivel"]),
                                "sin_fuego": len(info[esc]["sin_fuego"]), "con_cambio": alerta[f"{esc}|gru|completa|0.1"]["n_cambio"],
                                "controlados": alerta[f"{esc}|gru|completa|0.1"]["n_controlado"]} for esc in conjuntos},
              "fracciones": vec["conjuntos"] if vec else None, "nivel": nivel, "alerta": alerta,
              "puntos_bootstrap": {"|".join(k): v for k, v in puntos.items()}, "comparaciones": pruebas,
              "holm": {"familia": "robustez, f1 macro, referencia de la ia: caidas de cada modelo y caida relativa de gru, lstm y mamba menos la de cfc",
                       "comparaciones": len(familia), "alfa": 0.05, "significativas": int(sum(x["significativa_holm"] for x in familia)),
                       "ic_sin_el_cero": int(sum(x["significativa_sin_correccion"] for x in familia))},
              "segundos": time.time() - inicio}
    escribir_json(os.path.join(SALIDA, "ensayo" if a.ensayo else "", "resultados.json"), salida)
    informe(salida, os.path.join(SALIDA, "ensayo" if a.ensayo else "", "resultados.md"))
    print(f"robustez evaluada: {os.path.join(SALIDA, 'ensayo' if a.ensayo else '', 'resultados.md')} | holm: {salida['holm']['significativas']} de "
          f"{len(familia)} | {(time.time() - inicio) / 60:.1f} min", flush=True)


def fmt(x, d=3, signo=False):
    if x is None:
        return "-"
    return f"{x:+.{d}f}" if signo else f"{x:.{d}f}"


def fmd(par, d=3, signo=False):
    return "-" if par[0] is None else fmt(par[0], d, signo) + ("" if par[1] is None else f" +- {fmt(par[1], d)}")


def informe(r, ruta):
    L = []
    if r["ensayo"]:
        L += ["# ensayo de la robustez con la calibracion (no es la prueba)", "",
              "la calibracion reemplaza a las dos pruebas y las fracciones usan los mismos descriptores sin quitar (las caidas deben ser 0). "
              "estos numeros no son resultados y no se usan para nada.", ""]
    else:
        L += ["# robustez con los modelos de la fase 3: fotogramas quitados (figura 5.2)", "",
              f"fecha: {r['fecha'][:10]}. generado con `python resultados/v2/robustez_v2.py todo` (o `evaluar`).", ""]
    L += ["- modelos finales del paso 5 (gru, lstm, cfc y mamba, semillas 42 a 46) sin reentrenar ni recalibrar: umbrales de coral 0.5 / 0.5, histeresis de 2 s "
          "y el umbral de alerta de cada corrida (`resultados/v2/final/umbrales.json`).",
          "- fotogramas quitados con `descriptores_v3.py --quitar 0.25 / 0.5 / 0.75 --semilla 42` (cada fotograma muestreado, salvo el primero, se quita con "
          "esa probabilidad; semilla efectiva 42 + crc32 del nombre). prueba anterior: las corridas de `runs_fuego/robustez/`; prueba nueva: "
          "`datos_ampliacion/v2/robustez/`.",
          "- vector de escena con el mismo codigo de la evaluacion de la fase 3 y la normalizacion del paso 4; referencia de la ia.",
          "- nivel por segundo como en la evaluacion principal: un segundo sin fotogramas cuenta como controlado. columna aparte: el segundo sin fotogramas toma "
          "el ultimo nivel decidido.",
          "- caida = valor con fotogramas quitados menos valor sin quitar (media de 5 semillas). ic 95 % pareado por bootstrap de videos (1000 remuestreos, "
          "semilla 42); p por la aproximacion normal; holm al 5 % sobre las "
          f"{r['holm']['comparaciones']} comparaciones de f1 (caidas de los 4 modelos y caida relativa de gru, lstm y mamba menos la de cfc, en las dos pruebas).",
          "", "## fracciones", "",
          "| conjunto | fraccion | videos con secuencias | secuencias | fotogramas en secuencias | fotogramas procesados | cortes | videos con corte | "
          "tramos cortos descartados | dt mediano (s) | dt percentil 95 (s) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for conjunto, frs in (r["fracciones"] or {}).items():
        for fr, x in frs.items():
            L.append(f"| {conjunto} | {PORCENTAJE[fr]} % | {x['videos']} | {x['secuencias']} | {x['fotogramas']} | {x['fotogramas_procesados']} | {x['cortes']} | "
                     f"{x['videos_con_corte']} | {x['tramos_cortos']} | {x['dt_mediana']:.3f} | {x['dt_p95']:.3f} |")
    for esc, p in r["pruebas"].items():
        L += ["", f"## {p['titulo']} ({p['videos_fuego']} videos con fuego, {p['sin_fuego']} sin fuego)", "",
              "| modelo | quitado | f1 macro | caida [ic 95 %] | f1 incipiente | kappa lineal | caida de kappa [ic 95 %] | segundos sin fotogramas | "
              "f1 manteniendo el ultimo nivel | kappa manteniendo el ultimo nivel |", "|---|---|---|---|---|---|---|---|---|---|"]
        caidas = {(x["modelo"], x["fraccion"], x["metrica"]): x for x in r["comparaciones"] if x["prueba"] == esc and x["tipo"] == "caida"}
        for m in r["modelos"]:
            for fr in FRACCIONES:
                x = r["nivel"][f"{esc}|{m}|{fr}"]
                cf, ck = caidas.get((m, fr, "f1")), caidas.get((m, fr, "kappa"))
                tf = "-" if cf is None else f"{fmt(cf['punto'], 3, True)} [{fmt(cf['ic'][0], 3, True)}, {fmt(cf['ic'][1], 3, True)}]" + ("*" if cf.get("significativa_holm") else "")
                tk = "-" if ck is None else f"{fmt(ck['punto'], 3, True)} [{fmt(ck['ic'][0], 3, True)}, {fmt(ck['ic'][1], 3, True)}]"
                L.append(f"| {m} | {PORCENTAJE[fr]} % | {fmd(x['f1'])} | {tf} | {fmd(x['f1_incipiente'])} | {fmd(x['kappa'])} | {tk} | "
                         f"{x['segundos_vacios']} de {x['segundos_referencia']} | {fmd(x['f1_mantenido'])} | {fmd(x['kappa_mantenido'])} |")
        L += ["", "alerta con alfa 0.1:", "",
              "| modelo | quitado | falsas alarmas sin fuego | falsas alarmas en controlados | propagacion con alerta | ewt mediana (s) | antes del cambio | sin alerta |",
              "|---|---|---|---|---|---|---|---|"]
        for m in r["modelos"]:
            for fr in FRACCIONES:
                x = r["alerta"][f"{esc}|{m}|{fr}|0.1"]
                L.append(f"| {m} | {PORCENTAJE[fr]} % | {fmd(x['fpr_sin_fuego'])} (de {x['n_sin_fuego']}) | {fmd(x['fpr_controlado'])} (de {x['n_controlado']}) | "
                         f"{fmd(x['propagacion_con_alerta'])} | {fmd(x['ewt_mediana'], 1, True)} | {fmt(x['antes_del_cambio'][0], 1)} de {x['n_cambio']} | "
                         f"{fmt(x['sin_alerta'][0], 1)} |")
    L += ["", "## caida relativa de f1 frente a la cfc", "",
          "caida relativa = (f1 sin quitar - f1 con fotogramas quitados) / f1 sin quitar; diferencia = la del modelo menos la de la cfc (positiva = la cfc cae menos).", "",
          "| prueba | comparacion | 25 % | 50 % | 75 % |", "|---|---|---|---|---|"]
    rel = {(x["prueba"], x["modelo"], x["fraccion"]): x for x in r["comparaciones"] if x["tipo"] == "caida_relativa_menos_cfc" and x["metrica"] == "f1"}
    for esc in r["pruebas"]:
        for otro in [m for m in r["modelos"] if m != "cfc"]:
            celdas = []
            for fr in FRACCIONES[1:]:
                x = rel[(esc, otro, fr)]
                celdas.append(f"{100 * x['punto']:+.1f} pp [{100 * x['ic'][0]:+.1f}, {100 * x['ic'][1]:+.1f}]" + ("*" if x.get("significativa_holm") else ""))
            L.append(f"| {TITULO[esc]} | {otro} - cfc | " + " | ".join(celdas) + " |")
    L += ["", f"- holm: {r['holm']['significativas']} de {r['holm']['comparaciones']} significativas (*); sin corregir, {r['holm']['ic_sin_el_cero']} ic no incluyen el cero.",
          "", "## controles", ""]
    for esc, x in r["controles"].get("completa_contra_metricas_v2", {}).items():
        L.append(f"- {TITULO[esc]} sin quitar contra `resultados/v2/prueba/metricas.json`: {x['comparaciones']} valores, dif max {x['dif_max']:.2e}.")
    L.append("- vectores sin quitar identicos a los de `datos_ampliacion/escena_v2/` y salidas sin quitar identicas a las guardadas de los modelos finales "
             "(`vectores.json` e `inferencia.json`).")
    L.append(f"- tiempo de la evaluacion: {r['segundos'] / 60:.1f} min.")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def modo_todo(a):
    import subprocess
    if not a.ensayo:
        modo_descriptores(a)
    extra = (["--ensayo", "--modelos"] + a.modelos if a.ensayo else []) + ["--min_libre_gb", str(a.min_libre_gb)]
    for etapa in ("vectores", "inferir", "evaluar"):
        print(f"--- etapa: {etapa}", flush=True)
        r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), etapa] + extra, cwd=RAIZ)
        if r.returncode != 0:
            raise SystemExit(f"fallo la etapa {etapa} (codigo {r.returncode}); vuelve a correr el mismo comando, retoma donde quedo")
    print("robustez completa", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", nargs="?", default="todo", choices=["lista", "descriptores", "vectores", "inferir", "evaluar", "todo"])
    p.add_argument("--ensayo", action="store_true")
    p.add_argument("--modelos", nargs="+", choices=MODELOS, default=MODELOS)
    p.add_argument("--edad_min", type=float, default=1.0)
    p.add_argument("--min_larga", type=int, default=10)
    p.add_argument("--min_fotogramas", type=int, default=10)
    p.add_argument("--ventana", type=int, default=300)
    p.add_argument("--paso_ventana", type=int, default=150)
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    a = p.parse_args()
    if not a.ensayo and a.modelos != MODELOS:
        raise SystemExit("--modelos solo se puede cambiar en el ensayo")
    {"lista": modo_lista, "descriptores": modo_descriptores, "vectores": modo_vectores, "inferir": modo_inferir, "evaluar": modo_evaluar,
     "todo": modo_todo}[a.modo](a)


if __name__ == "__main__":
    main()
