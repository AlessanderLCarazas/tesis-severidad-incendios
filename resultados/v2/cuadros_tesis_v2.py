import os
import sys

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
sys.path.insert(0, AQUI)
os.chdir(RAIZ)

import io
import csv
import json
import time
import shutil
import hashlib
import argparse
import tempfile
import textwrap
import warnings
import itertools
import contextlib
from collections import defaultdict

import numpy as np

SALIDA = os.path.join("resultados", "v2", "tesis")
TRABAJO = os.path.join("datos_ampliacion", "v2", "tesis")
PARTICION = os.path.join("resultados", "v2", "particion", "particion.csv")
METAS = os.path.join("resultados", "v2", "particion", "metas.csv")
RESUMEN_PARTICION = os.path.join("resultados", "v2", "particion", "resumen.json")
PARTICION_CAP5 = os.path.join("resultados", "particion", "particion.csv")
METAS_CAP5 = os.path.join("resultados", "particion", "metas.csv")
CONFIG_CAP5 = os.path.join("resultados", "configuracion_final.json")
ESCENA = os.path.join("datos_ampliacion", "escena_v2")
ESCENA_CAP5 = os.path.join("runs_fuego", "escena_v2")
UNION = os.path.join(ESCENA, "entrenamiento_validacion.npz")
METRICAS = os.path.join("resultados", "v2", "prueba", "metricas.json")
LIMPIA_CAP5 = os.path.join("resultados", "fuga", "metricas_prueba_limpia.json")
EXCLUIDOS = os.path.join("resultados", "fuga", "prueba_excluidos.csv")
BLOQUE2 = os.path.join("resultados", "cap5", "bloque2.json")
REGLA_JSON = os.path.join("resultados", "cap5", "regla.json")
REGLA_CAP5 = os.path.join("runs_fuego", "cap5", "regla")
DESCRIPTORES_CAP5 = os.path.join("runs_fuego", "descriptores_v3")
TABLAS_CAP5 = os.path.join("resultados", "tablas_tesis")
TEX_CAP5 = ["e9_nivel.tex", "e9_alerta.tex", "b8_tiempo_peligro_5s.tex"]
RUTA_CONTROL = os.path.join(SALIDA, "control_cap5.json")
RUTA_REFERENCIAS = os.path.join(SALIDA, "referencias_v2.json")
RUTA_PROCEDIMIENTO = os.path.join(SALIDA, "procedimiento_referencias.md")
RUTA_CONSOLA = os.path.join(SALIDA, "original_contra_hoy.txt")
RUTA_RESUMEN = os.path.join(SALIDA, "resumen.md")
RUTA_HOLM = os.path.join(SALIDA, "holm_ia.json")
REFERENCIA = "ia"
ALFA_HOLM = 0.05
MEMORIA = os.path.join(SALIDA, "memoria.jsonl")
ORDEN = ["cfc", "gru", "lstm", "mamba", "gradient boosting", "regresion logistica", "regla", "clase mayoritaria"]
TEMPORALES = ["cfc", "gru", "lstm", "mamba"]
SIN_TIEMPO = ["gradient boosting", "regresion logistica"]
BASES = ["gradient boosting", "regresion logistica", "regla", "clase mayoritaria"]
NOMBRE = {"cfc": "cfc", "gru": "gru", "lstm": "lstm", "mamba": "mamba", "gradient boosting": "gradient boosting",
          "regresion logistica": "regresion logistica", "regla": "regla sin aprendizaje", "clase mayoritaria": "clase mayoritaria"}
SEMILLAS = [42, 43, 44, 45, 46]
TIOU = ["0.3", "0.5", "0.7"]
ALFAS = (0.10, 0.05)
ESCENARIOS = ["anterior_limpia", "nueva"]
TITULO = {"anterior_limpia": "prueba anterior sin fuga", "nueva": "prueba nueva"}
SUFIJO = {"anterior_limpia": "prueba_anterior_sin_fuga", "nueva": "prueba_nueva"}
CONJUNTO = {"anterior_limpia": "prueba", "nueva": "prueba_nueva"}
CONJ_ENTRENAR = ("entrenamiento", "validacion")
PERCENTILES = list(range(5, 100, 5))
FINALISTAS = 50
PERMANENCIA = 2.0
MIN_FOTOGRAMAS = 10
LOTE_VIDEOS = 300
REMUESTREOS = 1000
SEMILLA_BOOT = 42
SEMILLA_MODELOS = 42
ANCHO_CM = 16.0
TOL = 1e-9
TABLAS = {1: "cuadro 4.3", 2: "cuadro 5.4", 3: "cuadro 5.5", 4: "figura 5.1"}


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def escribir_json(ruta, d):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, ruta)


def escribir_texto(ruta, texto):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        f.write(texto)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def fallar(texto):
    print(f"alto: {texto}", flush=True)
    raise SystemExit(1)


def dif(x, y):
    if x is None or y is None:
        return 0.0 if x is None and y is None else float("inf")
    return abs(float(x) - float(y))


def media(xs):
    v = [x for x in xs if x is not None]
    return (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else None) if v else (None, None)


def revisar_memoria(etiqueta, minimo):
    from comun import revisar_memoria as revisar
    return revisar(etiqueta, minimo, MEMORIA)


def sin_matrices(r):
    return {c: {k: v for k, v in x.items() if k != "conf_videos"} for c, x in r.items()}


def ns_cap5():
    return argparse.Namespace(salidas=os.path.join("runs_fuego", "salidas_congeladas"), pesos=os.path.join("runs_fuego", "cap5"),
                              entrenamientos=os.path.join("resultados", "cap5", "entrenamientos"), regla=REGLA_CAP5, regla_json=REGLA_JSON,
                              datos=ESCENA_CAP5, metas=METAS_CAP5)


def metas_de(ruta, conjuntos, fuentes=("ia", "dataset")):
    return {m["archivo"]: m for m in leer_csv(ruta) if m["conjunto"] in conjuntos and m["fuente"] in fuentes}


def calibracion_cap5(particion):
    return sorted(v for v, r in particion.items() if r["conjunto"] == "calibracion" and r["calibra_umbral"] == "si")


def conformal(maximos, cal):
    puntos = sorted(float(maximos.get(v, 0.0)) for v in cal)
    n = len(puntos)
    umbral = {}
    for alfa in ALFAS:
        k = int(np.ceil((n + 1) * (1.0 - alfa)))
        umbral[f"{alfa:g}"] = puntos[k - 1] if k <= n else float("inf")
    return umbral


def resumir(rs, clave, pesos):
    from evaluacion_cap5 import muestras_modelo, ic
    x = [r[clave] for r in rs]
    b = muestras_modelo([r["conf_videos"] for r in x], pesos)
    fila = {"corridas": len(rs), "f1": media([r["f1"] for r in x]), "f1_ic": ic(b["f1"][1]), "kappa": media([r["kappa"] for r in x]),
            "kappa_ic": ic(b["kappa"][1]), "f1_clase": [media([r["f1_clase"][j] for r in x]) for j in range(3)],
            "map": {u: media([r["map"][u]["promedio"] for r in x]) for u in TIOU}, "alerta": {}}
    for alfa in ("0.1", "0.05"):
        al = [r["alerta"][alfa] for r in x if alfa in r["alerta"]]
        if al:
            fila["alerta"][alfa] = {k: media([y[k] for y in al]) for k in ("fpr_sin_fuego", "fpr_controlado", "ewt_mediana", "antes_del_cambio", "sin_alerta")}
            fila["alerta"][alfa].update({k: al[0][k] for k in ("n_sin_fuego", "n_controlado", "n_cambio")})
    taus = [r.get("tau") for r in x]
    fila["tau"] = {"mediana_s": media([t["mediana_s"] if t else None for t in taus]), "mae_s": media([t["mae_s"] if t else None for t in taus]),
                   "videos": next((t["videos"] for t in taus if t), None)}
    fila["ece"] = media([r["confiabilidad"]["ece"] if r.get("confiabilidad") else None for r in x])
    return fila


def pares_corrida(x, y):
    pares = [(x["f1"], y["f1"]), (x["kappa"], y["kappa"]), (x["exactitud"], y["exactitud"])] + list(zip(x["f1_clase"], y["f1_clase"]))
    pares += [(x["map"][u]["promedio"], y["map"][u]["promedio"]) for u in TIOU]
    if set(x["alerta"]) != set(y["alerta"]):
        pares.append((0.0, None))
    for alfa in y["alerta"]:
        if alfa in x["alerta"]:
            pares += [(x["alerta"][alfa][k], y["alerta"][alfa][k]) for k in ("fpr_sin_fuego", "fpr_controlado", "ewt_mediana", "antes_del_cambio", "sin_alerta")]
    for k, campos in (("confiabilidad", ("ece", "brier")), ("tau", ("mae_s", "mediana_s"))):
        if (k in x) != (k in y):
            pares.append((0.0, None))
        elif k in y:
            pares += [(x[k][c], y[k][c]) for c in campos]
    return pares


def nombre_tex(m):
    from evaluacion_cap5 import NOMBRE as NOMBRE_CAP5
    return NOMBRE_CAP5[m][0].upper() + NOMBRE_CAP5[m][1:]


def ref_tex(clave):
    return "IA" if clave == "ia" else "Humana"


def ic_tex(v):
    from tablas_latex import num
    return f"[{num(v[0])}; {num(v[1])}]"


def tex_nivel(ruta, res, claves):
    from tablas_latex import tabular, pm
    dos = len(claves) > 1
    filas = []
    for m in ORDEN:
        if m not in res:
            continue
        for clave in claves:
            r = res[m][clave]
            filas.append([nombre_tex(m)] + ([ref_tex(clave)] if dos else []) + [f"{pm(*r['f1'])} {ic_tex(r['f1_ic'])}", f"{pm(*r['kappa'])} {ic_tex(r['kappa_ic'])}",
                                                                                pm(*r["map"]["0.5"])])
    encabezados = ["Modelo"] + (["Referencia"] if dos else []) + ["F1 macro [IC 95\\,\\%]", "Kappa lineal [IC 95\\,\\%]", "mAP tIoU 0{,}5"]
    return tabular(ruta, encabezados, filas, ("ll" if dos else "l") + "ccc")


def tex_alerta(ruta, res, claves, tau_clave):
    from tablas_latex import tabular, pm, pct
    dos = len(claves) > 1
    filas = []
    for m in ORDEN:
        if m not in res or m == "clase mayoritaria":
            continue
        al = {c: res[m][c]["alerta"]["0.1"] for c in claves}
        tau = {c: (res[m][c].get("tau") or {}).get(tau_clave) or (None, None) for c in claves}
        ece = res[m]["ia"].get("ece") or (None, None)
        if dos:
            filas.append([nombre_tex(m), pct(al["ia"]["fpr_sin_fuego"][0]), f"{pct(al['ia']['fpr_controlado'][0])} / {pct(al['humano']['fpr_controlado'][0])}",
                          pm(al["ia"]["ewt_mediana"][0], al["ia"]["ewt_mediana"][1], 1, True),
                          pm(al["humano"]["ewt_mediana"][0], al["humano"]["ewt_mediana"][1], 1, True),
                          pm(tau["ia"][0], tau["ia"][1], 1), pm(tau["humano"][0], tau["humano"][1], 1), pm(*ece)])
        else:
            filas.append([nombre_tex(m), pct(al["ia"]["fpr_sin_fuego"][0]), pct(al["ia"]["fpr_controlado"][0]),
                          pm(al["ia"]["ewt_mediana"][0], al["ia"]["ewt_mediana"][1], 1, True), pm(tau["ia"][0], tau["ia"][1], 1), pm(*ece)])
    nombre_tau = "MAE $\\tau$" if tau_clave == "mae_s" else "Error absoluto mediano de $\\tau$"
    if dos:
        encabezados = ["Modelo", "Falsas alarmas sin fuego", "Falsas alarmas en controlados (IA / humana)", "EWT IA (s)", "EWT humana (s)",
                       f"{nombre_tau} IA (s)", f"{nombre_tau} humana (s)", "ECE IA"]
        return tabular(ruta, encabezados, filas, "lccccccc")
    encabezados = ["Modelo", "Falsas alarmas sin fuego", "Falsas alarmas en controlados", "EWT (s)", f"{nombre_tau} (s)", "ECE"]
    return tabular(ruta, encabezados, filas, "lccccc")


def tex_tau(ruta, res, claves):
    from tablas_latex import tabular, pm
    filas = []
    for m in TEMPORALES:
        if m not in res:
            continue
        for clave in claves:
            t = res[m][clave]["tau"]
            filas.append([nombre_tex(m), ref_tex(clave), str(t["videos"]), pm(t["mediana_s"][0], t["mediana_s"][1], 1), pm(t["mae_s"][0], t["mae_s"][1], 1)])
    return tabular(ruta, ["Modelo", "Referencia", "Videos", "Error absoluto mediano (s)", "MAE (s)"], filas, "llccc")


def tex_cuadro_4_3(ruta, n):
    from tablas_latex import tabular
    v2, pa, pn = n["v2"], n["anterior"], n["nueva"]
    filas = [["3. Detección", "YOLOv8s", "FASDD CV (entrenamiento) y negativos de DetectiumFire", "FASDD CV (validación y prueba)"],
             ["3. Seguimiento", "ByteTrack", "No se entrena", "--"],
             ["4. Representación", "Descriptores y movimiento de la cámara", "No se entrena; se calcula", "--"],
             ["5 y 6. Modelo temporal y salidas", "Compuerta, CfC y cabezas",
              f"Videos de DetectiumFire con etiquetas de severidad: entrenamiento ({v2['entrenamiento']['videos']} videos, {v2['entrenamiento']['fuego']} con fuego)"
              f" y validación ({v2['validacion']['videos']} videos, {v2['validacion']['fuego']} con fuego); el modelo final se entrena con los dos",
              f"Prueba anterior sin fuga ({pa['videos']} videos, {pa['fuego']} con fuego) y prueba nueva ({pn['videos']} videos, {pn['fuego']} con fuego)"],
             ["7. Calibración", "Umbrales", f"Videos de DetectiumFire (calibración): {n['calibracion']} sin fuego o controlados",
              "Prueba anterior sin fuga y prueba nueva"],
             ["Referencias", "Gradient boosting, regresión logística, regla sin aprendizaje y clase mayoritaria",
              "Entrenamiento y validación (umbral de alerta con la calibración)", "Prueba anterior sin fuga y prueba nueva"]]
    return tabular(ruta, ["Etapa", "Componente", "Se entrena o ajusta con", "Se evalúa con"], filas, ["p{2.3cm}", "p{2.9cm}", "p{4.9cm}", "p{4.1cm}"])


def medir_cap5(config):
    import evaluar_prueba_v2 as ep
    from evaluacion_cap5 import Fuentes, corridas_disponibles, agregar_sin_tiempo, mayoritaria, decidir, medir
    from analisis_prueba import referencias
    dec = config["decision"]
    particion = {r["archivo"]: r for r in leer_csv(PARTICION_CAP5)}
    refs, sin_fuego = referencias("prueba", particion, METAS_CAP5)
    excl = set(r["archivo"] for r in leer_csv(EXCLUIDOS))
    refs_l = ep.recortar(refs, excl, tuple(refs))
    sin_fuego_l = [v for v in sin_fuego if v not in excl]
    tau = ep.tau_ref_de(os.path.join(ESCENA_CAP5, "prueba.npz"), tuple(refs))[0]
    ns = ns_cap5()
    lista, _ = corridas_disponibles(ns, config)
    lista = [c for c in lista if c["grupo"] == "base"]
    if sorted(c["nombre"] for c in lista if c["modelo"] in TEMPORALES) != sorted(ep.nombres_corridas()) or not any(c["modelo"] == "regla" for c in lista):
        fallar("faltan corridas del cap. 5")
    print("cap. 5: prediccion de gradient boosting y regresion logistica guardados...", flush=True)
    agregar_sin_tiempo(ns, config, lista)
    fuentes = Fuentes(ns, config)
    base = fuentes.pred(lista[0], "prueba")
    lista.append({"nombre": "clase mayoritaria", "modelo": "clase mayoritaria", "grupo": "base", "semilla": None, "fuente": "memoria",
                  "pred": {"prueba": mayoritaria(ns, refs, {v: x["t"] for v, x in base.items()})}, "umbral": None})
    completa, limpia = {}, {}
    for c in lista:
        pred = fuentes.pred(c, "prueba")
        final, t_alerta = decidir(pred, c["umbral"], dec)
        t_ref = tau if c["modelo"] in TEMPORALES else None
        probas = c["modelo"] not in ("regla", "clase mayoritaria")
        completa[c["nombre"]] = medir(pred, final, t_alerta, refs, sin_fuego, t_ref, probas)
        limpia[c["nombre"]] = medir(pred, final, t_alerta, refs_l, sin_fuego_l, t_ref, probas)
    print(f"cap. 5: {len(lista)} corridas medidas en la prueba anterior completa y sin fuga", flush=True)
    grupos = {m: [c["nombre"] for c in lista if c["modelo"] == m] for m in ORDEN}
    nivel_may = int(next(iter(lista[-1]["pred"]["prueba"].values()))["nivel"][0])
    videos = {"completa": {"fuego_ia": len(refs["ia"]["nivel"]), "fuego_humana": len(refs["humano"]["nivel"]), "sin_fuego": len(sin_fuego)},
              "limpia": {"fuego_ia": len(refs_l["ia"]["nivel"]), "fuego_humana": len(refs_l["humano"]["nivel"]), "sin_fuego": len(sin_fuego_l)},
              "excluidos": len(excl)}
    return {"particion": particion, "refs": refs, "refs_limpia": refs_l, "completa": completa, "limpia": limpia, "grupos": grupos,
            "nivel_mayoritaria": nivel_may, "videos": videos}


def control_bloque2(completa):
    guardado = leer_json(BLOQUE2)["corridas"]
    faltan = [n for n in completa if n not in guardado]
    peor, n_val = 0.0, 0
    for nombre, r in completa.items():
        if nombre not in guardado:
            continue
        for clave in r:
            for u, w in pares_corrida(r[clave], guardado[nombre][clave]):
                n_val += 1
                peor = max(peor, dif(u, w))
    return {"corridas": len(completa), "faltan_en_bloque2": faltan, "valores": n_val, "dif_max": peor, "igual": peor <= TOL and not faltan}


def control_limpia(limpia):
    guardado = leer_json(LIMPIA_CAP5)["modelos"]
    peor, n_val = 0.0, 0
    for m in ORDEN:
        for clave in ("ia", "humano"):
            x, y = limpia[m][clave], guardado[m][clave]["limpia"]
            pares = [(x["f1"], y["f1"]), (x["f1_ic"], y["f1_ic"]), (x["kappa"], y["kappa"]), (x["kappa_ic"], y["kappa_ic"]), (x["map"]["0.5"], y["map_05"])]
            if ("fpr_sin_fuego" in y) != ("0.1" in x["alerta"]):
                pares.append(((0.0,), (None,)))
            elif "fpr_sin_fuego" in y:
                al = x["alerta"]["0.1"]
                pares += [(al[k], y[k]) for k in ("fpr_sin_fuego", "fpr_controlado", "ewt_mediana", "antes_del_cambio", "sin_alerta")]
            for u, w in pares:
                for p, q in zip(u, w):
                    n_val += 1
                    peor = max(peor, dif(p, q))
    return {"valores": n_val, "dif_max": peor, "igual": peor <= TOL}


def control_tex(original):
    salida = {}
    with tempfile.TemporaryDirectory() as tmp:
        tex_nivel(os.path.join(tmp, "e9_nivel.tex"), original, ("ia", "humano"))
        tex_alerta(os.path.join(tmp, "e9_alerta.tex"), original, ("ia", "humano"), "mae_s")
        tex_tau(os.path.join(tmp, "b8_tiempo_peligro_5s.tex"), original, ("ia", "humano"))
        for n in TEX_CAP5:
            with open(os.path.join(tmp, n), "rb") as f1, open(os.path.join(TABLAS_CAP5, n), "rb") as f2:
                salida[n] = f1.read() == f2.read()
    return salida


def entrenar_sin_tiempo(rutas, metas, particion):
    from fase_e import vector_por_segundo
    from entrenar_temporal import verdad_escena
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    vec = {}
    for ruta in rutas:
        vec.update(vector_por_segundo(ruta))
    verdad = verdad_escena(metas, sorted(metas))
    x, y, sin_meta = [], [], []
    for v, filas in vec.items():
        if particion[v]["clase"] != "sin_fuego" and v not in verdad:
            sin_meta.append(v)
        for s, fila in filas:
            if particion[v]["clase"] == "sin_fuego":
                x.append(fila)
                y.append(0)
            elif s in verdad.get(v, {}):
                x.append(fila)
                y.append(verdad[v][s])
    x, y = np.array(x), np.array(y, int)
    modelos = {"gradient boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=SEMILLA_MODELOS),
               "regresion logistica": LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEMILLA_MODELOS)}
    avisos = {}
    for nombre, modelo in modelos.items():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            modelo.fit(x, y)
        avisos[nombre] = sorted(set(type(a.message).__name__ for a in w))
    info = {"videos": len(vec), "videos_sin_fuego": int(sum(particion[v]["clase"] == "sin_fuego" for v in vec)),
            "videos_fuego_sin_etiqueta": sorted(sin_meta), "segundos": int(len(y)), "segundos_por_nivel": np.bincount(y, minlength=3).tolist(),
            "columnas": int(x.shape[1]), "avisos": avisos}
    return modelos, info


def por_segundo_modelo(modelo, vec):
    pred = {}
    for v, filas in vec.items():
        prob = modelo.predict_proba(np.array([f for _, f in filas]))
        pred[v] = {"t": np.array([s + 0.5 for s, _ in filas]), "p": prob, "nivel": prob.argmax(axis=1).astype(np.int64),
                   "riesgo": 0.5 * prob[:, 1] + prob[:, 2]}
    return pred


def control_sin_tiempo(config, particion, dec):
    import joblib
    from fase_e import vector_por_segundo
    from analisis_prueba import desde_npz, predecir
    modelos, info = entrenar_sin_tiempo([os.path.join(ESCENA_CAP5, "entrenamiento.npz")], metas_de(METAS_CAP5, ("entrenamiento",)), particion)
    guardados = {n.replace("_", " "): c for n, c in config["referencias_sin_tiempo"]["modelos"].items()}
    cal = calibracion_cap5(particion)
    vec = {c: vector_por_segundo(os.path.join(ESCENA_CAP5, f"{c}.npz")) for c in ("calibracion", "prueba")}
    datos, info_c = desde_npz(os.path.join(ESCENA_CAP5, "calibracion.npz"))
    salida = {"entrenamiento": info, "videos_calibracion": len(cal), "modelos": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for nombre, modelo in modelos.items():
            g = guardados[nombre]
            if sha256(g["archivo"]) != g["sha256"]:
                fallar(f"el modelo guardado de {nombre} no coincide con la configuracion del cap. 5")
            viejo = joblib.load(g["archivo"])
            proba = 0.0
            for vv in vec.values():
                xx = np.array([f for filas in vv.values() for _, f in filas])
                proba = max(proba, float(np.abs(modelo.predict_proba(xx) - viejo.predict_proba(xx)).max()))
            pred = por_segundo_modelo(modelo, vec["calibracion"])
            umbral = conformal({v: float(d["riesgo"].max()) for v, d in pred.items()}, cal)
            ruta = os.path.join(tmp, f"{nombre.replace(' ', '_')}.joblib")
            joblib.dump(modelo, ruta)
            otro = predecir(datos, info_c, [], [{"corrida": nombre, "modelo": nombre, "pesos": ruta, "sha256": None, "umbral": {}}], dec)[0]["pred"]
            mismos = set(otro) == set(pred) and all(np.array_equal(otro[v]["t"], pred[v]["t"]) for v in pred)
            camino = max(float(np.abs(otro[v]["p"] - pred[v]["p"]).max()) for v in pred) if mismos else float("inf")
            salida["modelos"][nombre] = {"proba_dif_max": proba, "umbral": umbral, "umbral_guardado": g["umbral_alerta"],
                                         "umbral_dif_max": max(dif(umbral[k], g["umbral_alerta"][k]) for k in umbral),
                                         "camino_de_prediccion_dif_max": camino}
    salida["igual"] = all(x["proba_dif_max"] <= TOL and x["umbral_dif_max"] <= TOL and x["camino_de_prediccion_dif_max"] <= TOL
                          for x in salida["modelos"].values())
    return salida


def series_regla(por_carpeta):
    from escena_v2 import vectores_carpeta
    from regla_cap5 import I_FUEGO, I_HUMO
    salida = {}
    for carpeta, videos in sorted(por_carpeta.items()):
        videos = sorted(videos)
        for i in range(0, len(videos), LOTE_VIDEOS):
            parte = videos[i:i + LOTE_VIDEOS]
            vec = vectores_carpeta(carpeta, parte, 1.0, 10, "_alta")
            for v in parte:
                d = vec.pop(v, None)
                if d is None:
                    continue
                sel = np.zeros(len(d["t"]), bool)
                for j in np.unique(d["tramo"]):
                    idx = np.flatnonzero(d["tramo"] == j)
                    if len(idx) >= MIN_FOTOGRAMAS:
                        sel[idx] = True
                if sel.any():
                    orden = np.flatnonzero(sel)
                    orden = orden[np.argsort(d["t"][orden], kind="stable")]
                    salida[v] = {"t": d["t"][orden].astype(np.float64), "fuego": d["x"][orden, I_FUEGO], "humo": d["x"][orden, I_HUMO]}
            del vec
            print(f"regla: series de {min(i + LOTE_VIDEOS, len(videos))} de {len(videos)} videos de {carpeta}", flush=True)
    return salida


def buscar_regla(ser, verdad):
    from regla_cap5 import nivel, preparar_busqueda, f1_rapido
    from fase_e import histeresis, por_segundo
    fuegos = np.concatenate([ser[v]["fuego"] for v in verdad if v in ser])
    humos = np.concatenate([ser[v]["humo"] for v in verdad if v in ser])
    cand_f = sorted(set([0.0] + [float(np.percentile(fuegos, q)) for q in PERCENTILES]))
    cand_h = sorted(set([0.0] + [float(np.percentile(humos, q)) for q in PERCENTILES]))
    real, idx, fuego, humo, n = preparar_busqueda(ser, verdad)
    pares_f = list(itertools.combinations_with_replacement(cand_f, 2))
    pares_h = list(itertools.combinations_with_replacement(cand_h, 2))
    inicio = time.time()
    puntajes = []
    for i, (f1, f2) in enumerate(pares_f):
        for h1, h2 in pares_h:
            puntajes.append((f1_rapido(real, idx, fuego, humo, n, f1, f2, h1, h2), f1, f2, h1, h2))
        if (i + 1) % 30 == 0 or i + 1 == len(pares_f):
            print(f"regla: {len(puntajes)} de {len(pares_f) * len(pares_h)} combinaciones | {time.time() - inicio:.0f} s", flush=True)
    puntajes.sort(key=lambda x: -x[0])
    con_verdad = {v: s for v, s in ser.items() if v in verdad}
    tiempos = {v: s["t"] for v, s in con_verdad.items()}
    finalistas = []
    for sin_h, f1, f2, h1, h2 in puntajes[:FINALISTAS]:
        niveles = {v: histeresis(nivel(s, f1, f2, h1, h2), s["t"], PERMANENCIA) for v, s in con_verdad.items()}
        r = por_segundo(niveles, tiempos, verdad)
        finalistas.append({"f1_final": r["f1"], "f1_sin_histeresis": sin_h, "kappa": r["kappa"], "umbrales": [f1, f2, h1, h2]})
    mejor = max(finalistas, key=lambda x: x["f1_final"])
    print(f"regla: busqueda lista en {time.time() - inicio:.0f} s | f1 final {mejor['f1_final']:.4f}", flush=True)
    return {"mejor": mejor, "finalistas": finalistas, "candidatos_fuego": cand_f, "candidatos_humo": cand_h, "combinaciones": len(puntajes),
            "videos_con_etiqueta": len(verdad), "videos_con_serie": len(con_verdad), "fotogramas": int(len(fuego)), "segundos": int(n)}


def control_regla(particion):
    from regla_cap5 import nivel, riesgo
    from entrenar_temporal import verdad_escena
    guardado = leer_json(REGLA_JSON)
    conjuntos = ("calibracion", "validacion", "prueba")
    videos = {c: sorted(v for v, r in particion.items() if r["conjunto"] == c) for c in conjuntos}
    ser = series_regla({DESCRIPTORES_CAP5: set(v for vs in videos.values() for v in vs)})
    u = guardado["umbrales"]
    f1, f2, h1, h2 = u["fuego_incipiente"], u["fuego_incontrolado"], u["humo_incipiente"], u["humo_incontrolado"]
    salidas_iguales, riesgo_dif = True, 0.0
    for c in conjuntos:
        d = np.load(os.path.join(REGLA_CAP5, f"salidas_{c}.npz"))
        vs = [v for v in videos[c] if v in ser]
        archivo = np.array([v for v in vs for _ in range(len(ser[v]["t"]))], dtype=str)
        t = np.concatenate([ser[v]["t"] for v in vs])
        nv = np.concatenate([nivel(ser[v], f1, f2, h1, h2) for v in vs])
        rg = np.concatenate([riesgo(ser[v], f2, h2) for v in vs])
        iguales = len(t) == len(d["t"]) and np.array_equal(archivo, d["archivo"]) and np.array_equal(t, d["t"]) and np.array_equal(nv, d["nivel"])
        salidas_iguales = salidas_iguales and bool(iguales)
        riesgo_dif = max(riesgo_dif, float(np.abs(rg - d["riesgo"]).max()) if iguales else float("inf"))
    metas = metas_de(METAS_CAP5, ("validacion",), ("ia",))
    verdad = verdad_escena(metas, sorted(metas))
    b = buscar_regla({v: ser[v] for v in videos["validacion"] if v in ser}, verdad)
    cand = b["candidatos_fuego"] + b["candidatos_humo"]
    cand_g = guardado["candidatos_fuego"] + guardado["candidatos_humo"]
    cal = calibracion_cap5(particion)
    umbral = conformal({v: float(riesgo(ser[v], f2, h2).max()) for v in cal if v in ser}, cal)
    salida = {"salidas_iguales": salidas_iguales, "riesgo_dif_max": riesgo_dif,
              "umbrales": b["mejor"]["umbrales"], "umbrales_dif_max": max(dif(x, y) for x, y in zip(b["mejor"]["umbrales"], [f1, f2, h1, h2])),
              "f1_final": b["mejor"]["f1_final"], "f1_final_dif": dif(b["mejor"]["f1_final"], guardado["validacion"]["f1_final"]),
              "candidatos_dif_max": max(dif(x, y) for x, y in zip(cand, cand_g)) if len(cand) == len(cand_g) else float("inf"),
              "combinaciones": b["combinaciones"], "combinaciones_guardadas": guardado["combinaciones"],
              "umbral_alerta": umbral, "umbral_alerta_dif_max": max(dif(umbral[k], guardado["umbral_alerta"][k]) for k in umbral),
              "videos_calibracion": len(cal)}
    salida["igual"] = (salidas_iguales and riesgo_dif <= TOL and salida["umbrales_dif_max"] <= TOL and salida["f1_final_dif"] <= TOL
                       and salida["candidatos_dif_max"] <= TOL and b["combinaciones"] == guardado["combinaciones"] and salida["umbral_alerta_dif_max"] <= TOL)
    return salida


def clase_mayoritaria(ruta_metas, conjuntos):
    from entrenar_temporal import verdad_escena
    metas = metas_de(ruta_metas, conjuntos, ("ia",))
    cuenta = np.zeros(3, int)
    for seg in verdad_escena(metas, sorted(metas)).values():
        if seg:
            cuenta += np.bincount(list(seg.values()), minlength=3)[:3]
    return int(cuenta.argmax()), cuenta.tolist()


def modo_control(a):
    from salidas_congeladas import leer_config
    from evaluacion_cap5 import pesos_bootstrap
    revisar_memoria("control del cap. 5", a.min_libre_gb)
    inicio = time.time()
    config = leer_config(CONFIG_CAP5)
    dec = config["decision"]
    m5 = medir_cap5(config)
    pesos = pesos_bootstrap(m5["refs"], REMUESTREOS, SEMILLA_BOOT)
    pesos_l = pesos_bootstrap(m5["refs_limpia"], REMUESTREOS, SEMILLA_BOOT)
    original = {m: {c: resumir([m5["completa"][n] for n in m5["grupos"][m]], c, pesos[c]) for c in m5["refs"]} for m in ORDEN}
    limpia = {m: {c: resumir([m5["limpia"][n] for n in m5["grupos"][m]], c, pesos_l[c]) for c in m5["refs_limpia"]} for m in ORDEN}
    controles = {"bloque2": control_bloque2(m5["completa"]), "tex_cap5": control_tex(original), "prueba_limpia": control_limpia(limpia)}
    print(f"control 1: cap. 5 en la prueba anterior completa contra bloque2.json: {controles['bloque2']['corridas']} corridas, "
          f"{controles['bloque2']['valores']} valores, diferencia maxima {controles['bloque2']['dif_max']:.2e}", flush=True)
    print("control 2: tablas del cap. 5 regeneradas byte a byte: " + ", ".join(f"{n} {'igual' if x else 'distinta'}" for n, x in controles["tex_cap5"].items()), flush=True)
    print(f"control 3: cap. 5 en la prueba anterior sin fuga contra metricas_prueba_limpia.json: {controles['prueba_limpia']['valores']} valores, "
          f"diferencia maxima {controles['prueba_limpia']['dif_max']:.2e}", flush=True)
    controles["sin_tiempo"] = control_sin_tiempo(config, m5["particion"], dec)
    for n, x in controles["sin_tiempo"]["modelos"].items():
        print(f"control 4: {n} reentrenado con el codigo de este script: probabilidades {x['proba_dif_max']:.2e}, umbral de alerta "
              f"{x['umbral_dif_max']:.2e}, camino de prediccion del cap. 5 {x['camino_de_prediccion_dif_max']:.2e}", flush=True)
    controles["regla"] = control_regla(m5["particion"])
    r = controles["regla"]
    print(f"control 5: regla: salidas {'iguales' if r['salidas_iguales'] else 'distintas'} (riesgo {r['riesgo_dif_max']:.2e}), umbrales {r['umbrales_dif_max']:.2e}, "
          f"f1 final {r['f1_final_dif']:.2e}, umbral de alerta {r['umbral_alerta_dif_max']:.2e}", flush=True)
    k, cuenta = clase_mayoritaria(METAS_CAP5, ("entrenamiento",))
    controles["mayoritaria"] = {"nivel": k, "segundos_por_nivel": cuenta, "nivel_cap5": m5["nivel_mayoritaria"], "igual": k == m5["nivel_mayoritaria"]}
    print(f"control 6: clase mayoritaria del cap. 5 = nivel {k} (segundos por nivel {cuenta}): {'igual' if controles['mayoritaria']['igual'] else 'distinta'}", flush=True)
    ok = (controles["bloque2"]["igual"] and all(controles["tex_cap5"].values()) and controles["prueba_limpia"]["igual"] and controles["sin_tiempo"]["igual"]
          and controles["regla"]["igual"] and controles["mayoritaria"]["igual"])
    escribir_json(RUTA_CONTROL, {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "ok": ok, "controles": controles, "videos": m5["videos"],
                                 "original": original, "limpia_cap5": limpia, "segundos": time.time() - inicio})
    print(f"control del cap. 5 {'completo: todo igual' if ok else 'con diferencias'} | {RUTA_CONTROL} | {(time.time() - inicio) / 60:.1f} min", flush=True)
    if not ok:
        fallar("algun control del cap. 5 no paso; no se sigue")


def procedimiento(fecha, cal, fuera, n):
    L = ["# fase 3: referencias con la particion v2 (procedimiento fijado antes de evaluar las pruebas)", "",
         f"fecha: {fecha}. lo escribe `python resultados/v2/cuadros_tesis_v2.py referencias` antes de entrenar las referencias y antes de leer las pruebas.", "",
         "estado al escribir esto: el control del cap. 5 paso (`resultados/v2/tesis/control_cap5.json`). el codigo de este script reproduce `bloque2.json`, "
         "`metricas_prueba_limpia.json`, `e9_nivel.tex`, `e9_alerta.tex` y `b8_tiempo_peligro_5s.tex`, los modelos guardados de gradient boosting y regresion "
         "logistica con sus umbrales, las salidas, umbrales y busqueda de la regla, y la clase mayoritaria del cap. 5. ninguna de las 4 referencias se entreno "
         "ni se evaluo antes con la particion v2.", "",
         "## que se entrena y con que", "",
         "- gradient boosting: `HistGradientBoostingClassifier(class_weight=\"balanced\", random_state=42)`; regresion logistica: "
         "`LogisticRegression(class_weight=\"balanced\", max_iter=3000, random_state=42)`. son los del cap. 5 (`fase_e_final.py`).",
         "- entrada de los dos: media por segundo del vector de escena normalizado (la normalizacion del paso 4, ajustada solo con el entrenamiento v2), de "
         "`datos_ampliacion/escena_v2/entrenamiento_validacion.npz` (entrenamiento + validacion v2).",
         "- etiquetas: en los videos sin fuego, controlado en todos los segundos; en los de fuego, el nivel de la ia en cada segundo del tramo util.",
         "- prediccion: la clase mas probable de cada segundo; riesgo = 0.5 p(incipiente) + p(incontrolado).",
         "- regla sin aprendizaje: el procedimiento de `regla_cap5.py` con el area de deteccion de fuego y de humo sin normalizar, en los fotogramas de tramos "
         "con al menos 10 fotogramas. candidatos: 0 y los percentiles 5 a 95 (cada 5) por fotograma; todas las combinaciones con umbral incipiente <= "
         "incontrolado en fuego y en humo; se ordenan por f1 macro por segundo sin histeresis y las 50 mejores se vuelven a medir con la histeresis de 2 s; gana "
         "la de mayor f1. en el cap. 5 la busqueda se hizo en validacion; aqui se hace en los videos de fuego de entrenamiento + validacion v2 con etiquetas "
         "de la ia. riesgo de la regla: max(area de fuego / umbral incontrolado de fuego, area de humo / umbral incontrolado de humo), sin tope.",
         "- clase mayoritaria: el nivel con mas segundos en las etiquetas de la ia de entrenamiento + validacion v2; riesgo 0, sin alerta.",
         f"- umbral de alerta (gradient boosting, regresion logistica y regla): conformal por video con el riesgo maximo de los {len(cal)} videos de calibracion "
         f"del paso 5 (los {len(cal) + len(fuera)} del cap. 5 sin {', '.join(fuera)}), alfa 0.1 (principal) y 0.05.",
         "- decision: la configuracion congelada del cap. 5 (histeresis de 2 s, factor de desactivacion 0.8, permanencia de la alerta de 2 s).", "",
         "## como se evaluan", "",
         f"- una sola vez, en la prueba anterior sin fuga ({n['anterior']} videos: los {n['anterior'] + n['excluidos']} de la prueba anterior menos los "
         f"{n['excluidos']} de `resultados/fuga/prueba_excluidos.csv`) y en la prueba nueva ({n['nueva']} videos), con los escenarios del paso 6 (`escenario` de "
         "`evaluar_prueba_v2.py`) y las funciones `decidir` y `medir` de `evaluacion_cap5.py`.",
         "- una sola referencia en las dos pruebas: las etiquetas de la ia (regla de la tesis desde el 2026-12-06).",
         "- antes de medir las referencias se comprueba que esos escenarios reproducen las 5 semillas de la gru de `resultados/v2/prueba/metricas.json` "
         "(metricas por corrida e ic).",
         "- ic 95 %: bootstrap de videos con los mismos 1000 remuestreos (semilla 42) del paso 6.",
         "- nada se ajusta con las pruebas y los resultados no cambian nada de lo anterior. el script no vuelve a evaluar si ya existe "
         "`resultados/v2/tesis/referencias_v2.json`.", ""]
    return "\n".join(L)


def control_escenarios(escenarios, m3, dec):
    import evaluar_prueba_v2 as ep
    from evaluacion_cap5 import pred_modelo, pesos_bootstrap
    umbrales = ep.umbrales_v2()
    salida = {}
    for esc, e in escenarios.items():
        rs, peor, n_val = [], 0.0, 0
        info = m3["pruebas"][esc]
        conteos = len(e["sin_fuego"]) == info["sin_fuego"] and list(e["refs"]) == list(info["refs"])
        conteos = conteos and all(len(e["refs"][c]["nivel"]) == info["refs"][c]["videos_fuego"] for c in e["refs"])
        for s in SEMILLAS:
            n = f"gru_s{s}"
            d = ep.salidas_v2(n, e["conjunto"], e)
            pred = pred_modelo(e["t"], e["archivo"], d["p1"], d["p2"], d["riesgo"], d["tau"], e["cache"])
            r = ep.medir_pred(pred, umbrales["gru"]["por_semilla"][str(s)], dec, e)
            for clave in e["refs"]:
                for u, w in pares_corrida(r[clave], m3["corridas"][esc][n][clave]):
                    n_val += 1
                    peor = max(peor, dif(u, w))
            rs.append(r)
        pesos = pesos_bootstrap(e["refs"], REMUESTREOS, SEMILLA_BOOT)
        for clave in e["refs"]:
            fila, g = resumir(rs, clave, pesos[clave]), m3["fase3"][esc][clave]["gru"]
            for u, w in ((fila["f1_ic"], g["f1_ic"]), (fila["kappa_ic"], g["kappa_ic"]), (fila["f1"], g["f1"]), (fila["kappa"], g["kappa"])):
                for p, q in zip(u, w):
                    n_val += 1
                    peor = max(peor, dif(p, q))
        salida[esc] = {"conteos_iguales": bool(conteos), "valores": n_val, "dif_max": peor}
        print(f"control de {TITULO[esc]}: las 5 semillas de la gru reproducen metricas.json: {n_val} valores, diferencia maxima {peor:.2e}", flush=True)
    salida["igual"] = all(x["conteos_iguales"] and x["dif_max"] <= TOL for x in salida.values())
    return salida


def modo_referencias(a):
    import joblib
    import evaluar_prueba_v2 as ep
    from salidas_congeladas import leer_config
    from evaluacion_cap5 import decidir, medir, pesos_bootstrap, indices_por_video
    from analisis_prueba import desde_npz, predecir
    from entrenar_temporal import verdad_escena
    from entrenar_final_v2 import lista_calibracion
    from regla_cap5 import nivel, riesgo
    if os.path.exists(RUTA_REFERENCIAS):
        fallar("las referencias ya se evaluaron en las pruebas (resultados/v2/tesis/referencias_v2.json); no se evaluan otra vez")
    if not os.path.exists(RUTA_CONTROL) or not leer_json(RUTA_CONTROL).get("ok"):
        fallar("falta el control del cap. 5 o no paso; corre primero: python resultados/v2/cuadros_tesis_v2.py control")
    revisar_memoria("referencias con la particion v2", a.min_libre_gb)
    inicio = time.time()
    config = leer_config(CONFIG_CAP5)
    dec = config["decision"]
    particion = {r["archivo"]: r for r in leer_csv(PARTICION)}
    cal, fuera = lista_calibracion()
    excl = sorted(r["archivo"] for r in leer_csv(EXCLUIDOS))
    n_prueba = sum(r["conjunto"] == "prueba" for r in particion.values())
    n = {"anterior": n_prueba - len(excl), "excluidos": len(excl), "nueva": sum(r["conjunto"] == "prueba_nueva" for r in particion.values())}
    escribir_texto(RUTA_PROCEDIMIENTO, procedimiento(time.strftime("%Y-%m-%d %H:%M:%S"), cal, fuera, n))
    sha_proc = sha256(RUTA_PROCEDIMIENTO)
    print(f"procedimiento escrito antes de entrenar y de leer las pruebas: {RUTA_PROCEDIMIENTO}", flush=True)

    union = set(np.load(UNION)["seq_archivo"].tolist())
    if any(particion[v]["conjunto"] not in CONJ_ENTRENAR for v in union):
        fallar("la union de entrenamiento y validacion tiene videos de otros conjuntos")
    print("entrenando gradient boosting y regresion logistica con entrenamiento + validacion v2...", flush=True)
    modelos, info_ent = entrenar_sin_tiempo([UNION], metas_de(METAS, CONJ_ENTRENAR), particion)
    if info_ent["videos_fuego_sin_etiqueta"]:
        print(f"aviso: {len(info_ent['videos_fuego_sin_etiqueta'])} videos de fuego sin etiqueta valida no aportan segundos", flush=True)
    archivos = {}
    for nombre, modelo in modelos.items():
        ruta = os.path.join(TRABAJO, "referencias", f"{nombre.replace(' ', '_')}.joblib")
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        joblib.dump(modelo, ruta)
        archivos[nombre] = {"archivo": ruta.replace(os.sep, "/"), "sha256": sha256(ruta)}
    del modelos
    print(f"entrenados con {info_ent['segundos']} segundos de {info_ent['videos']} videos (por nivel {info_ent['segundos_por_nivel']}); avisos: "
          + "; ".join(f"{k} {', '.join(v) if v else 'ninguno'}" for k, v in info_ent["avisos"].items()), flush=True)
    sin_tiempo = [{"corrida": m, "modelo": m, "pesos": archivos[m]["archivo"], "sha256": archivos[m]["sha256"], "umbral": {}} for m in SIN_TIEMPO]
    datos, info = desde_npz(os.path.join(ESCENA, "calibracion.npz"))
    umbrales = {c["modelo"]: conformal({v: float(d["riesgo"].max()) for v, d in c["pred"].items()}, cal) for c in predecir(datos, info, [], sin_tiempo, dec)}
    del datos, info

    conjuntos = CONJ_ENTRENAR + ("calibracion", "prueba", "prueba_nueva")
    por_carpeta = defaultdict(set)
    for v, r in particion.items():
        if r["conjunto"] in conjuntos:
            por_carpeta[r["carpeta_descriptores"].replace("/", os.sep)].add(v)
    ser = series_regla(por_carpeta)
    metas_ia = metas_de(METAS, CONJ_ENTRENAR, ("ia",))
    verdad = verdad_escena(metas_ia, sorted(metas_ia))
    busqueda = buscar_regla({v: s for v, s in ser.items() if particion[v]["conjunto"] in CONJ_ENTRENAR}, verdad)
    f1, f2, h1, h2 = busqueda["mejor"]["umbrales"]
    umbrales["regla"] = conformal({v: float(riesgo(ser[v], f2, h2).max()) for v in cal if v in ser}, cal)
    for c in ("calibracion", "prueba", "prueba_nueva"):
        vs = sorted(v for v in ser if particion[v]["conjunto"] == c)
        ruta = os.path.join(TRABAJO, "regla", f"salidas_{c}.npz")
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        np.savez_compressed(ruta, archivo=np.array([v for v in vs for _ in range(len(ser[v]["t"]))], dtype=str), t=np.concatenate([ser[v]["t"] for v in vs]),
                            nivel=np.concatenate([nivel(ser[v], f1, f2, h1, h2) for v in vs]), riesgo=np.concatenate([riesgo(ser[v], f2, h2) for v in vs]))
    k, cuenta = clase_mayoritaria(METAS, CONJ_ENTRENAR)
    print(f"umbrales de alerta (alfa 0.1) con {len(cal)} videos de calibracion: " + ", ".join(f"{m} {umbrales[m]['0.1']:.4f}" for m in umbrales)
          + f" | regla: fuego {f1:.4f} / {f2:.4f}, humo {h1:.4f} / {h2:.4f} | clase mayoritaria: nivel {k}", flush=True)

    m3 = leer_json(METRICAS)
    escenarios = {"anterior_limpia": ep.escenario("anterior_limpia", "prueba", particion, METAS, os.path.join(ESCENA, "prueba.npz"), ("ia", "humano"), excl),
                  "nueva": ep.escenario("nueva", "prueba_nueva", particion, METAS, os.path.join(ESCENA, "prueba_nueva.npz"), ("ia",))}
    control_esc = control_escenarios(escenarios, m3, dec)
    if not control_esc["igual"]:
        escribir_json(os.path.join(SALIDA, "control_escenarios_fallido.json"), control_esc)
        fallar("los escenarios no reproducen el paso 6; no se miden las referencias")
    pred_st = {}
    for esc, e in escenarios.items():
        datos, info = desde_npz(os.path.join(ESCENA, f"{e['conjunto']}.npz"))
        for c in predecir(datos, info, [], [dict(s, umbral=umbrales[s["modelo"]]) for s in sin_tiempo], dec):
            pred_st[(esc, c["modelo"])] = c["pred"]
        del datos, info
    resumen, corridas, control_may = {}, {}, {}
    for esc, e in escenarios.items():
        pesos = pesos_bootstrap(e["refs"], REMUESTREOS, SEMILLA_BOOT)
        refs = {REFERENCIA: e["refs"][REFERENCIA]}
        t_video = {v: e["t"][i].astype(np.float64) for v, i in indices_por_video(e["archivo"], e["t"]).items()}
        preds = {"gradient boosting": pred_st[(esc, "gradient boosting")], "regresion logistica": pred_st[(esc, "regresion logistica")],
                 "regla": {v: {"t": ser[v]["t"], "p": np.ones((len(ser[v]["t"]), 3)), "nivel": nivel(ser[v], f1, f2, h1, h2), "riesgo": riesgo(ser[v], f2, h2),
                               "tau": None, "idx": None} for v in sorted(ser) if particion[v]["conjunto"] == e["conjunto"]},
                 "clase mayoritaria": {v: {"t": t, "p": np.tile(np.eye(3)[k], (len(t), 1)), "nivel": np.full(len(t), k, np.int64), "riesgo": np.zeros(len(t)),
                                           "tau": None, "idx": None} for v, t in t_video.items()}}
        umbral_de = {"gradient boosting": umbrales["gradient boosting"], "regresion logistica": umbrales["regresion logistica"], "regla": umbrales["regla"],
                     "clase mayoritaria": None}
        resumen[esc], corridas[esc] = {}, {}
        for b in BASES:
            final, t_alerta = decidir(preds[b], umbral_de[b], dec)
            r = medir(preds[b], final, t_alerta, refs, e["sin_fuego"], None, b not in ("regla", "clase mayoritaria"))
            resumen[esc][b] = {c: resumir([r], c, pesos[c]) for c in refs}
            corridas[esc][b] = sin_matrices(r)
            if b == "clase mayoritaria":
                control_may[esc] = {c: {"nivel": k, "segundos": int(r[c]["conf_videos"].sum()),
                                        "segundos_predichos_por_nivel": r[c]["conf_videos"].sum(axis=(0, 1)).astype(int).tolist(),
                                        "segundos_reales_por_nivel": r[c]["conf_videos"].sum(axis=(0, 2)).astype(int).tolist()} for c in refs}
            print(f"{TITULO[esc]}: medido {NOMBRE[b]}", flush=True)
    escribir_json(RUTA_REFERENCIAS, {
        "fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "procedimiento": {"archivo": RUTA_PROCEDIMIENTO.replace(os.sep, "/"), "sha256": sha_proc},
        "decision": dec, "entrenamiento": dict(info_ent, datos=UNION.replace(os.sep, "/"), sha256_datos=sha256(UNION)),
        "modelos": {m: dict(archivos[m], umbral_alerta=umbrales[m]) for m in SIN_TIEMPO},
        "regla": {"umbrales": {"fuego_incipiente": f1, "fuego_incontrolado": f2, "humo_incipiente": h1, "humo_incontrolado": h2},
                  "umbral_alerta": umbrales["regla"], "busqueda": busqueda, "videos_con_serie": len(ser), "salidas": os.path.join(TRABAJO, "regla").replace(os.sep, "/")},
        "clase_mayoritaria": {"nivel": k, "segundos_por_nivel": cuenta, "en_las_pruebas": control_may},
        "calibracion": {"videos": len(cal), "fuera": fuera}, "control_escenarios": control_esc, "resumen": resumen, "corridas": corridas,
        "segundos": time.time() - inicio})
    print(f"referencias evaluadas una sola vez en las dos pruebas: {RUTA_REFERENCIAS} | {(time.time() - inicio) / 60:.1f} min", flush=True)


def huella(r):
    return [primero(r["f1"]), primero(r["kappa"])] + [primero(r["map"][u]) for u in TIOU]


def huella_corrida(r):
    return [r["f1"], r["kappa"]] + [r["map"][u]["promedio"] for u in TIOU]


def iguales(x, y):
    return all(dif(a, b) <= TOL for a, b in zip(x, y))


def control_referencias(m3, ref, ctl, hoy, claves):
    lineas, ok = [], True
    for esc in ESCENARIOS:
        for c in claves[esc]:
            quien = TITULO[esc]
            otros = {f"{m} (media)": huella(hoy[esc][m][c]) for m in TEMPORALES}
            otros.update({f"{m}_s{s}": huella_corrida(m3["corridas"][esc][f"{m}_s{s}"][c]) for m in TEMPORALES for s in SEMILLAS})
            propias, limpio = {}, True
            for b in BASES:
                h = huella(hoy[esc][b][c])
                if not iguales(h, huella_corrida(ref["corridas"][esc][b][c])):
                    limpio = False
                    lineas.append(f"falla ({quien}): el resumen de {NOMBRE[b]} no sale de su propia corrida")
                choques = [k for k, x in otros.items() if iguales(h, x)] + [NOMBRE[k] for k, x in propias.items() if iguales(h, x)]
                if b != "clase mayoritaria" and esc == "anterior_limpia" and iguales(h, huella(ctl["limpia_cap5"][b][c])):
                    choques.append(f"{NOMBRE[b]} del cap. 5")
                if choques:
                    limpio = False
                    lineas.append(f"falla ({quien}): {NOMBRE[b]} tiene los mismos f1, kappa y map que {', '.join(choques)}")
                propias[b] = h
            ok = ok and limpio
            lineas.append(f"{quien}: f1 / kappa / map 0.5 de cada referencia: "
                          + "; ".join(f"{NOMBRE[b]} {n3(propias[b][0])} / {n3(propias[b][1])} / {n3(propias[b][3])}" for b in BASES)
                          + (f". cada una sale de su propia corrida y no coincide con otra referencia ni con los {len(otros)} resultados de cfc, gru, lstm y "
                             f"mamba (medias y corridas){', ni con su version del cap. 5' if esc == 'anterior_limpia' else ''}" if limpio else
                             ". falla: ver las lineas de arriba"))
            cm = ref["clase_mayoritaria"]["en_las_pruebas"][esc][c]
            r = hoy[esc]["clase mayoritaria"][c]
            k, total, pred = cm["nivel"], cm["segundos"], cm["segundos_predichos_por_nivel"]
            otro_nivel = total - pred[k]
            kap, kic = primero(r["kappa"]), r["kappa_ic"]
            if ref["corridas"][esc]["clase mayoritaria"][c]["alerta"]:
                ok = False
                lineas.append(f"falla ({quien}): la clase mayoritaria tiene alerta")
            if otro_nivel == 0:
                exacto = abs(kap) <= TOL and all(abs(x) <= TOL for x in kic)
                ok = ok and exacto
                lineas.append(f"{quien}: clase mayoritaria = nivel {k} en los {total} segundos evaluados; kappa {kap:.6f} [{kic[0]:.6f}; {kic[1]:.6f}]: "
                              + ("exactamente 0, como debe ser" if exacto else "falla: deberia ser exactamente 0"))
            else:
                lineas.append(f"{quien}: clase mayoritaria = nivel {k} en {pred[k]} de {total} segundos; los otros {otro_nivel} no tienen ningun fotograma procesado "
                              f"y cuentan como controlado (regla del cap. 5), por eso el kappa no es exactamente 0: {kap:.6f} [{kic[0]:.6f}; {kic[1]:.6f}] "
                              f"(en el cuadro sale {n3(kap)})")
    return ok, lineas


def cargar_todo():
    for ruta in (RUTA_CONTROL, RUTA_REFERENCIAS, METRICAS):
        if not os.path.exists(ruta):
            fallar(f"falta {ruta}; corre antes los modos control y referencias")
    m3, ref, ctl = leer_json(METRICAS), leer_json(RUTA_REFERENCIAS), leer_json(RUTA_CONTROL)
    if not ctl.get("ok") or not ref["control_escenarios"]["igual"]:
        fallar("los controles no pasaron; no se arman las tablas")
    claves = {esc: [REFERENCIA] for esc in ESCENARIOS}
    for esc in ESCENARIOS:
        for b in BASES:
            if list(ref["resumen"][esc][b]) != claves[esc] or list(ref["corridas"][esc][b]) != claves[esc]:
                fallar(f"las referencias de {TITULO[esc]} no estan medidas solo con la referencia de la ia")
    hoy, corridas, ewt = {}, {}, {}
    for esc in ESCENARIOS:
        hoy[esc] = {m: {c: m3["fase3"][esc][c][m] for c in claves[esc]} for m in TEMPORALES}
        hoy[esc].update({b: ref["resumen"][esc][b] for b in BASES})
        corridas[esc] = {m: [m3["corridas"][esc][f"{m}_s{s}"][REFERENCIA] for s in SEMILLAS] for m in TEMPORALES}
        corridas[esc].update({b: [ref["corridas"][esc][b][REFERENCIA]] for b in BASES})
        ewt[esc] = {m: {c: [m3["corridas"][esc][f"{m}_s{s}"][c]["alerta"]["0.1"]["ewt_mediana"] for s in SEMILLAS] for c in claves[esc]} for m in TEMPORALES}
        ewt[esc].update({b: {c: [ref["corridas"][esc][b][c]["alerta"]["0.1"]["ewt_mediana"]] for c in claves[esc]} for b in BASES if b != "clase mayoritaria"})
    p5, p3 = leer_csv(PARTICION_CAP5), leer_csv(PARTICION)

    def por(p, c):
        vs = [r for r in p if r["conjunto"] == c]
        return {"videos": len(vs), "fuego": sum(r["clase"] == "fuego" for r in vs), "sin_fuego": sum(r["clase"] == "sin_fuego" for r in vs),
                "umbral": sum(r["calibra_umbral"] == "si" for r in vs)}

    pr = m3["pruebas"]
    fuera = leer_json(RESUMEN_PARTICION)["decisiones"]["fuera_de_recalibracion_paso5"]
    n = {"cap5": {c: por(p5, c) for c in ("entrenamiento", "validacion", "calibracion", "prueba")},
         "v2": {c: por(p3, c) for c in ("entrenamiento", "validacion", "calibracion", "prueba", "prueba_nueva")},
         "anterior": {"videos": pr["anterior_limpia"]["refs"]["ia"]["videos_fuego"] + pr["anterior_limpia"]["sin_fuego"],
                      "fuego": pr["anterior_limpia"]["refs"]["ia"]["videos_fuego"], "sin_fuego": pr["anterior_limpia"]["sin_fuego"]},
         "nueva": {"videos": pr["nueva"]["refs"]["ia"]["videos_fuego"] + pr["nueva"]["sin_fuego"], "fuego": pr["nueva"]["refs"]["ia"]["videos_fuego"],
                   "sin_fuego": pr["nueva"]["sin_fuego"]},
         "original": ctl["videos"]["completa"], "excluidos": ctl["videos"]["excluidos"], "calibracion": ref["calibracion"]["videos"],
         "fuera_calibracion": [f"{x['archivo']}, misma escena que {', '.join(x['con'])}" for x in fuera]}
    ok, lineas = control_referencias(m3, ref, ctl, hoy, claves)
    if not ok:
        print("\n".join(lineas), flush=True)
        fallar("las referencias no tienen resultados propios o la clase mayoritaria no cuadra; no se arman las tablas")
    return {"m3": m3, "ref": ref, "ctl": ctl, "hoy": hoy, "original": ctl["original"], "corridas": corridas, "ewt": ewt, "claves": claves, "n": n,
            "control_referencias": lineas, "holm": holm_ia(m3)}


def holm_ia(m3):
    from evaluacion_cap5 import holm
    calculados = ("p_holm", "significativa_holm", "significativa_sin_correccion")
    guardadas = m3["comparacion"]
    todas = holm([{k: v for k, v in x.items() if k not in calculados} for x in guardadas])
    peor = max(dif(a["p_holm"], b["p_holm"]) for a, b in zip(todas, guardadas))
    banderas = all(a[k] == b[k] for a, b in zip(todas, guardadas) for k in calculados[1:])
    if peor > TOL or not banderas:
        fallar("la correccion de holm de evaluacion_cap5.py no reproduce los p_holm de metricas.json; no se sigue")
    ia = holm([{k: v for k, v in x.items() if k not in calculados} for x in guardadas if x["referencia"] == REFERENCIA], ALFA_HOLM)
    metricas = sorted(set(x["metrica"] for x in ia))
    if len(ia) != len(TEMPORALES) * len(metricas) or sorted(set(x["modelo"] for x in ia)) != sorted(TEMPORALES):
        fallar("la familia de comparaciones de la ia no tiene un modelo por metrica")
    pruebas = [{"modelo": x["modelo"], "metrica": x["metrica"], "cap5": x["cap5"], "fase3": x["fase3"], "diferencia": x["punto"], "ic_diferencia": x["ic"],
                "p": x["p"], "p_holm": x["p_holm"], "significativa_holm": x["significativa_holm"],
                "ic_sin_el_cero": x["significativa_sin_correccion"]} for x in ia]
    return {"familia": f"referencia {REFERENCIA}, prueba anterior sin fuga, fase 3 contra cap. 5 (5 semillas de cada modelo)",
            "fuente": METRICAS.replace(os.sep, "/"), "sha256_fuente": sha256(METRICAS),
            "metodo": "holm de evaluacion_cap5.py sobre los p de metricas.json, sin cambiarlos; metricas.json no se modifica",
            "alfa": ALFA_HOLM, "comparaciones": len(ia), "metricas": metricas, "significativas": sum(x["significativa_holm"] for x in ia),
            "control": {"descripcion": "la misma funcion sobre las comparaciones de metricas.json reproduce sus p_holm", "comparaciones": len(guardadas),
                        "dif_max": peor, "igual": True},
            "pruebas": pruebas}


def figura(pm_dict, nombre):
    import figuras_tesis_cap5 as ft
    ft.estilo("STIXGeneral", 9.5)
    rutas = []
    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            ft.map_tiou(argparse.Namespace(tesis=tmp, salida=tmp, dpi=150), pm_dict, ANCHO_CM / 2.54)
        for ext in ("pdf", "png"):
            destino = os.path.join(SALIDA, f"{nombre}.{ext}")
            shutil.move(os.path.join(tmp, f"map_tiou.{ext}"), destino)
            rutas.append(destino)
    return rutas


def n3(x):
    return "-" if x is None else f"{x:.3f}"


def n1(x):
    return "-" if x is None else f"{x:.1f}"


def n1s(x):
    return "-" if x is None else f"{x:+.1f}"


def pc(x):
    return "-" if x is None else f"{100.0 * x:.1f} %"


def primero(par):
    return None if par is None else par[0]


def expandir(grupos, anchos=None):
    filas = []
    for i, grupo in enumerate(grupos):
        for fila in grupo:
            partes = [textwrap.wrap(c, anchos[j]) or [""] if anchos and anchos[j] else [c] for j, c in enumerate(fila)]
            alto = max(len(p) for p in partes)
            filas += [[p[k] if k < len(p) else "" for p in partes] for k in range(alto)]
        if i < len(grupos) - 1:
            filas.append([""] * len(grupos[0][0]))
    return filas


def imprimir(titulo, encabezados, filas, notas):
    from tablas_antes_despues import imprimir_tabla
    imprimir_tabla(titulo, encabezados, [list(c) for c in zip(*filas)], notas)


def tabla_4_3(d):
    n, c5, v2 = d["n"], d["n"]["cap5"], d["n"]["v2"]
    o, pa, pn = n["original"], n["anterior"], n["nueva"]
    grupos = [
        [["3. deteccion", "se entrena con", "fasdd cv (entrenamiento) y negativos de detectiumfire", "igual (el detector no se reentreno)"],
         ["", "se evalua con", "fasdd cv (validacion y prueba)", "igual"]],
        [["3. seguimiento", "se entrena con", "no se entrena", "igual"]],
        [["4. representacion", "se entrena con", "no se entrena; se calcula", "igual"]],
        [["5 y 6. modelo temporal y salidas", "se entrena con",
          f"videos de detectiumfire con etiquetas de severidad: entrenamiento ({c5['entrenamiento']['videos']} videos, {c5['entrenamiento']['fuego']} con fuego) "
          f"y validacion ({c5['validacion']['videos']}, {c5['validacion']['fuego']} con fuego)",
          f"entrenamiento ({v2['entrenamiento']['videos']} videos, {v2['entrenamiento']['fuego']} con fuego) y validacion ({v2['validacion']['videos']}, "
          f"{v2['validacion']['fuego']} con fuego); el modelo final se entrena con los dos"],
         ["", "se evalua con", f"prueba ({o['fuego_ia'] + o['sin_fuego']} videos, {o['fuego_ia']} con fuego) y figlib",
          f"prueba anterior sin fuga ({pa['videos']} videos, {pa['fuego']} con fuego) y prueba nueva ({pn['videos']} videos, {pn['fuego']} con fuego)"]],
        [["7. calibracion", "se ajusta con", f"calibracion: {c5['calibracion']['umbral']} videos sin fuego o controlados",
          f"calibracion: {n['calibracion']} videos (sin {'; '.join(n['fuera_calibracion'])})"],
         ["", "se evalua con", "prueba y figlib", "prueba anterior sin fuga y prueba nueva"]],
        [["referencias (fila nueva)", "se entrena con",
          f"gradient boosting, regresion logistica y clase mayoritaria: entrenamiento ({c5['entrenamiento']['videos']}); regla: umbrales elegidos en validacion "
          f"({c5['validacion']['videos']}); alerta con los {c5['calibracion']['umbral']} de calibracion",
          f"las cuatro con entrenamiento + validacion v2 ({v2['entrenamiento']['videos'] + v2['validacion']['videos']} videos); alerta con los "
          f"{n['calibracion']} de calibracion"],
         ["", "se evalua con", f"prueba ({o['fuego_ia'] + o['sin_fuego']} videos)", "prueba anterior sin fuga y prueba nueva"]]]
    notas = ["original = cuadro 4.3 del borrador pdf de la raiz (anterior al cap. 5); los numeros de videos del original salen de "
             "resultados/particion/particion.csv. el texto actual de la tesis esta en overleaf: confirmarlo alli.",
             "en resultados/v2 no hay evaluacion en figlib: figlib solo se evaluo con los modelos del cap. 5, por eso no aparece en hoy.",
             "la fila de referencias es nueva en el cuadro; el .tex nuevo la trae como ultima fila (se puede quitar)."]
    return "cuadro 4.3: datos de entrenamiento y de evaluacion de cada etapa, original contra hoy", ["etapa", "que", "original (cap. 5)", "hoy (fase 3)"], \
        expandir(grupos, [18, 15, 40, 40]), notas


def tabla_5_4(d):
    o, h, n = d["original"], d["hoy"], d["n"]
    metricas = [("f1 macro", lambda r: r["f1"][0]), ("kappa lineal", lambda r: r["kappa"][0]), ("map tiou 0.5", lambda r: r["map"]["0.5"][0])]
    grupos = []
    for m in ORDEN:
        grupos.append([[NOMBRE[m] if i == 0 else "", nombre, n3(f(o[m][REFERENCIA])), n3(f(h["anterior_limpia"][m][REFERENCIA])),
                        n3(f(h["nueva"][m][REFERENCIA]))] for i, (nombre, f) in enumerate(metricas)])
    oo, pa, pn, hl = n["original"], n["anterior"], n["nueva"], d["holm"]
    notas = ["una sola referencia: las etiquetas de la ia.",
             f"original = cuadro 5.4 actual (cap. 5, e9_nivel.tex, filas de la ia): prueba anterior completa, {oo['fuego_ia'] + oo['sin_fuego']} videos "
             f"({oo['fuego_ia']} con fuego, {oo['sin_fuego']} sin fuego), incluidos los {n['excluidos']} con fuga.",
             f"sin fuga = prueba anterior sin fuga: {pa['videos']} videos ({pa['fuego']} con fuego, {pa['sin_fuego']} sin fuego). nueva = prueba nueva: "
             f"{pn['videos']} videos ({pn['fuego']} con fuego, {pn['sin_fuego']} sin fuego).",
             "cfc, gru, lstm y mamba: media de 5 semillas (hoy: resultados/v2/prueba/metricas.json). referencias: una corrida (hoy: entrenadas con "
             "entrenamiento + validacion v2, resultados/v2/tesis/referencias_v2.json).",
             f"fase 3 contra cap. 5, pareado en la prueba sin fuga: {hl['significativas']} de {hl['comparaciones']} diferencias significativas con holm "
             f"(familia de la ia: {', '.join(hl['metricas'])} de los 4 modelos; alfa {hl['alfa']:g}; resultados/v2/tesis/holm_ia.json).",
             "original y sin fuga no son los mismos videos; la comparacion pareada en los mismos videos esta en resultados/v2/tablas_antes_despues.py.",
             "ic 95 % y desviaciones: en los .tex de resultados/v2/tesis/."]
    return "cuadro 5.4: nivel por segundo (referencia de la ia), original contra hoy", ["modelo", "metrica", "original", "sin fuga", "nueva"], \
        expandir(grupos), notas


def tabla_5_5(d):
    o, h = d["original"], d["hoy"]
    al = lambda r: r["alerta"]["0.1"]
    metricas = [("falsas alarmas sin fuego", lambda r: al(r)["fpr_sin_fuego"][0], pc),
                ("falsas alarmas en controlados", lambda r: al(r)["fpr_controlado"][0], pc),
                ("ewt (s)", lambda r: al(r)["ewt_mediana"][0], n1s),
                ("error mediano de tau (s)", lambda r: primero((r.get("tau") or {}).get("mediana_s")), n1),
                ("ece", lambda r: primero(r.get("ece")), n3)]
    grupos = []
    for m in ORDEN:
        if m == "clase mayoritaria":
            continue
        grupos.append([[NOMBRE[m] if i == 0 else "", nombre, fm(f(o[m][REFERENCIA])), fm(f(h["anterior_limpia"][m][REFERENCIA])), fm(f(h["nueva"][m][REFERENCIA]))]
                       for i, (nombre, f, fm) in enumerate(metricas)])
    g = lambda r, k: r["gru"][REFERENCIA]["alerta"]["0.1"][k]
    notas = ["una sola referencia: las etiquetas de la ia. alerta con alfa 0.1. falsas alarmas = porcentaje de videos con alguna alerta.",
             f"videos controlados: original {g(o, 'n_controlado')}; sin fuga {g(h['anterior_limpia'], 'n_controlado')}; nueva {g(h['nueva'], 'n_controlado')}. "
             f"videos que llegan a incontrolado: original {g(o, 'n_cambio')}; sin fuga {g(h['anterior_limpia'], 'n_cambio')}; nueva {g(h['nueva'], 'n_cambio')}.",
             "ewt = instante del cambio a incontrolado menos instante de la primera alerta (positivo = antes del cambio); mediana por corrida y media de las semillas. "
             f"en la prueba nueva solo {g(h['nueva'], 'n_cambio')} video llega a incontrolado: su ewt y su error de tau salen de ese video.",
             sin_ewt(d),
             "error mediano de tau = mediana del error absoluto del tiempo al peligro. el cuadro 5.5 original mostraba el mae; el valor original de la mediana es el "
             "del cuadro b8 del cap. 5 (b8_tiempo_peligro_5s.tex). las referencias no estiman tau.",
             "la regla no da probabilidades (sin ece). la clase mayoritaria no alerta y no va en el cuadro."]
    return "cuadro 5.5: alerta, tiempo al peligro y confiabilidad (referencia de la ia), original contra hoy", ["modelo", "metrica", "original", "sin fuga", "nueva"], \
        expandir(grupos), notas


def sin_ewt(d):
    faltan = []
    for esc in ESCENARIOS:
        for m, por_ref in d["ewt"][esc].items():
            for c, valores in por_ref.items():
                k = sum(x is not None for x in valores)
                if k < len(valores):
                    faltan.append(f"{NOMBRE[m]} {k} de {len(valores)} ({TITULO[esc]})")
    if not faltan:
        return "todas las corridas alertan en algun video que llega a incontrolado, asi que todas entran en la media del ewt."
    return ("el ewt promedia solo las corridas que alertan en algun video que llega a incontrolado (sin esa alerta no hay ewt): " + ", ".join(faltan)
            + ". las demas corridas tienen ewt.")


def tabla_figura(d):
    o, h = d["original"], d["hoy"]
    grupos = [[[NOMBRE[m] if i == 0 else "", f"tiou {u}", n3(o[m]["ia"]["map"][u][0]), n3(h["anterior_limpia"][m]["ia"]["map"][u][0]),
                n3(h["nueva"][m]["ia"]["map"][u][0])] for i, u in enumerate(TIOU)] for m in ORDEN]
    notas = ["figura 5.1 = map de segmentos contra el umbral de tiou, con las etiquetas del sistema (ia), en un panel (figuras_tesis_cap5.py).",
             "original = la figura actual (cap. 5, prueba anterior completa); sin fuga y nueva = las dos figuras nuevas. cfc, gru, lstm y mamba: media de 5 semillas "
             "(en la figura, con barras de +- 1 desviacion); referencias: una corrida."]
    return "figura 5.1: map por tiou (referencia de la ia), original contra hoy", ["modelo", "tiou", "original", "sin fuga", "nueva"], expandir(grupos), notas


def consola(d, cual):
    tablas = {1: tabla_4_3, 2: tabla_5_4, 3: tabla_5_5, 4: tabla_figura}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in ([cual] if cual else sorted(tablas)):
            imprimir(*tablas[i](d))
    return buf.getvalue()


def resumen_md(d, archivos, texto):
    ref, ctl, n = d["ref"], d["ctl"], d["n"]
    c, e, r = ctl["controles"], ref["entrenamiento"], ref["regla"]
    u = r["umbrales"]
    L = ["# fase 3: versiones nuevas de los cuadros 4.3, 5.4 y 5.5 y de la figura 5.1", "",
         f"fecha: {time.strftime('%Y-%m-%d')}. generado con `python resultados/v2/cuadros_tesis_v2.py todo` (por partes: `control`, `referencias` y `tablas`; "
         "`consola --tabla N` solo imprime la tabla N).", "",
         "## numeracion supuesta", "",
         "- cuadro 4.3 = datos de entrenamiento y de evaluacion de cada etapa del pipeline (borrador pdf de la raiz).",
         "- cuadro 5.4 = `resultados/tablas_tesis/e9_nivel.tex`; cuadro 5.5 = `resultados/tablas_tesis/e9_alerta.tex`; figura 5.1 = `map_tiou` de "
         "`figuras_tesis_cap5.py` (un panel, etiquetas del sistema).",
         "- la numeracion actual solo esta en overleaf: confirmarla alli.", "",
         "## archivos", ""]
    L += [f"- `{x.replace(os.sep, '/')}`" for x in archivos]
    L += ["", "## de donde sale cada numero", "",
          "- cfc, gru, lstm y mamba (5 semillas): `resultados/v2/prueba/metricas.json` del paso 6; no se volvio a evaluar ningun modelo temporal.",
          "- gradient boosting, regresion logistica, regla y clase mayoritaria: `resultados/v2/tesis/referencias_v2.json`, entrenadas con entrenamiento + validacion "
          "v2 y evaluadas una sola vez en las dos pruebas (procedimiento escrito antes: `resultados/v2/tesis/procedimiento_referencias.md`).",
          "- original: el cap. 5 recalculado en la prueba anterior completa (`resultados/v2/tesis/control_cap5.json`), identico a las tablas actuales.",
          "- mismo formato del cap. 5: los .tex se arman con las mismas funciones que regeneran byte a byte `e9_nivel.tex`, `e9_alerta.tex` y "
          "`b8_tiempo_peligro_5s.tex`. los .tex llevan tildes y mayusculas como los del cap. 5 porque van a la tesis.",
          "- una sola referencia en todos los cuadros y en la figura: las etiquetas de la ia (regla de la tesis desde el 2026-12-06); los .tex nuevos no llevan "
          "columna de referencia y la columna original de la consola muestra las filas de la ia del cuadro actual.",
          "- los controles del cap. 5 (`control_cap5.json`) regeneran las tablas actuales con sus dos referencias solo para comprobar el codigo; no son cuadros nuevos.",
          "- cuadro 5.5: la columna del tiempo al peligro es el error absoluto mediano (pedido), no el mae del cuadro original.", "",
          "## comparacion pareada fase 3 contra cap. 5 con holm (familia de la ia)", "",
          f"- {d['holm']['familia']}; {d['holm']['comparaciones']} comparaciones ({', '.join(d['holm']['metricas'])} de los 4 modelos); alfa {d['holm']['alfa']:g}; "
          f"{d['holm']['metodo']}. archivo: `{RUTA_HOLM.replace(os.sep, '/')}`.",
          f"- control: la misma funcion sobre las {d['holm']['control']['comparaciones']} comparaciones guardadas en `metricas.json` reproduce sus p_holm "
          f"(diferencia maxima {d['holm']['control']['dif_max']:.2e}).",
          f"- significativas tras holm: {d['holm']['significativas']} de {d['holm']['comparaciones']}.", "",
          "| modelo | metrica | cap. 5 | fase 3 | diferencia [ic 95 %] | p | p de holm (ia) | significativa |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {x['modelo']} | {x['metrica']} | {x['cap5']:.3f} | {x['fase3']:.3f} | {x['diferencia']:+.3f} [{x['ic_diferencia'][0]:+.3f}, {x['ic_diferencia'][1]:+.3f}] | "
          f"{x['p']:.4f} | {x['p_holm']:.4f} | {'si' if x['significativa_holm'] else 'no'} |" for x in d["holm"]["pruebas"]]
    L += ["",
          "## referencias con la particion v2", "",
          f"- entrenamiento de gradient boosting y regresion logistica: {e['segundos']} segundos de {e['videos']} videos ({e['videos_sin_fuego']} sin fuego); "
          f"segundos por nivel (controlado, incipiente, incontrolado): {e['segundos_por_nivel']}; {e['columnas']} columnas; avisos al entrenar: "
          + "; ".join(f"{k} {', '.join(v) if v else 'ninguno'}" for k, v in e["avisos"].items()) + ".",
          "- umbral de alerta (alfa 0.1 / 0.05, " + f"{ref['calibracion']['videos']} videos de calibracion): "
          + "; ".join(f"{m} {ref['modelos'][m]['umbral_alerta']['0.1']:.4f} / {ref['modelos'][m]['umbral_alerta']['0.05']:.4f}" for m in SIN_TIEMPO)
          + f"; regla {r['umbral_alerta']['0.1']:.4f} / {r['umbral_alerta']['0.05']:.4f}.",
          f"- regla: umbrales de fuego {u['fuego_incipiente']:.4f} / {u['fuego_incontrolado']:.4f} y de humo {u['humo_incipiente']:.4f} / {u['humo_incontrolado']:.4f} "
          f"(fraccion del fotograma), elegidos con {r['busqueda']['videos_con_serie']} videos de fuego de entrenamiento + validacion ({r['busqueda']['combinaciones']} "
          f"combinaciones); f1 macro por segundo en esos videos {r['busqueda']['mejor']['f1_final']:.3f}.",
          f"- clase mayoritaria: nivel {ref['clase_mayoritaria']['nivel']} (segundos por nivel {ref['clase_mayoritaria']['segundos_por_nivel']}).",
          f"- modelos guardados en `{os.path.join(TRABAJO, 'referencias').replace(os.sep, '/')}` y salidas de la regla en `{r['salidas']}` (no se versionan).", "",
          "## controles", "",
          f"- cap. 5 en la prueba anterior completa contra `bloque2.json`: {c['bloque2']['corridas']} corridas, {c['bloque2']['valores']} valores, diferencia maxima "
          f"{c['bloque2']['dif_max']:.2e}.",
          "- tablas del cap. 5 regeneradas con el codigo de este script, iguales byte a byte: " + ", ".join(f"`{k}` {'si' if x else 'no'}" for k, x in c["tex_cap5"].items()) + ".",
          f"- cap. 5 en la prueba anterior sin fuga contra `metricas_prueba_limpia.json` (las 8 filas, con ic): {c['prueba_limpia']['valores']} valores, diferencia "
          f"maxima {c['prueba_limpia']['dif_max']:.2e}.",
          "- gradient boosting y regresion logistica reentrenados con este codigo y los datos del cap. 5 contra los modelos guardados: "
          + "; ".join(f"{k}: probabilidades {x['proba_dif_max']:.2e}, umbral {x['umbral_dif_max']:.2e}" for k, x in c["sin_tiempo"]["modelos"].items()) + ".",
          f"- regla con este codigo y los datos del cap. 5: salidas {'iguales' if c['regla']['salidas_iguales'] else 'distintas'}, umbrales "
          f"{c['regla']['umbrales_dif_max']:.2e}, f1 en validacion {c['regla']['f1_final_dif']:.2e}, umbral de alerta {c['regla']['umbral_alerta_dif_max']:.2e}.",
          f"- clase mayoritaria del cap. 5 reproducida: {'si' if c['mayoritaria']['igual'] else 'no'}.",
          "- escenarios de las pruebas: las 5 semillas de la gru reproducen `metricas.json` del paso 6: "
          + "; ".join(f"{TITULO[esc]} {ref['control_escenarios'][esc]['valores']} valores, diferencia maxima {ref['control_escenarios'][esc]['dif_max']:.2e}"
                      for esc in ESCENARIOS) + ".", "",
          "## control de las referencias: resultados propios y kappa de la clase mayoritaria", ""]
    L += [f"- {x}." for x in d["control_referencias"]]
    L += ["",
          "## original contra hoy (lo mismo que sale en consola)", "", "```text", texto.strip("\n"), "```", ""]
    return "\n".join(L)


def modo_tablas(a):
    revisar_memoria("tablas y figuras", a.min_libre_gb)
    d = cargar_todo()
    archivos = [tex_cuadro_4_3(os.path.join(SALIDA, "cuadro_4_3.tex"), d["n"])]
    for esc in ESCENARIOS:
        archivos.append(tex_nivel(os.path.join(SALIDA, f"cuadro_5_4_{SUFIJO[esc]}.tex"), d["hoy"][esc], d["claves"][esc]))
        archivos.append(tex_alerta(os.path.join(SALIDA, f"cuadro_5_5_{SUFIJO[esc]}.tex"), d["hoy"][esc], d["claves"][esc], "mediana_s"))
    for esc in ESCENARIOS:
        archivos += figura(d["corridas"][esc], f"figura_5_1_{SUFIJO[esc]}")
    escribir_json(RUTA_HOLM, d["holm"])
    texto = consola(d, 0)
    escribir_texto(RUTA_CONSOLA, texto)
    archivos += [RUTA_HOLM, RUTA_CONSOLA, RUTA_RESUMEN, RUTA_REFERENCIAS, RUTA_PROCEDIMIENTO, RUTA_CONTROL]
    escribir_texto(RUTA_RESUMEN, resumen_md(d, archivos, texto))
    print("control de las referencias:")
    for x in d["control_referencias"]:
        print(f"  {x}")
    print("archivos:")
    for x in archivos:
        print(f"  {x}")
    print(texto, end="", flush=True)


def modo_consola(a):
    print(consola(cargar_todo(), a.tabla), end="", flush=True)


def modo_todo(a):
    if not (os.path.exists(RUTA_CONTROL) and leer_json(RUTA_CONTROL).get("ok")):
        modo_control(a)
    if not os.path.exists(RUTA_REFERENCIAS):
        modo_referencias(a)
    modo_tablas(a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["control", "referencias", "tablas", "consola", "todo"])
    p.add_argument("--tabla", type=int, choices=[0, 1, 2, 3, 4], default=0)
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    a = p.parse_args()
    {"control": modo_control, "referencias": modo_referencias, "tablas": modo_tablas, "consola": modo_consola, "todo": modo_todo}[a.modo](a)


if __name__ == "__main__":
    main()
