import os
import re
import sys
import csv
import json
import time
import hashlib
import argparse
import subprocess
from collections import defaultdict

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(RAIZ)

import numpy as np

PARTICION = os.path.join("resultados", "v2", "particion", "particion.csv")
METAS = os.path.join("resultados", "v2", "particion", "metas.csv")
PARTICION_CAP5 = os.path.join("resultados", "particion", "particion.csv")
METAS_CAP5 = os.path.join("resultados", "particion", "metas.csv")
CONFIG_CAP5 = os.path.join("resultados", "configuracion_final.json")
ESCENA = os.path.join("datos_ampliacion", "escena_v2")
NORM_X = os.path.join("resultados", "v2", "escena", "normalizacion.json")
NORM_C = os.path.join("resultados", "v2", "escena", "normalizacion_contexto.json")
NORM_CAP5 = (os.path.join("resultados", "escena_v2", "normalizacion.json"), os.path.join("resultados", "escena_v2", "normalizacion_contexto.json"))
ESCENA_CAP5 = os.path.join("runs_fuego", "escena_v2")
PESOS = os.path.join("datos_ampliacion", "v2", "final", "corridas")
FINAL = os.path.join("resultados", "v2", "final")
DECLARACION = os.path.join(FINAL, "metricas_declaradas.md")
UMBRALES = os.path.join(FINAL, "umbrales.json")
SALIDA = os.path.join("resultados", "v2", "prueba")
TRABAJO = os.path.join("datos_ampliacion", "v2", "prueba")
MEMORIA = os.path.join(SALIDA, "memoria.jsonl")
EXCLUIDOS = os.path.join("resultados", "fuga", "prueba_excluidos.csv")
LIMPIA_CAP5 = os.path.join("resultados", "fuga", "metricas_prueba_limpia.json")
BLOQUE2 = os.path.join("resultados", "cap5", "bloque2.json")
MODELOS = ["gru", "lstm", "cfc", "mamba"]
SEMILLAS = [42, 43, 44, 45, 46]
PRUEBAS = ["prueba", "prueba_nueva"]
ALFAS = ["0.1", "0.05"]
TIOU = ["0.3", "0.5", "0.7"]
METRICAS_PAREADAS = ["f1", "kappa", "f1_binario", "f1_propagacion"]
NOMBRE_METRICA = {"f1": "f1 macro", "kappa": "kappa lineal", "f1_binario": "f1 binario", "f1_propagacion": "f1 de propagacion"}
REF = {"ia": "ia", "humano": "humana"}
TITULO = {"anterior_limpia": "prueba anterior limpia", "nueva": "prueba nueva"}
TITULO_ENSAYO = {"anterior_limpia": "calibracion (en lugar de la prueba anterior)", "nueva": "calibracion (en lugar de la prueba nueva)"}
TOL = 1e-9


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


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def nombres_corridas():
    return [f"{m}_s{s}" for m in MODELOS for s in SEMILLAS]


def declarados():
    if not os.path.exists(DECLARACION):
        raise SystemExit("falta resultados/v2/final/metricas_declaradas.md")
    texto = open(DECLARACION, encoding="utf-8").read()
    pares = dict(re.findall(r"\|\s*((?:gru|lstm|cfc|mamba)_s\d+)\s*\|\s*`?([0-9a-f]{64})`?\s*\|", texto))
    faltan = [n for n in nombres_corridas() if n not in pares]
    umbral = re.search(r"umbrales\.json`?[^\n]*?`([0-9a-f]{64})`", texto)
    if faltan or umbral is None:
        raise SystemExit("la declaracion no tiene los 20 sha256 de los pesos o el de umbrales.json")
    return pares, umbral.group(1)


def declaracion_confirmada():
    ruta = DECLARACION.replace(os.sep, "/")
    if not os.path.exists(DECLARACION):
        raise SystemExit("falta resultados/v2/final/metricas_declaradas.md")
    log = subprocess.run(["git", "log", "-1", "--format=%H %cI", "--", ruta], capture_output=True, text=True)
    estado = subprocess.run(["git", "status", "--porcelain", "--", ruta], capture_output=True, text=True)
    if log.returncode != 0 or not log.stdout.strip():
        raise SystemExit("la declaracion no esta en ningun commit; haz el commit antes de procesar las pruebas")
    if estado.returncode != 0 or estado.stdout.strip():
        raise SystemExit("la declaracion tiene cambios sin commit; no se procesan las pruebas")
    h, fecha = log.stdout.strip().split(" ", 1)
    return {"commit": h, "fecha_commit": fecha}


def revisar_pesos():
    pares, sha_umbral = declarados()
    malos = [n for n in nombres_corridas() if sha256(os.path.join(PESOS, n, "final.pt")) != pares[n]]
    if malos:
        raise SystemExit(f"los pesos no coinciden con la declaracion: {', '.join(malos)}")
    if sha256(UMBRALES) != sha_umbral:
        raise SystemExit("umbrales.json no coincide con la declaracion")
    return {"pesos_iguales": len(nombres_corridas()), "umbrales_iguales": True}


def crudo_prueba(conjunto, particion, a, con_humano):
    from escena_v2 import vectores_carpeta
    from secuencias import metas_muestras, RIESGO, REF_HUMANO
    videos = sorted(v for v, r in particion.items() if r["conjunto"] == conjunto)
    dentro = set(videos)
    principal, humano = {}, {}
    for m in leer_csv(METAS):
        if m["archivo"] not in dentro:
            continue
        if m["fuente"] in ("ia", "dataset"):
            if m["archivo"] in principal:
                raise SystemExit(f"meta principal repetida: {m['archivo']}")
            principal[m["archivo"]] = m
        elif m["fuente"] == "humano":
            if m["archivo"] in humano:
                raise SystemExit(f"meta humana repetida: {m['archivo']}")
            humano[m["archivo"]] = m
    sin_meta = [v for v in videos if v not in principal]
    if sin_meta:
        raise SystemExit(f"{len(sin_meta)} videos de {conjunto} sin meta principal")
    por_carpeta = defaultdict(set)
    for v in videos:
        por_carpeta[particion[v]["carpeta_descriptores"].replace("/", os.sep)].add(v)
    vectores, inicios = {}, defaultdict(lambda: [0.0])
    for carpeta, vs in sorted(por_carpeta.items()):
        print(f"{conjunto}: vector de escena de {len(vs)} videos de {carpeta}...", flush=True)
        for r in leer_csv(os.path.join(carpeta, "cortes.csv")):
            if r["archivo"] in vs:
                inicios[r["archivo"]].append(float(r["t_corte"]))
        vectores.update(vectores_carpeta(carpeta, vs, a.edad_min, a.min_larga, "_alta"))
    faltan = [v for v in videos if v not in vectores]
    if faltan:
        raise SystemExit(f"faltan {len(faltan)} videos de {conjunto} en las carpetas de descriptores")
    e, cortas = defaultdict(list), 0
    for v in videos:
        d = vectores[v]
        t, tramo = d["t"], d["tramo"]
        ini = sorted(inicios[v])
        ini[0] = min(ini[0], float(t[0])) if len(t) else ini[0]
        nivel, mascara, tau, tau_m = metas_muestras(principal[v], t, tramo, ini)
        ref = "ninguna"
        if con_humano:
            if principal[v]["nivel_inicial"] == "sin_fuego":
                mh, ref = principal[v], "clase"
            else:
                mh = humano.get(v)
                ref = "ninguna" if mh is None else "descartado" if mh["descartar"] == "1" else mh["valida"]
            nh, mk, th, tm = metas_muestras(mh, t, tramo, ini)
        for j in np.unique(tramo):
            sel = np.flatnonzero(tramo == j)
            if len(sel) < a.min_fotogramas:
                cortas += 1
                continue
            e["x"].append(d["x"][sel])
            e["c"].append(d["c"][sel])
            e["dt"].append(d["dt"][sel].astype(np.float32))
            e["t"].append(t[sel].astype(np.float32))
            e["nivel"].append(nivel[sel])
            e["riesgo"].append(np.array(RIESGO, np.float32)[nivel[sel]])
            e["mascara"].append(mascara[sel])
            e["tau"].append(tau[sel])
            e["tau_mascara"].append(tau_m[sel])
            e["con_larga"].append(d["con_larga"][sel])
            e["sin_tray"].append(d["x"][sel, 33] > 0)
            if con_humano:
                e["nivel_humano"].append(nh[sel])
                e["riesgo_humano"].append(np.array(RIESGO, np.float32)[nh[sel]])
                e["mascara_humano"].append(mk[sel])
                e["tau_humano"].append(th[sel])
                e["tau_mascara_humano"].append(tm[sel])
            e["largo"].append(len(sel))
            e["archivo"].append(v)
            e["tramo"].append(int(j))
            e["ref"].append(REF_HUMANO[ref])
    return e, {"videos": len(videos), "tramos_cortos": cortas}


def guardar_npz(e, ruta, norm_x, norm_c, con_humano, a):
    from secuencias import ventanas_de
    from vector_escena import COLUMNAS, CONTEXTO
    largos = np.array(e["largo"], np.int64)
    datos = {"x": norm_x.transformar(np.concatenate(e["x"])).astype(np.float32),
             "c": norm_c.transformar(np.concatenate(e["c"])).astype(np.float32)}
    claves = ["dt", "t", "nivel", "riesgo", "mascara", "tau", "tau_mascara", "con_larga", "sin_tray"]
    if con_humano:
        claves += ["nivel_humano", "riesgo_humano", "mascara_humano", "tau_humano", "tau_mascara_humano"]
    for k in claves:
        datos[k] = np.concatenate(e[k])
    datos["seq_inicio"] = np.concatenate([[0], np.cumsum(largos)]).astype(np.int64)
    datos["seq_archivo"] = np.array(e["archivo"], dtype=str)
    datos["seq_tramo"] = np.array(e["tramo"], np.int32)
    datos["seq_ref_humano"] = np.array(e["ref"], np.int8)
    vent = [(n, i, j) for n, largo in enumerate(largos) for i, j in ventanas_de(int(largo), a.ventana, a.paso_ventana)]
    datos["ventanas"] = np.array(vent, np.int64).reshape(-1, 3)
    datos["columnas_x"] = np.array(COLUMNAS, dtype=str)
    datos["columnas_c"] = np.array(CONTEXTO, dtype=str)
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **datos)
    os.replace(tmp, ruta)
    m = datos["mascara"]
    return {"videos": len(set(e["archivo"])), "secuencias": len(largos), "fotogramas": int(largos.sum()), "tramo_util": int(m.sum()),
            "niveles": [int((m & (datos["nivel"] == k)).sum()) for k in range(3)], "sin_trayectoria": int(datos["sin_tray"].sum()),
            "con_tau": int((datos["tau_mascara"] == 1).sum()), "ventanas": len(vent)}


def comparar_npz(ruta_a, ruta_b):
    x, y = np.load(ruta_a), np.load(ruta_b)
    claves = sorted(x.files)
    return {"mismas_claves": claves == sorted(y.files), "claves_distintas": [k for k in claves if k in y.files and not np.array_equal(x[k], y[k])]}


def modo_vectores(a):
    from normalizacion import Normalizador
    from comun import revisar_memoria
    decl = declaracion_confirmada()
    revisar_pesos()
    revisar_memoria("vectores de las pruebas", a.min_libre_gb, MEMORIA)
    inicio = time.time()
    particion = {r["archivo"]: r for r in leer_csv(PARTICION)}
    resumen = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "declaracion": decl, "conjuntos": {}}
    crudo, info = crudo_prueba("prueba", particion, a, True)
    control = os.path.join(TRABAJO, "control_prueba_cap5.npz")
    guardar_npz(crudo, control, Normalizador.cargar(NORM_CAP5[0]), Normalizador.cargar(NORM_CAP5[1]), True, a)
    c1 = comparar_npz(control, os.path.join(ESCENA_CAP5, "prueba.npz"))
    resumen["control_cap5"] = dict(c1, igual=c1["mismas_claves"] and not c1["claves_distintas"])
    print(f"control: prueba anterior con la normalizacion del cap. 5 contra runs_fuego/escena_v2/prueba.npz: "
          f"{'igual' if resumen['control_cap5']['igual'] else 'distinto ' + str(c1)}", flush=True)
    if not resumen["control_cap5"]["igual"]:
        escribir_json(os.path.join(SALIDA, "vectores.json"), resumen)
        raise SystemExit("los vectores de la prueba anterior no reproducen los del cap. 5; no se sigue")
    os.remove(control)
    norm_x, norm_c = Normalizador.cargar(NORM_X), Normalizador.cargar(NORM_C)
    resumen["conjuntos"]["prueba"] = dict(info, **guardar_npz(crudo, os.path.join(ESCENA, "prueba.npz"), norm_x, norm_c, True, a))
    del crudo
    c2 = comparar_npz(os.path.join(ESCENA, "prueba.npz"), os.path.join(ESCENA_CAP5, "prueba.npz"))
    resumen["prueba_v2_contra_cap5"] = dict(c2, solo_x_y_c=c2["mismas_claves"] and set(c2["claves_distintas"]) <= {"x", "c"})
    if not resumen["prueba_v2_contra_cap5"]["solo_x_y_c"]:
        escribir_json(os.path.join(SALIDA, "vectores.json"), resumen)
        raise SystemExit("la prueba anterior con la normalizacion del paso 4 cambia algo mas que x y c")
    crudo, info = crudo_prueba("prueba_nueva", particion, a, False)
    resumen["conjuntos"]["prueba_nueva"] = dict(info, **guardar_npz(crudo, os.path.join(ESCENA, "prueba_nueva.npz"), norm_x, norm_c, False, a))
    resumen["normalizacion"] = {"x": NORM_X, "c": NORM_C}
    resumen["sha256"] = {c: sha256(os.path.join(ESCENA, f"{c}.npz")) for c in PRUEBAS}
    resumen["segundos"] = time.time() - inicio
    escribir_json(os.path.join(SALIDA, "vectores.json"), resumen)
    for c, x in resumen["conjuntos"].items():
        print(f"{c}: {x['videos']} videos | {x['secuencias']} secuencias | {x['fotogramas']} fotogramas | tramos cortos {x['tramos_cortos']}", flush=True)
    print(f"vectores listos en {ESCENA} | {resumen['segundos'] / 60:.1f} min", flush=True)


def cargar_conjunto(ruta):
    from entrenar_escena import cargar
    from variantes_cap5 import preparar
    from normalizacion import Normalizador
    datos, info = cargar(ruta, "cuda")
    return preparar(datos, "completo", Normalizador.cargar(NORM_C)), info


def inferir_con(modelo, tipo, datos, info):
    import torch
    from evaluar_prueba import inferir
    with torch.no_grad():
        p1, p2, riesgo, tau = inferir(modelo, datos, info, 1.0, 4 if tipo == "mamba" else 64)
    return {"t": info["t"], "archivo": np.repeat(info["archivo"], np.diff(info["inicio"])), "p1": p1, "p2": p2, "riesgo": riesgo, "tau": tau}


def cargar_red(nombre):
    from modelos_cap5 import cargar_modelo
    modelo, e = cargar_modelo(os.path.join(PESOS, nombre, "final.pt"), "cuda")
    if e.get("variante") != "completo":
        raise SystemExit(f"{nombre} no es la variante completa")
    return modelo, e["tipo"]


def modo_inferir(a):
    import torch
    from comun import revisar_memoria
    if not torch.cuda.is_available():
        raise SystemExit("no hay cuda")
    decl = declaracion_confirmada()
    revisar_pesos()
    for c in PRUEBAS:
        if not os.path.exists(os.path.join(ESCENA, f"{c}.npz")):
            raise SystemExit(f"falta {c}.npz; corre primero el modo vectores")
    vec = leer_json(os.path.join(SALIDA, "vectores.json"))
    if any(sha256(os.path.join(ESCENA, f"{c}.npz")) != vec["sha256"][c] for c in PRUEBAS):
        raise SystemExit("los vectores de las pruebas no coinciden con vectores.json")
    registro = os.path.join(SALIDA, "inferencia.json")
    hecho = leer_json(registro) if os.path.exists(registro) else {"declaracion": decl, "corridas": {}}
    cargados = {}
    for n in nombres_corridas():
        carpeta = os.path.join(PESOS, n)
        pendientes = [c for c in PRUEBAS if not os.path.exists(os.path.join(carpeta, f"salidas_{c}.npz"))]
        if not pendientes:
            print(f"{n}: ya hecho", flush=True)
            continue
        revisar_memoria(f"inferencia {n}", a.min_libre_gb, MEMORIA)
        modelo, tipo = cargar_red(n)
        for c in pendientes:
            if c not in cargados:
                cargados[c] = cargar_conjunto(os.path.join(ESCENA, f"{c}.npz"))
            t0 = time.time()
            d = inferir_con(modelo, tipo, *cargados[c])
            tmp = os.path.join(carpeta, f"salidas_{c}.tmp.npz")
            np.savez_compressed(tmp, **d)
            os.replace(tmp, os.path.join(carpeta, f"salidas_{c}.npz"))
            hecho["corridas"].setdefault(n, {})[c] = {"fotogramas": int(len(d["t"])), "s": time.time() - t0, "dispositivo": "cuda"}
            print(f"{n} | {c}: {len(d['t'])} fotogramas | {time.time() - t0:.1f} s", flush=True)
        del modelo
        torch.cuda.empty_cache()
        escribir_json(registro, hecho)
    print("inferencia completa en las dos pruebas", flush=True)


def tau_ref_de(ruta, claves, humano_como_ia=False):
    d = np.load(ruta)
    archivo = np.repeat(d["seq_archivo"], np.diff(d["seq_inicio"]))
    salida = {"ia": (d["tau"], d["tau_mascara"], archivo)}
    if "humano" in claves:
        salida["humano"] = salida["ia"] if humano_como_ia else (d["tau_humano"], d["tau_mascara_humano"], archivo)
    return salida, d["t"], archivo


def recortar(refs, fuera, claves):
    return {c: dict(refs[c], nivel=[v for v in refs[c]["nivel"] if v not in fuera], completa=[v for v in refs[c]["completa"] if v not in fuera])
            for c in claves}


def escenario(nombre, conjunto, particion, metas, npz, claves, fuera=(), humano_como_ia=False):
    from analisis_prueba import referencias
    refs, sin_fuego = referencias(conjunto, particion, metas)
    fuera = set(fuera)
    tau_ref, t, archivo = tau_ref_de(npz, claves, humano_como_ia)
    return {"nombre": nombre, "conjunto": conjunto, "refs": recortar(refs, fuera, claves), "sin_fuego": [v for v in sin_fuego if v not in fuera],
            "tau_ref": tau_ref, "t": t, "archivo": archivo, "cache": {}}


def salidas_v2(nombre, conjunto, e):
    z = np.load(os.path.join(PESOS, nombre, f"salidas_{conjunto}.npz"))
    d = {k: z[k] for k in ("t", "archivo", "p1", "p2", "riesgo", "tau")}
    if not (np.array_equal(d["t"], e["t"]) and np.array_equal(d["archivo"], e["archivo"])):
        raise SystemExit(f"las salidas de {nombre} en {conjunto} no estan alineadas con los vectores")
    return d


def ensamble(lista):
    t, archivo = lista[0]["t"], lista[0]["archivo"]
    for d in lista[1:]:
        if not (np.array_equal(d["t"], t) and np.array_equal(d["archivo"], archivo)):
            raise SystemExit("las salidas de las semillas no estan alineadas")
    return {"t": t, "archivo": archivo, "p1": np.mean([d["p1"] for d in lista], 0), "p2": np.mean([d["p2"] for d in lista], 0),
            "riesgo": np.mean([d["riesgo"] for d in lista], 0), "tau": np.expm1(np.mean([np.log1p(d["tau"]) for d in lista], 0))}


def medir_pred(pred, umbral, dec, e):
    from evaluacion_cap5 import decidir, medir
    final, t_alerta = decidir(pred, umbral, dec)
    return medir(pred, final, t_alerta, e["refs"], e["sin_fuego"], e["tau_ref"], True)


def umbrales_v2():
    u = leer_json(UMBRALES)
    for n in nombres_corridas():
        m, s = n.split("_s")
        propio = leer_json(os.path.join(FINAL, "corridas", n, "umbral.json"))["umbral_alerta"]
        if any(abs(propio[k] - u[m]["por_semilla"][s][k]) > 0 for k in ALFAS):
            raise SystemExit(f"el umbral de {n} no coincide con umbrales.json")
    return u


def evaluar_v2(e, dec, umbrales):
    from evaluacion_cap5 import pred_modelo
    res = {}
    for m in MODELOS:
        sal = []
        for s in SEMILLAS:
            n = f"{m}_s{s}"
            d = salidas_v2(n, e["conjunto"], e)
            sal.append(d)
            pred = pred_modelo(e["t"], e["archivo"], d["p1"], d["p2"], d["riesgo"], d["tau"], e["cache"])
            res[n] = medir_pred(pred, umbrales[m]["por_semilla"][str(s)], dec, e)
        ens = ensamble(sal)
        pred = pred_modelo(e["t"], e["archivo"], ens["p1"], ens["p2"], ens["riesgo"], ens["tau"], e["cache"])
        res[f"{m}_ensamble"] = medir_pred(pred, umbrales[m]["ensamble"], dec, e)
        print(f"{e['nombre']}: medido {m} (5 semillas y ensamble)", flush=True)
    return res


def corridas_cap5(config):
    from evaluacion_cap5 import Fuentes, corridas_disponibles
    ns = argparse.Namespace(salidas=os.path.join("runs_fuego", "salidas_congeladas"), pesos=os.path.join("runs_fuego", "cap5"),
                            entrenamientos=os.path.join("resultados", "cap5", "entrenamientos"), regla=os.path.join("runs_fuego", "cap5", "regla"),
                            regla_json=os.path.join("resultados", "cap5", "regla.json"), datos=ESCENA_CAP5)
    lista, _ = corridas_disponibles(ns, config)
    lista = [c for c in lista if c["grupo"] == "base" and c["modelo"] in MODELOS]
    if sorted(c["nombre"] for c in lista) != sorted(nombres_corridas()):
        raise SystemExit("faltan corridas del cap. 5")
    return lista, Fuentes(ns, config)


def a_binaria(conf):
    conf = np.asarray(conf, np.float64)
    b = np.empty(conf.shape[:-2] + (2, 2))
    b[..., 0, 0] = conf[..., 0, 0]
    b[..., 0, 1] = conf[..., 0, 1:].sum(-1)
    b[..., 1, 0] = conf[..., 1:, 0].sum(-1)
    b[..., 1, 1] = conf[..., 1:, 1:].sum((-2, -1))
    return b


def f1_binario(m):
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    den = m.sum(-1) + m.sum(-2)
    f = np.where(den > 0, 2.0 * tp / np.where(den > 0, den, 1.0), 0.0)
    return f.mean(-1), f[..., 1]


def muestras_binarias(confs, pesos):
    macro, prop, p_macro, p_prop = [], [], [], []
    for conf in confs:
        cb = a_binaria(conf)
        fm, fp = f1_binario(np.tensordot(pesos, cb, axes=1))
        macro.append(fm)
        prop.append(fp)
        x, y = f1_binario(cb.sum(0))
        p_macro.append(float(x))
        p_prop.append(float(y))
    return {"f1_binario": (p_macro, np.mean(macro, 0)), "f1_propagacion": (p_prop, np.mean(prop, 0))}


def media(xs):
    v = [x for x in xs if x is not None]
    return (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else None) if v else (None, None)


def resumir(rs, pesos):
    from evaluacion_cap5 import muestras_modelo, ic
    confs = [r["conf_videos"] for r in rs]
    b = muestras_modelo(confs, pesos)
    bb = muestras_binarias(confs, pesos)
    fila = {"corridas": len(rs), "videos": int(len(confs[0])), "segundos_por_clase": np.asarray(rs[0]["conf"]).sum(1).tolist(),
            "f1": media([r["f1"] for r in rs]), "f1_ic": ic(b["f1"][1]), "f1_clase": [media([r["f1_clase"][j] for r in rs]) for j in range(3)],
            "exactitud": media([r["exactitud"] for r in rs]), "kappa": media([r["kappa"] for r in rs]), "kappa_ic": ic(b["kappa"][1]),
            "map": {u: media([r["map"][u]["promedio"] for r in rs]) for u in TIOU},
            "f1_binario": media(bb["f1_binario"][0]), "f1_binario_ic": ic(bb["f1_binario"][1]),
            "f1_propagacion": media(bb["f1_propagacion"][0]), "f1_propagacion_ic": ic(bb["f1_propagacion"][1]),
            "ece": media([r["confiabilidad"]["ece"] for r in rs]), "brier": media([r["confiabilidad"]["brier"] for r in rs]), "alerta": {}}
    for alfa in ALFAS:
        al = [r["alerta"][alfa] for r in rs if alfa in r["alerta"]]
        if al:
            fila["alerta"][alfa] = {k: media([x[k] for x in al]) for k in ("fpr_sin_fuego", "alarmas_sin_fuego", "fpr_controlado", "alarmas_controlado",
                                                                           "propagacion_con_alerta", "ewt_mediana", "antes_del_cambio", "sin_alerta")}
            fila["alerta"][alfa].update({k: al[0][k] for k in ("n_sin_fuego", "n_controlado", "n_cambio")})
    taus = [r.get("tau") for r in rs]
    if all(taus):
        fila["tau"] = {"mae_s": media([x["mae_s"] for x in taus]), "mediana_s": media([x["mediana_s"] for x in taus]), "videos": taus[0]["videos"],
                       "fotogramas": taus[0]["fotogramas"]}
    puntos = {"f1": b["f1"][0], "kappa": b["kappa"][0], "f1_binario": float(np.mean(bb["f1_binario"][0])), "f1_propagacion": float(np.mean(bb["f1_propagacion"][0]))}
    muestras = {"f1": b["f1"][1], "kappa": b["kappa"][1], "f1_binario": bb["f1_binario"][1], "f1_propagacion": bb["f1_propagacion"][1]}
    return fila, puntos, muestras


def filas_de(res):
    grupos = {}
    for m in MODELOS:
        grupos[m] = [f"{m}_s{s}" for s in SEMILLAS]
        if f"{m}_ensamble" in res:
            grupos[f"{m} ensamble"] = [f"{m}_ensamble"]
    return grupos


def resumir_todo(res, refs, pesos):
    filas, puntos, muestras = {}, {}, {}
    for clave in refs:
        filas[clave] = {}
        for fila, nombres in filas_de(res).items():
            filas[clave][fila], puntos[(clave, fila)], muestras[(clave, fila)] = resumir([res[n][clave] for n in nombres], pesos[clave])
    return filas, puntos, muestras


def comparar_cap5(p3, m3, p5, m5, claves):
    from evaluacion_cap5 import ic, p_normal, holm
    pruebas = []
    for m in MODELOS:
        for clave in claves:
            for k in METRICAS_PAREADAS:
                d_p = p3[(clave, m)][k] - p5[(clave, m)][k]
                d_s = m3[(clave, m)][k] - m5[(clave, m)][k]
                pruebas.append({"modelo": m, "referencia": clave, "metrica": k, "cap5": float(p5[(clave, m)][k]), "fase3": float(p3[(clave, m)][k]),
                                "punto": float(d_p), "ic": ic(d_s), "p": p_normal(d_p, d_s)})
    holm(pruebas)
    return pruebas


def dif(x, y):
    if x is None or y is None:
        return 0.0 if x is None and y is None else float("inf")
    return abs(float(x) - float(y))


def control_bloque2(res):
    guardado = leer_json(BLOQUE2)["corridas"]
    peor, n = 0.0, 0
    for nombre, r in res.items():
        for clave in ("ia", "humano"):
            x, y = r[clave], guardado[nombre][clave]
            pares = [(x["f1"], y["f1"]), (x["kappa"], y["kappa"]), (x["exactitud"], y["exactitud"])] + list(zip(x["f1_clase"], y["f1_clase"]))
            pares += [(x["map"][u]["promedio"], y["map"][u]["promedio"]) for u in TIOU]
            for alfa in ALFAS:
                if alfa in y["alerta"]:
                    pares += [(x["alerta"][alfa][k], y["alerta"][alfa][k]) for k in ("fpr_sin_fuego", "fpr_controlado", "ewt_mediana", "antes_del_cambio", "sin_alerta")]
            pares += [(x["confiabilidad"][k], y["confiabilidad"][k]) for k in ("ece", "brier")]
            pares += [(x["tau"][k], y["tau"][k]) for k in ("mae_s", "mediana_s")]
            for u, w in pares:
                n += 1
                peor = max(peor, dif(u, w))
    return {"referencia": BLOQUE2, "comparaciones": n, "dif_max": peor, "igual": peor <= TOL}


def control_limpia(filas):
    guardado = leer_json(LIMPIA_CAP5)["modelos"]
    peor, n = 0.0, 0
    for m in MODELOS:
        for clave in ("ia", "humano"):
            x, y = filas[clave][m], guardado[m][clave]["limpia"]
            al = x["alerta"]["0.1"]
            pares = [(x["f1"], y["f1"]), (x["f1_ic"], y["f1_ic"]), (x["kappa"], y["kappa"]), (x["kappa_ic"], y["kappa_ic"]), (x["map"]["0.5"], y["map_05"])]
            pares += [(al[k], y[k]) for k in ("fpr_sin_fuego", "fpr_controlado", "ewt_mediana", "antes_del_cambio", "sin_alerta")]
            for u, w in pares:
                for p, q in zip(u, w):
                    n += 1
                    peor = max(peor, dif(p, q))
    return {"referencia": LIMPIA_CAP5, "comparaciones": n, "dif_max": peor, "igual": peor <= TOL}


def mismas_refs(e1, e2):
    iguales = e1["sin_fuego"] == e2["sin_fuego"] and list(e1["refs"]) == list(e2["refs"])
    for c in e1["refs"]:
        a_, b_ = e1["refs"][c], e2["refs"][c]
        iguales = iguales and a_["nivel"] == b_["nivel"] and a_["completa"] == b_["completa"] and a_["verdad"] == b_["verdad"]
        iguales = iguales and all(a_["metas"][v] == b_["metas"][v] for v in a_["nivel"])
    return iguales


def info_pruebas(escenarios, res, titulos):
    salida = {}
    for esc, e in escenarios.items():
        r = res[esc][nombres_corridas()[0]]
        salida[esc] = {"conjunto": e["conjunto"], "titulo": titulos[esc], "sin_fuego": len(e["sin_fuego"]), "refs": {}}
        for clave, ref in e["refs"].items():
            al = r[clave]["alerta"]["0.1"]
            salida[esc]["refs"][clave] = {"videos_fuego": len(ref["nivel"]), "con_referencia_de_cambios": len(ref["completa"]), "controlados": al["n_controlado"],
                                          "con_cambio": al["n_cambio"], "segundos": np.asarray(r[clave]["conf"]).sum(1).tolist()}
    return salida


def sin_matrices(res):
    return {n: {c: {k: v for k, v in x.items() if k != "conf_videos"} for c, x in r.items()} for n, r in res.items()}


def evaluar_todo(escenarios, dec, umbrales, cap5, titulos):
    from evaluacion_cap5 import pesos_bootstrap
    res = {esc: evaluar_v2(e, dec, umbrales) for esc, e in escenarios.items()}
    pesos = {esc: pesos_bootstrap(e["refs"], 1000, 42) for esc, e in escenarios.items()}
    fase3, p3, m3 = {}, {}, {}
    for esc, e in escenarios.items():
        fase3[esc], p3[esc], m3[esc] = resumir_todo(res[esc], e["refs"], pesos[esc])
    salida = {"pruebas": info_pruebas(escenarios, res, titulos), "fase3": fase3, "corridas": {esc: sin_matrices(r) for esc, r in res.items()}}
    if cap5 is not None:
        filas5, p5, m5 = resumir_todo(cap5, escenarios["anterior_limpia"]["refs"], pesos["anterior_limpia"])
        salida["cap5"] = filas5
        salida["comparacion"] = comparar_cap5(p3["anterior_limpia"], m3["anterior_limpia"], p5, m5, list(escenarios["anterior_limpia"]["refs"]))
        salida["corridas_cap5"] = sin_matrices(cap5)
    return salida


def modo_ensayo(a):
    import torch
    from comun import revisar_memoria
    from salidas_congeladas import leer_config
    from entrenar_final_v2 import umbral_conformal, lista_calibracion
    if not torch.cuda.is_available():
        raise SystemExit("no hay cuda")
    inicio = time.time()
    memoria = os.path.join(a.ensayo, "memoria.jsonl")
    revisar_pesos()
    revisar_memoria("ensayo: inferencia en calibracion", a.min_libre_gb, memoria)
    datos, info = cargar_conjunto(os.path.join(ESCENA, "calibracion.npz"))
    reinferencia = {}
    for n in nombres_corridas():
        modelo, tipo = cargar_red(n)
        d = inferir_con(modelo, tipo, datos, info)
        z = np.load(os.path.join(PESOS, n, "salidas_calibracion.npz"))
        reinferencia[n] = {k: float(np.max(np.abs(d[k].astype(np.float64) - z[k]))) for k in ("p1", "p2", "riesgo", "tau")}
        reinferencia[n]["alineado"] = bool(np.array_equal(d["t"], z["t"]) and np.array_equal(d["archivo"], z["archivo"]))
        del modelo
        torch.cuda.empty_cache()
        print(f"ensayo: reinferencia de {n} en calibracion | dif max p1 {reinferencia[n]['p1']:.2e} riesgo {reinferencia[n]['riesgo']:.2e} tau {reinferencia[n]['tau']:.2e}", flush=True)
    del datos
    torch.cuda.empty_cache()
    umbrales = umbrales_v2()
    cal, _ = lista_calibracion()
    umbral_ensamble = {}
    for m in MODELOS:
        sal = []
        for s in SEMILLAS:
            z = np.load(os.path.join(PESOS, f"{m}_s{s}", "salidas_calibracion.npz"))
            sal.append({k: z[k] for k in ("t", "archivo", "p1", "p2", "riesgo", "tau")})
        u, _ = umbral_conformal(sal[0]["archivo"], ensamble(sal)["riesgo"], cal)
        umbral_ensamble[m] = max(dif(u[k], umbrales[m]["ensamble"][k]) for k in ALFAS)
    config = leer_config(CONFIG_CAP5)
    dec = config["decision"]
    particion = {r["archivo"]: r for r in leer_csv(PARTICION)}
    npz = os.path.join(ESCENA, "calibracion.npz")
    escenarios = {"anterior_limpia": escenario("anterior_limpia", "calibracion", particion, METAS, npz, ("ia", "humano"), humano_como_ia=True),
                  "nueva": escenario("nueva", "calibracion", particion, METAS, npz, ("ia",))}
    lista, fuentes = corridas_cap5(config)
    e5 = dict(escenarios["anterior_limpia"])
    e5["tau_ref"] = tau_ref_de(os.path.join(ESCENA_CAP5, "calibracion.npz"), ("ia", "humano"), True)[0]
    cap5 = {}
    for c in lista:
        cap5[c["nombre"]] = medir_pred(fuentes.pred(c, "calibracion"), c["umbral"], dec, e5)
    print("ensayo: cap. 5 medido en calibracion", flush=True)
    r = evaluar_todo(escenarios, dec, umbrales, cap5, TITULO_ENSAYO)
    r.update({"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "ensayo": True, "decision": dec,
              "controles": {"reinferencia_calibracion": reinferencia, "reinferencia_dif_max": max(max(v[k] for k in ("p1", "p2", "riesgo", "tau")) for v in reinferencia.values()),
                            "reinferencia_alineada": all(v["alineado"] for v in reinferencia.values()), "umbral_ensamble_dif_max": umbral_ensamble,
                            "segundos": time.time() - inicio}})
    escribir_json(os.path.join(a.ensayo, "metricas.json"), r)
    informe(r, os.path.join(a.ensayo, "metricas.md"))
    print(f"ensayo completo en {a.ensayo} | reinferencia dif max {r['controles']['reinferencia_dif_max']:.2e} | "
          f"umbral del ensamble dif max {max(umbral_ensamble.values()):.2e} | {(time.time() - inicio) / 60:.1f} min", flush=True)


def modo_evaluar(a):
    from evaluacion_cap5 import decidir, medir
    from analisis_prueba import referencias
    from salidas_congeladas import leer_config
    ruta_json = os.path.join(SALIDA, "metricas.json")
    if os.path.exists(ruta_json) and not a.rehacer:
        raise SystemExit("las pruebas ya se evaluaron (resultados/v2/prueba/metricas.json); no se evaluan otra vez")
    decl = declaracion_confirmada()
    controles = {"pesos_y_umbrales": revisar_pesos()}
    inicio = time.time()
    for n in nombres_corridas():
        for c in PRUEBAS:
            if not os.path.exists(os.path.join(PESOS, n, f"salidas_{c}.npz")):
                raise SystemExit(f"faltan las salidas de {n} en {c}; corre primero el modo inferir")
    vec = leer_json(os.path.join(SALIDA, "vectores.json"))
    controles["vectores"] = {"igual_al_cap5_con_su_normalizacion": vec["control_cap5"]["igual"], "con_la_normalizacion_v2_solo_cambian_x_y_c": vec["prueba_v2_contra_cap5"]["solo_x_y_c"],
                             "sha256_iguales": all(sha256(os.path.join(ESCENA, f"{c}.npz")) == vec["sha256"][c] for c in PRUEBAS)}
    if not all(controles["vectores"].values()):
        raise SystemExit("fallo un control de los vectores")
    config = leer_config(CONFIG_CAP5)
    dec = config["decision"]
    if list(dec["umbral_coral"]) != [0.5, 0.5]:
        raise SystemExit("la decision del cap. 5 no tiene los umbrales de coral 0.5 / 0.5")
    umbrales = umbrales_v2()
    particion = {r["archivo"]: r for r in leer_csv(PARTICION)}
    particion_cap5 = {r["archivo"]: r for r in leer_csv(PARTICION_CAP5)}
    excl = sorted(r["archivo"] for r in leer_csv(EXCLUIDOS))
    no_limpios = sorted(v for v, r in particion.items() if r["conjunto"] == "prueba" and r["prueba_limpia"] != "si")
    if excl != no_limpios:
        raise SystemExit("prueba_excluidos.csv no coincide con la columna prueba_limpia de la particion v2")
    refs5, sin_fuego5 = referencias("prueba", particion_cap5, METAS_CAP5)
    tau5 = tau_ref_de(os.path.join(ESCENA_CAP5, "prueba.npz"), ("ia", "humano"))[0]
    completa5 = {"refs": refs5, "sin_fuego": sin_fuego5, "tau_ref": tau5}
    limpia5 = {"refs": recortar(refs5, set(excl), ("ia", "humano")), "sin_fuego": [v for v in sin_fuego5 if v not in set(excl)], "tau_ref": tau5}
    lista, fuentes = corridas_cap5(config)
    cap5_completa, cap5_limpia = {}, {}
    for c in lista:
        pred = fuentes.pred(c, "prueba")
        final, t_alerta = decidir(pred, c["umbral"], dec)
        cap5_completa[c["nombre"]] = medir(pred, final, t_alerta, completa5["refs"], completa5["sin_fuego"], tau5, True)
        cap5_limpia[c["nombre"]] = medir(pred, final, t_alerta, limpia5["refs"], limpia5["sin_fuego"], tau5, True)
    print("cap. 5 medido en la prueba anterior (completa y limpia)", flush=True)
    controles["cap5_prueba_completa"] = control_bloque2(cap5_completa)
    print(f"control: cap. 5 en la prueba completa contra bloque2.json: dif max {controles['cap5_prueba_completa']['dif_max']:.2e}", flush=True)
    if not controles["cap5_prueba_completa"]["igual"]:
        escribir_json(os.path.join(SALIDA, "controles_fallidos.json"), controles)
        raise SystemExit("el cap. 5 no reproduce bloque2.json; no se evalua la fase 3")
    escenarios = {"anterior_limpia": escenario("anterior_limpia", "prueba", particion, METAS, os.path.join(ESCENA, "prueba.npz"), ("ia", "humano"), excl),
                  "nueva": escenario("nueva", "prueba_nueva", particion, METAS, os.path.join(ESCENA, "prueba_nueva.npz"), ("ia",))}
    ea = escenarios["anterior_limpia"]
    controles["referencias_iguales_al_cap5"] = mismas_refs(ea, limpia5)
    controles["tau_igual_al_cap5"] = all(all(np.array_equal(x, y) for x, y in zip(ea["tau_ref"][c], tau5[c])) for c in ("ia", "humano"))
    if not (controles["referencias_iguales_al_cap5"] and controles["tau_igual_al_cap5"]):
        escribir_json(os.path.join(SALIDA, "controles_fallidos.json"), controles)
        raise SystemExit("las referencias de la prueba anterior limpia no son las del cap. 5")
    from evaluacion_cap5 import pesos_bootstrap
    filas5, _, _ = resumir_todo(cap5_limpia, ea["refs"], pesos_bootstrap(ea["refs"], 1000, 42))
    controles["cap5_prueba_limpia"] = control_limpia(filas5)
    print(f"control: cap. 5 en la prueba limpia contra metricas_prueba_limpia.json: dif max {controles['cap5_prueba_limpia']['dif_max']:.2e}", flush=True)
    if not controles["cap5_prueba_limpia"]["igual"]:
        escribir_json(os.path.join(SALIDA, "controles_fallidos.json"), controles)
        raise SystemExit("el cap. 5 no reproduce metricas_prueba_limpia.json; no se evalua la fase 3")
    r = evaluar_todo(escenarios, dec, umbrales, cap5_limpia, TITULO)
    controles["segundos"] = time.time() - inicio
    r.update({"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "ensayo": False, "declaracion": decl, "decision": dec, "controles": controles,
              "excluidos_prueba_anterior": excl})
    escribir_json(ruta_json, r)
    informe(r, os.path.join(SALIDA, "metricas.md"))
    print(f"evaluacion completa: {os.path.join(SALIDA, 'metricas.md')} | {(time.time() - inicio) / 60:.1f} min", flush=True)


def fmt(x, d=3, signo=False):
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "-"
    return f"{x:+.{d}f}" if signo else f"{x:.{d}f}"


def fmd(par, d=3, signo=False):
    m, s = par
    if m is None or (isinstance(m, (float, np.floating)) and np.isnan(m)):
        return "-"
    return fmt(m, d, signo) + ("" if s is None else f" +- {fmt(s, d)}")


def fic(par, intervalo, d=3):
    return f"{fmd(par, d)} [{fmt(intervalo[0], d)}, {fmt(intervalo[1], d)}]"


def etiqueta(fila):
    return f"{fila} (5 semillas)" if fila in MODELOS else fila


def pares_esc(r):
    return [(esc, clave) for esc, p in r["pruebas"].items() for clave in p["refs"]]


def informe(r, ruta):
    L = []
    if r["ensayo"]:
        L += ["# ensayo del paso 6 con la calibracion (no es la prueba)", "",
              "ensayo del codigo con la calibracion en lugar de las dos pruebas; la referencia humana es una copia de la de la ia. estos numeros no son resultados "
              "y no se usan para nada.", ""]
    else:
        d = r["declaracion"]
        L += ["# fase 3, paso 6: evaluacion unica en la prueba nueva y en la prueba anterior limpia", "",
              f"fecha: {r['fecha'][:10]}. generado con `python resultados/v2/evaluar_prueba_v2.py evaluar`. cada prueba se evaluo una sola vez, con todo fijado "
              f"antes en `resultados/v2/final/metricas_declaradas.md` (commit {d['commit'][:7]} del {d['fecha_commit'][:10]}).", ""]
    L += ["- decision (configuracion congelada del cap. 5): umbrales de coral 0.5 / 0.5, histeresis de 2 s, nivel de cada segundo por mayoria de sus "
          "fotogramas, alerta conformal con los umbrales del paso 5 (alfa 0.1 principal y 0.05), factor de desactivacion 0.8 y permanencia de la alerta de 2 s.",
          "- cada modelo: media +- desviacion de las 5 semillas (42 a 46). ensamble (fila extra): media por fotograma de p1, p2 y riesgo de las 5 semillas, "
          "tau promediado en log(1 + tau) y el umbral de alerta del ensamble del paso 5.",
          "- ic 95 %: bootstrap de videos (1000 remuestreos, semilla 42, los mismos del cap. 5); con 5 semillas se promedia la metrica de las semillas dentro "
          "de cada remuestreo.",
          "- metricas complementarias declaradas antes de la prueba: f1 binario por segundo (controlado contra propagacion = incipiente + incontrolado) y "
          "f1 de propagacion.", "",
          "## pruebas", "",
          "| prueba | referencia | videos de fuego | videos sin fuego | controlados | con cambio a incontrolado | segundos controlado / incipiente / incontrolado |",
          "|---|---|---|---|---|---|---|"]
    for esc, p in r["pruebas"].items():
        for clave, x in p["refs"].items():
            L.append(f"| {p['titulo']} | {REF[clave]} | {x['videos_fuego']} | {p['sin_fuego']} | {x['controlados']} | {x['con_cambio']} | "
                     + " / ".join(str(int(s)) for s in x["segundos"]) + " |")
    L += ["", "## 1. nivel por segundo (3 niveles)", ""]
    for esc, clave in pares_esc(r):
        L += [f"### {r['pruebas'][esc]['titulo']}, referencia {REF[clave]}", "",
              "| modelo | f1 macro [ic 95 %] | f1 controlado | f1 incipiente | f1 incontrolado | exactitud | kappa lineal [ic 95 %] | map tiou 0.3 | map 0.5 | map 0.7 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for fila, x in r["fase3"][esc][clave].items():
            L.append(f"| {etiqueta(fila)} | {fic(x['f1'], x['f1_ic'])} | " + " | ".join(fmd(v) for v in x["f1_clase"]) + f" | {fmd(x['exactitud'])} | "
                     f"{fic(x['kappa'], x['kappa_ic'])} | " + " | ".join(fmd(x["map"][u]) for u in TIOU) + " |")
        L.append("")
    L += ["## 2. metricas complementarias (declaradas antes de la prueba)", "",
          "| prueba | referencia | modelo | f1 binario por segundo [ic 95 %] | f1 de propagacion [ic 95 %] |", "|---|---|---|---|---|"]
    for esc, clave in pares_esc(r):
        for fila, x in r["fase3"][esc][clave].items():
            L.append(f"| {r['pruebas'][esc]['titulo']} | {REF[clave]} | {etiqueta(fila)} | {fic(x['f1_binario'], x['f1_binario_ic'])} | "
                     f"{fic(x['f1_propagacion'], x['f1_propagacion_ic'])} |")
    L += ["", "## 3. alerta (alfa 0.1), confiabilidad y tiempo al peligro", "",
          "| prueba | referencia | modelo | falsas alarmas sin fuego | falsas alarmas en controlados | ewt mediana (s) | alerta antes del cambio | sin alerta | ece | brier | "
          "mae del tiempo al peligro (s) | mediana del error (s) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    notas_tau = []
    for esc, clave in pares_esc(r):
        for fila, x in r["fase3"][esc][clave].items():
            al = x["alerta"]["0.1"]
            tau = x.get("tau") or {"mae_s": (None, None), "mediana_s": (None, None)}
            L.append(f"| {r['pruebas'][esc]['titulo']} | {REF[clave]} | {etiqueta(fila)} | {fmd(al['fpr_sin_fuego'])} (de {al['n_sin_fuego']}) | "
                     f"{fmd(al['fpr_controlado'])} (de {al['n_controlado']}) | {fmd(al['ewt_mediana'], 1, True)} | {fmt(al['antes_del_cambio'][0], 1)} de {al['n_cambio']} | "
                     f"{fmt(al['sin_alerta'][0], 1)} | {fmd(x['ece'])} | {fmd(x['brier'])} | {fmd(tau['mae_s'], 1)} | {fmd(tau['mediana_s'], 1)} |")
        x0 = next(iter(r["fase3"][esc][clave].values()))
        if x0.get("tau"):
            notas_tau.append(f"{r['pruebas'][esc]['titulo']}, referencia {REF[clave]}: {x0['tau']['videos']} videos, {x0['tau']['fotogramas']} fotogramas")
    L += ["", "- ewt = instante del cambio a incontrolado de la referencia menos el instante de la primera alerta (positivo = la alerta llega antes); "
          "mediana por corrida y despues media de las semillas.",
          "- tiempo al peligro: error absoluto por fotograma, solo en los fotogramas anteriores al cambio a incontrolado de los videos con ese cambio "
          "(" + "; ".join(notas_tau) + ").", "",
          "## 4. alerta con alfa 0.05", "",
          "| prueba | referencia | modelo | falsas alarmas sin fuego | falsas alarmas en controlados | ewt mediana (s) | alerta antes del cambio | sin alerta |",
          "|---|---|---|---|---|---|---|---|"]
    for esc, clave in pares_esc(r):
        for fila, x in r["fase3"][esc][clave].items():
            al = x["alerta"].get("0.05")
            if al:
                L.append(f"| {r['pruebas'][esc]['titulo']} | {REF[clave]} | {etiqueta(fila)} | {fmd(al['fpr_sin_fuego'])} | {fmd(al['fpr_controlado'])} | "
                         f"{fmd(al['ewt_mediana'], 1, True)} | {fmt(al['antes_del_cambio'][0], 1)} de {al['n_cambio']} | {fmt(al['sin_alerta'][0], 1)} |")
    if "comparacion" in r:
        titulo = r["pruebas"]["anterior_limpia"]["titulo"]
        L += ["", f"## 5. comparacion con el cap. 5 en la {titulo}", "",
              "mismos videos, mismas referencias y mismos remuestreos. cap. 5: salidas congeladas de sus 20 modelos (5 semillas por modelo). fase 3: los 20 "
              "modelos del paso 5. diferencia = fase 3 - cap. 5 (media de las 5 semillas); ic pareado por bootstrap de videos; valor p por la aproximacion normal "
              f"del bootstrap y correccion de holm sobre las {len(r['comparacion'])} comparaciones.", "",
              "### 5.1 metricas por segundo", "",
              "| modelo | referencia | metrica | cap. 5 | fase 3 | diferencia [ic 95 %] | p | p de holm | ic sin el cero tras holm |", "|---|---|---|---|---|---|---|---|---|"]
        for x in r["comparacion"]:
            c5, f3 = r["cap5"][x["referencia"]][x["modelo"]], r["fase3"]["anterior_limpia"][x["referencia"]][x["modelo"]]
            L.append(f"| {x['modelo']} | {REF[x['referencia']]} | {NOMBRE_METRICA[x['metrica']]} | {fmd(c5[x['metrica']])} | {fmd(f3[x['metrica']])} | "
                     f"{fmt(x['punto'], 3, True)} [{fmt(x['ic'][0], 3, True)}, {fmt(x['ic'][1], 3, True)}] | {x['p']:.4f} | {x['p_holm']:.4f} | "
                     f"{'si' if x['significativa_holm'] else 'no'} |")
        L += ["", "### 5.2 alerta (alfa 0.1), confiabilidad y tiempo al peligro (cap. 5 / fase 3)", "",
              "| modelo | referencia | falsas alarmas sin fuego | falsas alarmas en controlados | ewt mediana (s) | alerta antes del cambio | ece | "
              "mae del tiempo al peligro (s) | mediana del error (s) | map 0.5 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for m in MODELOS:
            for clave in r["cap5"]:
                c5, f3 = r["cap5"][clave][m], r["fase3"]["anterior_limpia"][clave][m]
                a5, a3 = c5["alerta"]["0.1"], f3["alerta"]["0.1"]
                L.append(f"| {m} | {REF[clave]} | {fmd(a5['fpr_sin_fuego'])} / {fmd(a3['fpr_sin_fuego'])} | {fmd(a5['fpr_controlado'])} / {fmd(a3['fpr_controlado'])} | "
                         f"{fmd(a5['ewt_mediana'], 1, True)} / {fmd(a3['ewt_mediana'], 1, True)} | {fmt(a5['antes_del_cambio'][0], 1)} / {fmt(a3['antes_del_cambio'][0], 1)} "
                         f"de {a3['n_cambio']} | {fmd(c5['ece'])} / {fmd(f3['ece'])} | {fmd(c5['tau']['mae_s'], 1)} / {fmd(f3['tau']['mae_s'], 1)} | "
                         f"{fmd(c5['tau']['mediana_s'], 1)} / {fmd(f3['tau']['mediana_s'], 1)} | {fmd(c5['map']['0.5'])} / {fmd(f3['map']['0.5'])} |")
    c = r["controles"]
    L += ["", "## controles", ""]
    if r["ensayo"]:
        L += [f"- reinferencia de la calibracion con los pesos cargados: diferencia maxima {c['reinferencia_dif_max']:.2e} con `salidas_calibracion.npz` del paso 5; "
              f"alineada: {'si' if c['reinferencia_alineada'] else 'no'}.",
              "- umbral del ensamble recalculado contra `umbrales.json`: diferencia maxima " + ", ".join(f"{m} {v:.2e}" for m, v in c["umbral_ensamble_dif_max"].items()) + ".",
              f"- tiempo: {c['segundos'] / 60:.1f} min."]
    else:
        L += [f"- pesos y umbrales: los {c['pesos_y_umbrales']['pesos_iguales']} archivos `final.pt` y `umbrales.json` tienen el sha256 de la declaracion.",
              f"- vectores: la prueba anterior armada con la normalizacion del cap. 5 es identica a `runs_fuego/escena_v2/prueba.npz` "
              f"({'si' if c['vectores']['igual_al_cap5_con_su_normalizacion'] else 'no'}); con la normalizacion del paso 4 solo cambian x y c "
              f"({'si' if c['vectores']['con_la_normalizacion_v2_solo_cambian_x_y_c'] else 'no'}).",
              f"- cap. 5 en la prueba anterior completa contra `resultados/cap5/bloque2.json`: {c['cap5_prueba_completa']['comparaciones']} valores, "
              f"diferencia maxima {c['cap5_prueba_completa']['dif_max']:.2e}.",
              f"- cap. 5 en la prueba anterior limpia contra `resultados/fuga/metricas_prueba_limpia.json`: {c['cap5_prueba_limpia']['comparaciones']} valores, "
              f"diferencia maxima {c['cap5_prueba_limpia']['dif_max']:.2e}.",
              f"- referencias de la prueba anterior limpia (videos, segundos, metas y videos sin fuego) iguales a las del cap. 5: "
              f"{'si' if c['referencias_iguales_al_cap5'] else 'no'}; tiempo al peligro de referencia igual: {'si' if c['tau_igual_al_cap5'] else 'no'}.",
              f"- tiempo de la evaluacion: {c['segundos'] / 60:.1f} min."]
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def modo_todo(a):
    declaracion_confirmada()
    if not (os.path.exists(os.path.join(SALIDA, "vectores.json")) and all(os.path.exists(os.path.join(ESCENA, f"{c}.npz")) for c in PRUEBAS)):
        modo_vectores(a)
    modo_inferir(a)
    modo_evaluar(a)
    print("paso 6 completo", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["ensayo", "vectores", "inferir", "evaluar", "todo"])
    p.add_argument("--edad_min", type=float, default=1.0)
    p.add_argument("--min_larga", type=int, default=10)
    p.add_argument("--min_fotogramas", type=int, default=10)
    p.add_argument("--ventana", type=int, default=300)
    p.add_argument("--paso_ventana", type=int, default=150)
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    p.add_argument("--ensayo", default=os.path.join(TRABAJO, "ensayo_calibracion"))
    p.add_argument("--rehacer", action="store_true")
    a = p.parse_args()
    {"ensayo": modo_ensayo, "vectores": modo_vectores, "inferir": modo_inferir, "evaluar": modo_evaluar, "todo": modo_todo}[a.modo](a)


if __name__ == "__main__":
    main()
