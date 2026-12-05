import os
import sys
import csv
import json
import time
import zlib
import random
import argparse
from collections import defaultdict

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from comun import RAIZ, SALIDA, SR, revisar_memoria, guardar_json, leer_json

os.chdir(RAIZ)
CARPETA = os.path.join(SALIDA, "videos")
LISTA = os.path.join(CARPETA, "lista.csv")
CORRIDAS = ["cfc_s42", "cfc_s43", "cfc_s44"]
ETAPAS = ["lectura", "yolo", "camara", "seguimiento", "descriptores", "vector"]


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def modo_lista(a):
    part = {r["archivo"]: r for r in leer_csv(os.path.join("resultados", "particion", "particion.csv"))}
    meta = {r["archivo"]: r for r in leer_csv("metadatos_videos.csv")}
    metas = {m["archivo"]: m for m in leer_csv(os.path.join("resultados", "particion", "metas.csv")) if m["conjunto"] == "validacion" and m["fuente"] == "ia"}
    validos = sorted(v for v, r in part.items() if r["conjunto"] == "validacion" and r["clase"] == "fuego" and v in metas
                     and metas[v]["descartar"] != "1" and metas[v]["nivel_inicial"])
    por_res = defaultdict(list)
    for v in validos:
        por_res[f"{meta[v]['ancho']}x{meta[v]['alto']}"].append(v)
    rng = random.Random(a.semilla)
    elegidos = []
    orden = sorted(por_res, key=lambda r: (-len(por_res[r]), r))
    rondas = 0
    while len(elegidos) < a.n and rondas < 10:
        for res in orden:
            if len(elegidos) >= a.n:
                break
            libres = [v for v in por_res[res] if v not in elegidos]
            cortos = [v for v in libres if a.dur_min <= float(meta[v]["duracion_s"]) <= a.dur_max]
            if rondas > 0 and res not in a.extra:
                continue
            if cortos:
                usados = [part[v]["tipo"] for v in elegidos]
                menor = min(usados.count(part[v]["tipo"]) for v in cortos)
                elegidos.append(rng.choice([v for v in cortos if usados.count(part[v]["tipo"]) == menor]))
        rondas += 1
    filas = [{"archivo": v, "resolucion": f"{meta[v]['ancho']}x{meta[v]['alto']}", "fps": meta[v]["fps"], "duracion_s": meta[v]["duracion_s"],
              "tipo": part[v]["tipo"]} for v in elegidos]
    os.makedirs(CARPETA, exist_ok=True)
    with open(LISTA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    for f in filas:
        print(f"{f['resolucion']:>10} | {float(f['duracion_s']):6.1f} s | {f['fps']} fps | {f['tipo']} | {f['archivo']}")
    print(f"videos {len(filas)} | duracion total {sum(float(f['duracion_s']) for f in filas):.1f} s | lista en {LISTA}")


def recorrer_reducido(sistema, ruta, nombre, r):
    import cv2
    from preprocesamiento import LectorVideo
    sistema.iniciar()
    lector = iter(LectorVideo(ruta, sistema.p.fps, 0.0, 42 + zlib.crc32(nombre.encode("utf-8"))))
    while True:
        reloj = time.perf_counter()
        try:
            m = next(lector)
        except StopIteration:
            return
        if r != 1.0:
            alto, ancho = m.imagen.shape[:2]
            m = m._replace(imagen=cv2.resize(m.imagen, (int(ancho * r), int(alto * r))))
        lectura = time.perf_counter() - reloj
        salida = sistema.paso(m)
        salida["tiempos"]["lectura"] = lectura
        yield m, salida


def procesar(sistema, ruta, nombre, r, limite=None):
    import numpy as np
    filas = defaultdict(list)
    for n, (m, s) in enumerate(recorrer_reducido(sistema, ruta, nombre, r)):
        if limite and n >= limite:
            break
        filas["k"].append(m.k)
        filas["t"].append(m.t)
        filas["dt"].append(m.dt)
        filas["tramo"].append(s["tramo"])
        filas["ancho"].append(m.imagen.shape[1])
        filas["alto"].append(m.imagen.shape[0])
        tiempos = s["tiempos"]
        for e in ETAPAS:
            filas[f"s_{e}"].append(tiempos[e])
        filas["s_modelo"].append(sum(v for k, v in tiempos.items() if k.startswith("modelo:")) / len(CORRIDAS))
        filas["s_decision"].append(sum(v for k, v in tiempos.items() if k.startswith("decision:")) / len(CORRIDAS))
        res = s["resultados"]
        primero = res[CORRIDAS[0]]
        filas["x"].append(primero["x"])
        filas["c"].append(primero["c"])
        for c in CORRIDAS:
            for k in ("p1", "p2", "riesgo", "tau", "nivel", "alerta"):
                filas[f"{c}__{k}"].append(res[c][k])
        filas["det_fuego_01"].append(len(s["det"][0]))
        filas["det_humo_01"].append(len(s["det"][1]))
        filas["det_fuego_025"].append(int((s["det"][0] >= 0.25).sum()))
        filas["det_humo_025"].append(int((s["det"][1] >= 0.25).sum()))
    return {k: np.array(v) for k, v in filas.items()}


def crear_sistema():
    import numpy as np
    import sistema as sm
    from salidas_congeladas import leer_config

    class SistemaContado(sm.Sistema):
        def paso(self, m):
            predecir = self.yolo.predict
            visto = {}

            def contar(*args, **kwargs):
                res = predecir(*args, **kwargs)
                d = res[0].boxes.data.cpu().numpy() if res[0].boxes is not None else np.zeros((0, 6), np.float32)
                visto["det"] = (d[d[:, 5] == 0][:, 4] if len(d) else np.zeros(0), d[d[:, 5] == 1][:, 4] if len(d) else np.zeros(0))
                return res

            self.yolo.predict = contar
            try:
                salida = super().paso(m)
            finally:
                self.yolo.predict = predecir
            salida["det"] = visto["det"]
            return salida

    config = leer_config(os.path.join("resultados", "configuracion_final.json"))
    return SistemaContado(config, CORRIDAS), config


def modo_correr(a):
    import numpy as np
    from preprocesamiento import buscar_rutas
    lista = leer_csv(LISTA)
    rutas = buscar_rutas([os.path.join("real_video", "real_video", "fire")])
    pendientes = [(r, f["archivo"]) for r in a.r for f in lista if not os.path.exists(os.path.join(CARPETA, f"r{r:g}", os.path.splitext(f["archivo"])[0] + ".npz"))]
    if not pendientes:
        print("todo hecho")
        return
    revisar_memoria("videos (sistema con yolo en gpu)", a.min_libre_gb, os.path.join(SALIDA, "memoria.jsonl"))
    sistema, _ = crear_sistema()
    print(f"calentamiento: {a.calentamiento} fotogramas de {lista[0]['archivo']}", flush=True)
    procesar(sistema, rutas[lista[0]["archivo"]], lista[0]["archivo"], 1.0, a.calentamiento)
    for r in a.r:
        carpeta = os.path.join(CARPETA, f"r{r:g}")
        os.makedirs(carpeta, exist_ok=True)
        for f in lista:
            v = f["archivo"]
            destino = os.path.join(carpeta, os.path.splitext(v)[0] + ".npz")
            if os.path.exists(destino):
                continue
            reloj = time.perf_counter()
            d = procesar(sistema, rutas[v], v, r)
            np.savez(destino, **d)
            print(f"r {r:g} | {f['resolucion']:>10} -> {d['ancho'][0]}x{d['alto'][0]} | {len(d['k'])} fotogramas | "
                  f"{1000 * sum(d[f's_{e}'].sum() for e in ETAPAS) / len(d['k']):.1f} ms por fotograma sin modelo | {time.perf_counter() - reloj:.0f} s | {v[:40]}",
                  flush=True)


def f1_de(salidas, videos, config, refs_10):
    import numpy as np
    from evaluacion_cap5 import pred_modelo, decidir, medir
    res = {}
    for c in CORRIDAS:
        t = np.concatenate([salidas[v]["t"] for v in videos]).astype(np.float64)
        archivo = np.concatenate([np.full(len(salidas[v]["t"]), v, dtype=object) for v in videos]).astype(str)
        campos = {k: np.concatenate([salidas[v][f"{c}__{k}"] for v in videos]).astype(np.float64) for k in ("p1", "p2", "riesgo", "tau")}
        pred = pred_modelo(t, archivo, campos["p1"], campos["p2"], campos["riesgo"], campos["tau"], {})
        final, t_alerta = decidir(pred, config["corridas"][c]["umbral_alerta"], config["decision"])
        with np.errstate(all="ignore"):
            r = medir(pred, final, t_alerta, refs_10, [], None, False)["ia"]
        res[c] = {"f1": r["f1"], "kappa": r["kappa"], "exactitud": r.get("exactitud")}
    return res


def modo_tabla(a):
    import numpy as np
    from analisis_prueba import referencias
    from salidas_congeladas import leer_config
    config = leer_config(os.path.join("resultados", "configuracion_final.json"))
    lista = leer_csv(LISTA)
    videos = [f["archivo"] for f in lista]
    part = {r["archivo"]: r for r in leer_csv(os.path.join("resultados", "particion", "particion.csv"))}
    refs, _ = referencias("validacion", part, os.path.join("resultados", "particion", "metas.csv"))
    refs_10 = {"ia": dict(refs["ia"], nivel=[v for v in refs["ia"]["nivel"] if v in videos], completa=[v for v in refs["ia"]["completa"] if v in videos])}
    datos = {}
    for r in a.r:
        d = {}
        for v in videos:
            ruta = os.path.join(CARPETA, f"r{r:g}", os.path.splitext(v)[0] + ".npz")
            if os.path.exists(ruta):
                d[v] = dict(np.load(ruta))
        if len(d) == len(videos):
            datos[r] = d
    if 1.0 not in datos:
        raise SystemExit("falta r = 1.0")
    cong = np.load(os.path.join("runs_fuego", "salidas_congeladas", "validacion.npz"))
    sel = np.isin(cong["archivo"], videos)
    salidas_cong = {}
    for v in videos:
        i = np.flatnonzero(cong["archivo"] == v)
        i = i[np.argsort(cong["t"][i], kind="stable")]
        salidas_cong[v] = {"t": cong["t"][i]}
        for c in CORRIDAS:
            for k in ("p1", "p2", "riesgo", "tau"):
                salidas_cong[v][f"{c}__{k}"] = cong[f"{c}__{k}"][i]
    f1_cong = f1_de(salidas_cong, videos, config, refs_10)
    filas = []
    for r, d in sorted(datos.items(), reverse=True):
        n = sum(len(d[v]["k"]) for v in videos)
        ms = {e: 1000 * sum(d[v][f"s_{e}"].sum() for v in videos) / n for e in ETAPAS + ["modelo", "decision"]}
        total = sum(ms.values())
        dif, dif_max, alineados = [], 0.0, True
        for v in videos:
            x0, x1 = datos[1.0][v]["x"], d[v]["x"]
            if not np.array_equal(datos[1.0][v]["k"], d[v]["k"]):
                alineados = False
                continue
            dif.append(np.abs(x1 - x0).mean(axis=1))
        dif = np.concatenate(dif) if dif else np.zeros(0)
        f1 = f1_de(d, videos, config, refs_10)
        tramos = sum(len(np.unique(d[v]["tramo"])) for v in videos)
        filas.append({"reduccion": r, "fotogramas": int(n), "ms_lectura": ms["lectura"], "ms_camara": ms["camara"], "ms_yolo": ms["yolo"],
                      "ms_seguimiento": ms["seguimiento"], "ms_descriptores": ms["descriptores"], "ms_vector": ms["vector"], "ms_modelo": ms["modelo"],
                      "ms_decision": ms["decision"], "ms_total": total,
                      "det_fuego_conf01": int(sum(d[v]["det_fuego_01"].sum() for v in videos)), "det_humo_conf01": int(sum(d[v]["det_humo_01"].sum() for v in videos)),
                      "det_fuego_conf025": int(sum(d[v]["det_fuego_025"].sum() for v in videos)), "det_humo_conf025": int(sum(d[v]["det_humo_025"].sum() for v in videos)),
                      "dif_media_vector": float(dif.mean()) if len(dif) else None, "dif_p95_vector": float(np.percentile(dif, 95)) if len(dif) else None,
                      "fotogramas_alineados": alineados, "tramos": int(tramos),
                      "f1_por_semilla": {c: f1[c]["f1"] for c in CORRIDAS}, "f1_media": float(np.mean([f1[c]["f1"] for c in CORRIDAS])),
                      "kappa_media": float(np.mean([f1[c]["kappa"] for c in CORRIDAS]))})
    control = {c: {"congelada": f1_cong[c]["f1"], "vivo_r1": filas[0]["f1_por_semilla"][c]} for c in CORRIDAS}
    guardar_json(os.path.join(CARPETA, "tabla.json"), {"videos": lista, "filas": filas, "control_r1_contra_congeladas": control,
                                                      "fotogramas_congelados": int(sel.sum())})
    for f in filas:
        print(f"r {f['reduccion']:g} | lectura {f['ms_lectura']:.1f} | camara {f['ms_camara']:.1f} | yolo {f['ms_yolo']:.1f} | total {f['ms_total']:.1f} ms | "
              f"det fuego {f['det_fuego_conf025']} humo {f['det_humo_conf025']} (conf 0.25) | dif vector {f['dif_media_vector']} | f1 {f['f1_media']:.4f}")
    for c, x in control.items():
        print(f"control {c}: f1 con salidas congeladas {x['congelada']:.4f} | en vivo r = 1 {x['vivo_r1']:.4f}")
    print(f"fotogramas en las salidas congeladas de estos videos: {int(sel.sum())} | en vivo r = 1: {filas[0]['fotogramas']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["lista", "correr", "tabla"])
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--dur_min", type=float, default=10.0)
    p.add_argument("--dur_max", type=float, default=60.0)
    p.add_argument("--extra", nargs="*", default=["1920x1080", "3840x2160"])
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--r", type=float, nargs="+", default=[1.0, 0.9, 0.8, 0.7, 0.5])
    p.add_argument("--calentamiento", type=int, default=30)
    p.add_argument("--min_libre_gb", type=float, default=4.0)
    a = p.parse_args()
    {"lista": modo_lista, "correr": modo_correr, "tabla": modo_tabla}[a.modo](a)


if __name__ == "__main__":
    main()
