import os
import sys
import csv
import json
import time
import argparse
from collections import defaultdict

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
os.chdir(RAIZ)

import numpy as np
from escena_v2 import vectores_carpeta, CAMPOS_VIDEOS
from normalizacion import Normalizador
from secuencias import metas_muestras, segundos_escena, ventanas_de, leer_csv, RIESGO, REF_HUMANO
from vector_escena import COLUMNAS, CONTEXTO
from comun import revisar_memoria

CONJUNTOS = ["entrenamiento", "validacion", "calibracion"]


def construir(particion, metas_csv, carpeta_de, conjuntos, a):
    principal = {m["archivo"]: m for m in leer_csv(metas_csv) if m["fuente"] in (a.fuente, "dataset")}
    videos = sorted(v for v, r in particion.items() if r["conjunto"] in conjuntos)
    por_carpeta = defaultdict(set)
    for v in videos:
        por_carpeta[carpeta_de[v]].add(v)
    vectores, inicios = {}, defaultdict(lambda: [0.0])
    for carpeta, vs in sorted(por_carpeta.items()):
        print(f"calculando el vector de escena de {len(vs)} videos de {carpeta}...", flush=True)
        for r in leer_csv(os.path.join(carpeta, "cortes.csv")):
            if r["archivo"] in vs:
                inicios[r["archivo"]].append(float(r["t_corte"]))
        vectores.update(vectores_carpeta(carpeta, vs, a.edad_min, a.min_larga, "_alta" if a.detecciones == "alta" else ""))
    faltan = [v for v in videos if v not in vectores]
    if faltan:
        raise SystemExit(f"faltan {len(faltan)} videos en las carpetas de descriptores")
    crudo = {c: defaultdict(list) for c in conjuntos}
    filas_video, cortas = [], 0
    for v in videos:
        c = particion[v]["conjunto"]
        d = vectores[v]
        t, tramo = d["t"], d["tramo"]
        ini = sorted(inicios[v])
        ini[0] = min(ini[0], float(t[0])) if len(t) else ini[0]
        nivel, mascara, tau, tau_m = metas_muestras(principal[v], t, tramo, ini)
        n_seq = 0
        for j in np.unique(tramo):
            sel = np.flatnonzero(tramo == j)
            if len(sel) < a.min_fotogramas:
                cortas += 1
                continue
            e = crudo[c]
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
            e["largo"].append(len(sel))
            e["archivo"].append(v)
            e["tramo"].append(int(j))
            e["ref"].append(REF_HUMANO["ninguna"])
            n_seq += 1
        seg = segundos_escena(principal[v])
        filas_video.append({"conjunto": c, "archivo": v, "clase": particion[v]["clase"], "tipo": particion[v]["tipo"],
                            "fotogramas": len(t), "tramos": len(np.unique(tramo)), "secuencias": n_seq,
                            "sin_trayectoria": int((d["x"][:, 33] > 0).sum()), "s_controlado": round(seg[0], 2),
                            "s_incipiente": round(seg[1], 2), "s_incontrolado": round(seg[2], 2)})
    return crudo, filas_video, cortas


def guardar(crudo, conjuntos, salida, resumen, a):
    ent = crudo["entrenamiento"]
    videos_ent = sorted(set(ent["archivo"]))
    norm_x = Normalizador(COLUMNAS).ajustar(np.concatenate(ent["x"]), videos_ent)
    norm_c = Normalizador(CONTEXTO).ajustar(np.concatenate(ent["c"]), videos_ent)
    os.makedirs(salida, exist_ok=True)
    os.makedirs(resumen, exist_ok=True)
    norm_x.guardar(os.path.join(resumen, "normalizacion.json"))
    norm_c.guardar(os.path.join(resumen, "normalizacion_contexto.json"))
    filas = []
    for c in conjuntos:
        e = crudo[c]
        largos = np.array(e["largo"], np.int64)
        datos = {"x": norm_x.transformar(np.concatenate(e["x"])).astype(np.float32),
                 "c": norm_c.transformar(np.concatenate(e["c"])).astype(np.float32)}
        for k in ["dt", "t", "nivel", "riesgo", "mascara", "tau", "tau_mascara", "con_larga", "sin_tray"]:
            datos[k] = np.concatenate(e[k])
        datos["seq_inicio"] = np.concatenate([[0], np.cumsum(largos)]).astype(np.int64)
        datos["seq_archivo"] = np.array(e["archivo"], dtype=str)
        datos["seq_tramo"] = np.array(e["tramo"], np.int32)
        datos["seq_ref_humano"] = np.array(e["ref"], np.int8)
        vent = [(n, i, j) for n, largo in enumerate(largos) for i, j in ventanas_de(int(largo), a.ventana, a.paso_ventana)]
        datos["ventanas"] = np.array(vent, np.int64).reshape(-1, 3)
        datos["columnas_x"] = np.array(COLUMNAS, dtype=str)
        datos["columnas_c"] = np.array(CONTEXTO, dtype=str)
        np.savez_compressed(os.path.join(salida, f"{c}.npz"), **datos)
        m = datos["mascara"]
        filas.append({"conjunto": c, "videos": len(set(e["archivo"])), "secuencias": len(largos), "fotogramas": int(largos.sum()),
                      "tramo_util": int(m.sum()), "niveles": [int((m & (datos["nivel"] == k)).sum()) for k in range(3)],
                      "sin_trayectoria": int(datos["sin_tray"].sum()), "tau": int((datos["tau_mascara"] == 1).sum()), "ventanas": len(vent)})
        print(f"{c}: {filas[-1]['videos']} videos | {len(largos)} secuencias | {int(largos.sum())} fotogramas | {len(vent)} ventanas", flush=True)
    return norm_x, filas


def comparar_control(salida, resumen, conjuntos):
    iguales = {}
    for c in conjuntos:
        x, y = np.load(os.path.join(salida, f"{c}.npz")), np.load(os.path.join("runs_fuego", "escena_v2", f"{c}.npz"))
        claves = sorted(x.files)
        iguales[c] = claves == sorted(y.files) and all(np.array_equal(x[k], y[k]) for k in claves)
    for n in ("normalizacion.json", "normalizacion_contexto.json"):
        x = json.load(open(os.path.join(resumen, n), encoding="utf-8"))
        y = json.load(open(os.path.join("resultados", "escena_v2", n), encoding="utf-8"))
        iguales[n] = x == y
    return iguales


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--particion", default=os.path.join("resultados", "v2", "particion", "particion.csv"))
    p.add_argument("--metas", default=os.path.join("resultados", "v2", "particion", "metas.csv"))
    p.add_argument("--fuente", default="ia")
    p.add_argument("--detecciones", choices=["alta", "seguimiento"], default="alta")
    p.add_argument("--edad_min", type=float, default=1.0)
    p.add_argument("--min_larga", type=int, default=10)
    p.add_argument("--min_fotogramas", type=int, default=10)
    p.add_argument("--ventana", type=int, default=300)
    p.add_argument("--paso_ventana", type=int, default=150)
    p.add_argument("--salida", default=os.path.join("datos_ampliacion", "escena_v2"))
    p.add_argument("--resumen", default=os.path.join("resultados", "v2", "escena"))
    p.add_argument("--control", default="")
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    a = p.parse_args()

    if a.control:
        revisar_memoria("vectores (control)", a.min_libre_gb, os.path.join("resultados", "v2", "ajuste", "memoria.jsonl"))
        particion = {r["archivo"]: r for r in leer_csv(os.path.join("resultados", "particion", "particion.csv"))}
        carpeta_de = {v: os.path.join("runs_fuego", "descriptores_v3") for v in particion}
        crudo, _, _ = construir(particion, os.path.join("resultados", "particion", "metas.csv"), carpeta_de, CONJUNTOS, a)
        guardar(crudo, CONJUNTOS, a.control, a.control, a)
        iguales = comparar_control(a.control, a.control, CONJUNTOS)
        print("control contra runs_fuego/escena_v2 y resultados/escena_v2: " + " | ".join(f"{k} {'igual' if v else 'distinto'}" for k, v in iguales.items()))
        return

    revisar_memoria("vectores", a.min_libre_gb, os.path.join("resultados", "v2", "ajuste", "memoria.jsonl"))
    inicio = time.time()
    particion = {r["archivo"]: r for r in leer_csv(a.particion)}
    carpeta_de = {v: r["carpeta_descriptores"].replace("/", os.sep) for v, r in particion.items()}
    crudo, filas_video, cortas = construir(particion, a.metas, carpeta_de, CONJUNTOS, a)
    norm_x, filas = guardar(crudo, CONJUNTOS, a.salida, a.resumen, a)
    segundos = time.time() - inicio
    with open(os.path.join(a.resumen, "videos.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_VIDEOS)
        w.writeheader()
        w.writerows(filas_video)
    origen = {"actual": 0, "ampliacion": 0}
    for v in norm_x.videos:
        origen[particion[v]["origen_datos"]] += 1
    L = ["# fase 3, paso 4.1: vectores de escena de la particion v2", "",
         "generado por `python resultados/v2/vectores_v2.py`. solo entrenamiento, validacion y calibracion; las dos pruebas no se procesaron.", "",
         "- misma construccion que `escena_v2.py` (que no se modifico): `vector_escena.VectorEscena`, detecciones a confianza 0.25, edad minima 1.0 s, "
         f"trayectoria larga de al menos 10 fotogramas, tramos de menos de {a.min_fotogramas} fotogramas descartados, ventanas de {a.ventana} "
         f"con paso {a.paso_ventana}.",
         "- descriptores leidos de `runs_fuego/descriptores_v3` (videos de la particion actual) y `datos_ampliacion/descriptores_v3` (videos nuevos), "
         "segun la columna `carpeta_descriptores` de `resultados/v2/particion/particion.csv`.",
         f"- normalizacion (recorte en los percentiles 1 y 99 y estandarizacion) ajustada solo con el entrenamiento nuevo: {norm_x.n_filas} fotogramas de "
         f"{len(norm_x.videos)} videos ({origen['actual']} de la particion actual y {origen['ampliacion']} nuevos).",
         f"- tramos descartados por cortos: {cortas}.",
         f"- tiempo: {segundos / 60:.1f} min.", "",
         "| conjunto | videos | secuencias | fotogramas | dentro del tramo util | controlado | incipiente | incontrolado | sin trayectoria | con tau por cambio | ventanas |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in filas:
        L.append(f"| {f['conjunto']} | {f['videos']} | {f['secuencias']} | {f['fotogramas']} | {f['tramo_util']} | " + " | ".join(map(str, f["niveles"])) +
                 f" | {f['sin_trayectoria']} | {f['tau']} | {f['ventanas']} |")
    L.append("")
    with open(os.path.join(a.resumen, "resumen.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(a.resumen, "resumen.json"), "w", encoding="utf-8") as f:
        json.dump({"filas": filas, "cortas": cortas, "segundos": segundos, "normalizacion_filas": norm_x.n_filas,
                   "normalizacion_videos": len(norm_x.videos), "normalizacion_por_origen": origen}, f, indent=1)
    print(f"datos en {a.salida} | resumen en {a.resumen} | {segundos / 60:.1f} min")


if __name__ == "__main__":
    main()
