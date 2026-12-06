import os
import re
import sys
import json
import argparse

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(RAIZ)

import numpy as np

import analisis_ajuste as A

NIVELES = ["controlado", "incipiente", "incontrolado"]


def estimados(ev, p1, p2, u1=0.5, u2=0.5):
    arriba = p1 > u1
    crudo_total = arriba.astype(np.int64) + (arriba & (p2 > u2)).astype(np.int64)
    salida = []
    for d in ev.partes:
        if d["vacio"]:
            salida.append(np.zeros_like(d["real"]))
            continue
        nivel = A.histeresis_rapida(crudo_total[d["sel"]], d["inicio"], d["activo"])
        votos = np.bincount(d["inv"] * 3 + nivel, minlength=d["n_seg"] * 3).reshape(d["n_seg"], 3)
        est_seg = 2 - np.argmax(votos[:, ::-1] == votos.max(1, keepdims=True), axis=1)
        salida.append(np.where(d["hay"], est_seg[d["pos"]], 0))
    return salida


def sin_trayectoria_por_segundo(ev, sin_tray):
    salida = []
    for d in ev.partes:
        if d["vacio"]:
            salida.append(np.full(len(d["real"]), 2))
            continue
        frac = np.bincount(d["inv"], weights=sin_tray[d["sel"]].astype(float), minlength=d["n_seg"]) / np.bincount(d["inv"], minlength=d["n_seg"])
        salida.append(np.where(d["hay"], (frac[d["pos"]] >= 0.5).astype(int), 2))
    return salida


def conf(real, est, k=3):
    m = np.zeros((k, k), np.int64)
    np.add.at(m, (real, est), 1)
    return m


def f1s(m):
    tp = np.diag(m).astype(float)
    den = m.sum(0) + m.sum(1)
    f = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return f


def matriz_md(ruta, titulo):
    texto = open(ruta, encoding="utf-8").read()
    i = texto.index(titulo)
    filas = []
    for linea in texto[i:].splitlines():
        m = re.match(r"\|\s*(controlado|incipiente|incontrolado)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", linea)
        if m:
            filas.append([int(m.group(k)) for k in (2, 3, 4)])
        if len(filas) == 3:
            break
    return np.array(filas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--salida", default=os.path.join("resultados", "v2", "ajuste", "diagnostico_f1.md"))
    a = p.parse_args()
    eleccion = A.leer_json(os.path.join(A.SALIDA, "eleccion.json"))
    verdad = A.verdad_de(A.METAS_V2)
    val = np.load(A.DATOS_VAL)
    base = A.cargar_salidas(os.path.join(A.PESOS, f"{eleccion['gru']['config']}_s42", "salidas_validacion.npz"))
    if not np.array_equal(base["t"], val["t"]):
        raise SystemExit("las salidas no estan en el orden de validacion.npz")
    ev = A.Evaluador(base["t"], base["archivo"], verdad)
    reales = [d["real"] for d in ev.partes]
    real_todo = np.concatenate(reales)
    traj = sin_trayectoria_por_segundo(ev, val["sin_tray"])
    traj_todo = np.concatenate(traj)
    res = {"segundos_por_clase": np.bincount(real_todo, minlength=3).tolist(),
           "videos_con_clase": [int(sum((r == k).any() for r in reales)) for k in range(3)],
           "segundos_sin_trayectoria_por_clase": [int(((real_todo == k) & (traj_todo == 1)).sum()) for k in range(3)],
           "segundos_sin_fotogramas_por_clase": [int(((real_todo == k) & (traj_todo == 2)).sum()) for k in range(3)], "modelos": {}}
    for m in A.MODELOS:
        cfg = eleccion[m]["config"]
        filas = []
        for s in A.SEMILLAS:
            d = A.cargar_salidas(os.path.join(A.PESOS, f"{cfg}_s{s}", "salidas_validacion.npz"))
            est = estimados(ev, d["p1"], d["p2"])
            e_todo = np.concatenate(est)
            c3 = conf(real_todo, e_todo)
            c2 = conf((real_todo > 0).astype(int), (e_todo > 0).astype(int), 2)
            con = traj_todo == 0
            c_con, c_sin = conf(real_todo[con], e_todo[con]), conf(real_todo[~con], e_todo[~con])
            vr = np.array([r.max() for r in reales])
            ve = np.array([e.max() for e in est])
            cv = conf(vr, ve)
            cv2 = conf((vr > 0).astype(int), (ve > 0).astype(int), 2)
            filas.append({"conf": c3, "f1": f1s(c3), "f1_bin": f1s(c2), "f1_con": f1s(c_con), "f1_sin": f1s(c_sin), "seg_con": int(con.sum()),
                          "f1_video": f1s(cv), "exactitud_video": float(np.trace(cv) / cv.sum()), "f1_video_bin": f1s(cv2),
                          "exactitud_video_bin": float(np.trace(cv2) / cv2.sum())})
        conf_media = np.mean([f["conf"] for f in filas], 0)
        res["modelos"][m] = {"config": cfg,
                             "f1_macro": [float(np.mean([f["f1"].mean() for f in filas])), float(np.std([f["f1"].mean() for f in filas]))],
                             "f1_clase": np.mean([f["f1"] for f in filas], 0).tolist(),
                             "recall_por_fila": (conf_media / conf_media.sum(1, keepdims=True)).tolist(),
                             "f1_macro_binario": [float(np.mean([f["f1_bin"].mean() for f in filas])), float(np.std([f["f1_bin"].mean() for f in filas]))],
                             "f1_propagacion": float(np.mean([f["f1_bin"][1] for f in filas])),
                             "f1_macro_con_trayectoria": float(np.mean([f["f1_con"].mean() for f in filas])),
                             "f1_macro_sin_trayectoria": float(np.mean([f["f1_sin"].mean() for f in filas])),
                             "f1_clase_con_trayectoria": np.mean([f["f1_con"] for f in filas], 0).tolist(),
                             "f1_macro_video": [float(np.mean([f["f1_video"].mean() for f in filas])), float(np.std([f["f1_video"].mean() for f in filas]))],
                             "exactitud_video": float(np.mean([f["exactitud_video"] for f in filas])),
                             "f1_macro_video_binario": float(np.mean([f["f1_video_bin"].mean() for f in filas])),
                             "exactitud_video_binario": float(np.mean([f["exactitud_video_bin"] for f in filas]))}
    techo = {}
    for nombre, ruta, titulo in [("nivel inicial, 40 videos (comparacion_humano_ia.md)", os.path.join("resultados", "comparacion_humano_ia.md"), "### nivel inicial"),
                                 ("nivel maximo, 40 videos (comparacion_humano_ia.md)", os.path.join("resultados", "comparacion_humano_ia.md"), "### nivel maximo del video"),
                                 ("nivel inicial, 29 videos con cambios (validacion_cambios.md)", os.path.join("resultados", "validacion_cambios.md"), "**Sin los descartados (29 videos):**")]:
        mm = matriz_md(ruta, titulo)
        f = f1s(mm)
        presentes = (mm.sum(0) + mm.sum(1)) > 0
        techo[nombre] = {"matriz": mm.tolist(), "f1_clase": f.tolist(), "f1_macro": float(f[presentes].mean()), "exactitud": float(np.trace(mm) / mm.sum())}
    res["humano_contra_ia"] = techo
    with open(a.salida.replace(".md", ".json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    L = ["# diagnostico del f1 macro en validacion (fase 3, paso 4)", "",
         f"solo validacion ({len(ev.videos)} videos con fuego, metas v2) y las configuraciones elegidas del paso 4, 5 semillas, umbrales 0.5 e histeresis de 2 s. "
         "ninguna prueba se uso. generado con `python resultados/v2/diagnostico_f1.py`.", "",
         "## 1. cuanto hay de cada clase", "",
         "| | controlado | incipiente | incontrolado |", "|---|---|---|---|",
         "| segundos | " + " | ".join(str(x) for x in res["segundos_por_clase"]) + " |",
         "| videos que la tienen | " + " | ".join(str(x) for x in res["videos_con_clase"]) + " |",
         "| segundos sin trayectoria de fuego (mayoria de fotogramas) | " + " | ".join(str(x) for x in res["segundos_sin_trayectoria_por_clase"]) + " |",
         "| segundos sin ningun fotograma procesado | " + " | ".join(str(x) for x in res["segundos_sin_fotogramas_por_clase"]) + " |", "",
         "## 2. f1 por clase y a donde van los segundos de cada clase (media de 5 semillas)", "",
         "| modelo | f1 macro | f1 ctrl / inc / incontr. | incipiente predicho como ctrl / inc / incontr. | controlado predicho como ctrl / inc / incontr. | incontrolado predicho como ctrl / inc / incontr. |",
         "|---|---|---|---|---|---|"]
    for m, x in res["modelos"].items():
        r = x["recall_por_fila"]
        L.append(f"| {m} | {x['f1_macro'][0]:.3f} +- {x['f1_macro'][1]:.3f} | " + " / ".join(f"{v:.3f}" for v in x["f1_clase"]) + " | "
                 + " / ".join(f"{100 * v:.0f} %" for v in r[1]) + " | " + " / ".join(f"{100 * v:.0f} %" for v in r[0]) + " | "
                 + " / ".join(f"{100 * v:.0f} %" for v in r[2]) + " |")
    L += ["", "## 3. la misma salida medida de otras formas (media de 5 semillas)", "",
          "| modelo | f1 macro 3 clases por segundo | binario por segundo: f1 macro (controlado contra propagacion) | f1 de propagacion | por video, nivel maximo: f1 macro / exactitud | por video, hay propagacion: f1 macro / exactitud | f1 macro en segundos con trayectoria / sin trayectoria |",
          "|---|---|---|---|---|---|---|"]
    for m, x in res["modelos"].items():
        L.append(f"| {m} | {x['f1_macro'][0]:.3f} | {x['f1_macro_binario'][0]:.3f} | {x['f1_propagacion']:.3f} | {x['f1_macro_video'][0]:.3f} / {x['exactitud_video']:.3f} | "
                 f"{x['f1_macro_video_binario']:.3f} / {x['exactitud_video_binario']:.3f} | {x['f1_macro_con_trayectoria']:.3f} / {x['f1_macro_sin_trayectoria']:.3f} |")
    L += ["", "propagacion = incipiente o incontrolado (definicion de la tesis). por video: nivel maximo de la referencia contra nivel maximo predicho en los mismos segundos.", "",
          "## 4. acuerdo entre etiquetas humanas y de la ia (reportes ya existentes, sin modelos)", "",
          "| comparacion | exactitud | f1 ctrl / inc / incontr. | f1 macro (clases presentes) |", "|---|---|---|---|"]
    for n, t in techo.items():
        L.append(f"| {n} | {t['exactitud']:.3f} | " + " / ".join(f"{v:.3f}" for v in t["f1_clase"]) + f" | {t['f1_macro']:.3f} |")
    L += ["", "- en los cambios de nivel marcados por los dos (validacion_cambios.md): mediana del error absoluto 31.82 s; dentro de 5 s solo 4 de 18.", ""]
    with open(a.salida, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"listo: {a.salida}", flush=True)


if __name__ == "__main__":
    main()
