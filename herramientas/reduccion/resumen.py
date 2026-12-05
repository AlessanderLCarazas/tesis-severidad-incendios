import os
import sys
import glob
import json
import hashlib
import argparse

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from comun import RAIZ, SALIDA, SR, leer_json

os.chdir(RAIZ)
AZUL, NARANJA, TINTA, TENUE = "#2a78d6", "#eb6834", "#222222", "#6b6b6b"


def f(x, d=1):
    return SR if x is None else f"{x:.{d}f}"


def cargar():
    det = sorted((leer_json(p) for p in glob.glob(os.path.join(SALIDA, "detector", "img*.json"))), key=lambda r: -r["imgsz"])
    vid = leer_json(os.path.join(SALIDA, "videos", "tabla.json"))
    cfc = [leer_json(p) for p in sorted(glob.glob(os.path.join(SALIDA, "cfc", "*.json")))]
    cfc = sorted(cfc, key=lambda r: (r["dispositivo"] != "cpu", r["lote"]))
    return det, vid, cfc


def caches():
    antes = leer_json(os.path.join(SALIDA, "detector", "caches_antes.json")) or {}
    iguales = 0
    for p, (h, *_resto) in antes.items():
        if os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == h:
            iguales += 1
    return iguales, len(antes)


def tablas(det, vid, cfc):
    L = ["# reduccion del tamano de imagen: tablas", "", "generado por `python herramientas/reduccion/resumen.py`. solo validacion; la prueba no se uso.", ""]
    if det:
        base = det[0]
        sub = leer_json(os.path.join(SALIDA, "detector", "subconjunto.json"))
        iguales, total = caches()
        L += ["## a. detector (yolov8s desde coco, 3 epocas)", "",
              f"entrenamiento con {sub['elegidas']} de {sub['imagenes_entrenamiento']} imagenes ({100 * sub['fraccion']:g} %, semilla {sub['semilla']}); "
              f"evaluacion de `last.pt` en las {sub['val_eval']} imagenes de `FASDD_yolo/images/val_mini5000`, con el mismo imgsz del entrenamiento. "
              f"lote 8, 2 workers, amp. caches de etiquetas de `FASDD_yolo` sin cambios: {iguales} de {total}.", "",
              "| reduccion | imgsz | s por epoca | s de entrenamiento (3 epocas) | s de validacion (5000) | map50 fuego | map50 humo | map50 | map50-95 | memoria gpu max (mib) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in det:
            L.append(f"| {r['reduccion']:.1f} | {r['imgsz']} | {f(r['s_por_epoca_media'])} | {f(r['s_entrenamiento_total'])} | {f(r['s_validacion_5000'])} | "
                     f"{f(r['map50_fuego'], 3)} | {f(r['map50_humo'], 3)} | {f(r['map50'], 3)} | {f(r['map50_95'], 3)} | "
                     f"{f(r['memoria_gpu_reservada_max_mib_entrenamiento'], 0)} |")
        L += ["", "| reduccion | ahorro de tiempo por epoca contra 640 | cambio de map50 fuego | cambio de map50 humo |", "|---|---|---|---|"]
        for r in det:
            ahorro = 100 * (1 - r["s_por_epoca_media"] / base["s_por_epoca_media"])
            L.append(f"| {r['reduccion']:.1f} | {ahorro:.0f} % | {r['map50_fuego'] - base['map50_fuego']:+.3f} | {r['map50_humo'] - base['map50_humo']:+.3f} |")
        L.append("")
    if vid:
        filas = vid["filas"]
        base = filas[0]
        L += ["## b. procesamiento de videos (etapas 1 a 4, mas modelo y decision)", "",
              f"{len(vid['videos'])} videos de validacion; `cv2.resize` del fotograma al leerlo (incluido en la lectura); yolo con imgsz 640 como en el sistema. "
              "ms por fotograma procesado (muestreo a 10 fps). detecciones: suma en todos los fotogramas, a confianza 0.25 (la del vector de escena) y 0.1 "
              "(la del seguimiento). diferencia del vector de escena: media del valor absoluto de la diferencia de los 34 valores normalizados, fotograma a "
              "fotograma, contra r = 1.0. f1 macro por segundo con la referencia de la ia, media de las 3 cfc congeladas (s42, s43, s44).", "",
              "| video | resolucion | duracion (s) | tipo |", "|---|---|---|---|"]
        L += [f"| {v['archivo']} | {v['resolucion']} | {float(v['duracion_s']):.1f} | {v['tipo']} |" for v in vid["videos"]]
        L += ["", "| reduccion | ms lectura | ms camara | ms yolo | ms total | det fuego (0.25) | det humo (0.25) | det fuego (0.1) | det humo (0.1) | "
                  "dif media del vector | f1 macro cfc |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in filas:
            L.append(f"| {r['reduccion']:.1f} | {f(r['ms_lectura'])} | {f(r['ms_camara'])} | {f(r['ms_yolo'])} | {f(r['ms_total'])} | "
                     f"{r['det_fuego_conf025']} | {r['det_humo_conf025']} | {r['det_fuego_conf01']} | {r['det_humo_conf01']} | "
                     f"{f(r['dif_media_vector'], 4)} | {f(r['f1_media'], 3)} |")
        L += ["", "| reduccion | ms seguimiento | ms descriptores | ms vector | ms modelo | ms decision | f1 por semilla (s42 / s43 / s44) | tramos |",
              "|---|---|---|---|---|---|---|---|"]
        for r in filas:
            L.append(f"| {r['reduccion']:.1f} | {f(r['ms_seguimiento'], 2)} | {f(r['ms_descriptores'], 2)} | {f(r['ms_vector'], 2)} | {f(r['ms_modelo'], 2)} | "
                     f"{f(r['ms_decision'], 3)} | " + " / ".join(f"{x:.3f}" for x in r["f1_por_semilla"].values()) + f" | {r['tramos']} |")
        L += ["", "control a r = 1.0 (f1 en vivo contra el f1 con las salidas congeladas de validacion, mismos 10 videos):", ""]
        L += [f"- {c}: congeladas {x['congelada']:.4f}, en vivo {x['vivo_r1']:.4f}" for c, x in vid["control_r1_contra_congeladas"].items()]
        L += [f"- fotogramas: {vid['fotogramas_congelados']} en las salidas congeladas y {base['fotogramas']} en vivo.", ""]
    if cfc:
        L += ["## c. cfc rapida (3 epocas, sin guardar pesos)", "",
              "mismo bucle que `entrenar_cap5.py` (tasa 1e-3, factor de incipiente 1.0, 64 unidades, semilla 42) con los datos actuales "
              "(`runs_fuego/escena_v2`). tiempo total = carga de datos + 3 epocas de entrenamiento + validacion en cada epoca. "
              "f1 macro de escena por segundo en validacion.", "",
              "| dispositivo | lote | pasos por epoca | s de entrenamiento | s de validacion | s total | f1 macro (epoca 3) | f1 macro (mejor de 3) | memoria gpu max (mib) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in cfc:
            disp = r["dispositivo"] + (f" ({r['hilos_cpu']} hilos)" if r["dispositivo"] == "cpu" else "")
            L.append(f"| {disp} | {r['lote']} | {r['pasos_por_epoca']} | {f(r['s_entrenamiento'])} | {f(r['s_validacion'])} | {f(r['s_total'])} | "
                     f"{f(r['f1_ultima_epoca'], 3)} | {f(r['f1_mejor_epoca'], 3)} | {f(r['memoria_gpu_reservada_max_mib'], 0)} |")
        L.append("")
    mem = os.path.join(SALIDA, "memoria.jsonl")
    if os.path.exists(mem):
        L += ["## memoria antes de cada prueba con gpu", "", "| prueba | memoria comprometida libre (gb) | gpu libre (mib) |", "|---|---|---|"]
        for linea in open(mem, encoding="utf-8"):
            m = json.loads(linea)
            L.append(f"| {m['prueba']} | {m['compromiso_libre_gb']} | {m['gpu_libre_mib']} |")
        L.append("")
    with open(os.path.join(SALIDA, "tablas.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def estilo(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bbbbbb")
    ax.tick_params(colors=TENUE, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def figura(vid, cfc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = ejes[0]
    estilo(ax)
    filas = vid["filas"]
    x = [r["ms_total"] for r in filas]
    y = [r["f1_media"] for r in filas]
    ax.plot(x, y, color=AZUL, linestyle="none", marker="o", markersize=9, markeredgecolor="white", markeredgewidth=2, zorder=3)
    for r in filas:
        ax.annotate(f"r = {r['reduccion']:.1f}", (r["ms_total"], r["f1_media"]), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8,
                    color=TENUE)
    ax.set_xlabel("ms por fotograma (sistema completo)", color=TINTA, fontsize=10)
    ax.set_ylabel("f1 macro por segundo (cfc congelada, 10 videos)", color=TINTA, fontsize=10)
    ax.set_title("b. videos: tiempo frente a f1 macro", loc="left", fontsize=11, color=TINTA)
    ax.margins(x=0.15, y=0.25)
    ax = ejes[1]
    estilo(ax)
    for disp, color in (("cpu", NARANJA), ("cuda", AZUL)):
        sub = sorted((r for r in cfc if r["dispositivo"] == disp), key=lambda r: r["lote"])
        if not sub:
            continue
        x = [r["s_total"] for r in sub]
        y = [r["f1_ultima_epoca"] for r in sub]
        ax.plot(x, y, color=color, linestyle="none", marker="o", markersize=9, markeredgecolor="white", markeredgewidth=2, label=disp, zorder=3)
        for r in sub:
            ax.annotate(f"{disp}, lote {r['lote']}", (r["s_total"], r["f1_ultima_epoca"]), xytext=(0, 10 if disp == "cuda" else -16),
                        textcoords="offset points", ha="center", fontsize=8, color=TENUE)
    ax.set_xlabel("segundos totales (carga + 3 epocas + validacion)", color=TINTA, fontsize=10)
    ax.set_ylabel("f1 macro en validacion (epoca 3)", color=TINTA, fontsize=10)
    ax.set_title("c. cfc rapida: tiempo frente a f1 macro", loc="left", fontsize=11, color=TINTA)
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.margins(x=0.15, y=0.25)
    fig.tight_layout()
    ruta = os.path.join(SALIDA, "figura_tiempo_resultado.png")
    fig.savefig(ruta, dpi=150)
    print(f"figura en {ruta}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sin_figura", action="store_true")
    p.add_argument("--solo_b_c", action="store_true")
    a = p.parse_args()
    det, vid, cfc = cargar()
    tablas([] if a.solo_b_c else det, vid, cfc)
    if not a.sin_figura and vid and cfc:
        figura(vid, cfc)


if __name__ == "__main__":
    main()
