import os
import sys
import json
import argparse

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import numpy as np

ABLACIONES = os.path.join("resultados", "v2", "ablaciones", "resultados.json")
ROBUSTEZ = os.path.join("resultados", "v2", "robustez", "resultados.json")
FIGLIB = os.path.join("resultados", "v2", "figlib", "resumen.json")
DIAGNOSTICO = os.path.join("resultados", "v2", "figlib", "diagnostico_dt.json")
SALIDA = os.path.join("resultados", "v2", "tesis")
PRUEBAS = ["anterior_limpia", "nueva"]
TITULO = {"anterior_limpia": "Prueba anterior sin fuga", "nueva": "Prueba nueva"}
CORTO = {"anterior_limpia": "anterior sin fuga", "nueva": "nueva"}
FILAS_ABLACION = [("sin_camara", "a. Sin contexto de c\u00e1mara en la compuerta"), ("dt_constante", "b. $dt$ constante de 0{,}1 s"),
                  ("sin_compuerta", "c. Sin compuerta"), ("umbral_fijo", "d. Umbral de alerta fijo 0{,}5"), ("sin_deteccion", "e. Sin detecci\u00f3n (d1)"),
                  ("sin_tamano", "e. Sin tama\u00f1o y crecimiento (d2 a d4)"), ("sin_posicion", "e. Sin posici\u00f3n y movimiento (d5 a d7)"),
                  ("sin_tiempo", "e. Sin comportamiento en el tiempo (d8 y d9)"), ("sin_humo", "e. Sin humo (d10 a d12)"), ("sin_escena", "e. Sin escena (d13)"),
                  ("sin_detecciones_fotograma", "e. Sin estad\u00edsticas de detecci\u00f3n del fotograma")]
MODELOS_ABLACION = [("gru", "GRU"), ("cfc", "CfC")]
MODELOS = ["cfc", "gru", "lstm", "mamba"]
FRACCIONES = [("completa", 0), ("quitar_25", 25), ("quitar_50", 50), ("quitar_75", 75)]


def leer_json(ruta):
    if not os.path.exists(ruta):
        raise SystemExit(f"falta {ruta}; corre primero el script que lo genera")
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def ic_tex(v):
    from tablas_latex import num
    return f"[{num(v[0])}; {num(v[1])}]"


def cuadro_5_6():
    from tablas_latex import tabular, num, pm
    r = leer_json(ABLACIONES)
    if r["ensayo"] or not all(x["igual"] for x in r["controles"]["completo_contra_metricas_v2"].values()):
        raise SystemExit("las ablaciones son un ensayo o no pasaron el control contra metricas.json")
    comp = {(c["prueba"], c["modelo"], c["variante"]): c for c in r["comparaciones"] if c["metrica"] == "f1"}
    if len(comp) != r["holm"]["comparaciones"]:
        raise SystemExit("el numero de comparaciones no coincide con la familia de holm")
    columnas = [(p, m) for m, _ in MODELOS_ABLACION for p in PRUEBAS]
    encabezados = ["Variante"] + [f"{e} {CORTO[p]}" for m, e in MODELOS_ABLACION for p in PRUEBAS]
    filas = [["Sistema completo (F1)"] + [pm(*r["completo"][f"{p}|{m}"]["f1"]) for p, m in columnas]]
    for v, texto in FILAS_ABLACION:
        if v == "umbral_fijo":
            filas.append([texto] + ["0{,}000"] * len(columnas))
            continue
        celdas = []
        for p, m in columnas:
            c = comp[(p, m, v)]
            celdas.append(f"{num(c['punto'], 3, True)} {ic_tex(c['ic'])}" + ("$^{*}$" if c["significativa_holm"] else ""))
        filas.append([texto] + celdas)
    ruta = tabular(os.path.join(SALIDA, "cuadro_5_6.tex"), encabezados, filas)
    sig = [f"{c['modelo']} {CORTO[c['prueba']]} {c['variante']} {c['punto']:+.3f} (p holm {c['p_holm']:.4f})" for c in comp.values() if c["significativa_holm"]]
    print(f"cuadro 5.6: {ruta} | holm {r['holm']['significativas']} de {r['holm']['comparaciones']}: {'; '.join(sig)}", flush=True)
    return ruta


def figura_5_2(ancho_cm, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import figuras_tesis_cap5 as ft
    import evaluacion_cap5 as ev
    r = leer_json(ROBUSTEZ)
    if r["ensayo"] or not all(x["igual"] for x in r["controles"]["completa_contra_metricas_v2"].values()):
        raise SystemExit("la robustez es un ensayo o no paso el control contra metricas.json")
    ft.estilo("STIXGeneral", 9.5)
    x = [q for _, q in FRACCIONES]
    valores = [r["nivel"][f"{p}|{m}|{fr}"]["f1"][0] + s * r["nivel"][f"{p}|{m}|{fr}"]["f1"][1] for p in PRUEBAS for m in MODELOS for fr, _ in FRACCIONES
               for s in (-1, 1)]
    lo, hi = np.floor(min(valores) * 50) / 50, np.ceil(max(valores) * 50) / 50
    fig, ejes = plt.subplots(1, 2, figsize=(ancho_cm / 2.54, 3.0), sharey=True)
    for eje, p in zip(ejes, PRUEBAS):
        ft.limpiar(eje)
        for m in MODELOS:
            ys = np.array([r["nivel"][f"{p}|{m}|{fr}"]["f1"][0] for fr, _ in FRACCIONES])
            sd = np.array([r["nivel"][f"{p}|{m}|{fr}"]["f1"][1] for fr, _ in FRACCIONES])
            eje.fill_between(x, ys - sd, ys + sd, color=ev.COLOR[m], alpha=0.13, linewidth=0, zorder=1)
            eje.plot(x, ys, color=ev.COLOR[m], linewidth=1.8, marker=ev.MARCA[m], markersize=5, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
            print(f"figura 5.2 {p} {m}: " + ", ".join(f"{q} % {v:.3f}" for q, v in zip(x, ys)), flush=True)
        eje.set_ylim(lo, hi)
        eje.set_xticks(x)
        eje.set_xticklabels([f"{q} %" for q in x])
        eje.set_xlabel("fotogramas quitados")
        eje.set_title(TITULO[p], loc="left", color=ft.TINTA)
        ft.coma(eje, "y")
    ejes[0].set_ylabel("F1 macro")
    fig.legend(handles=[ft.manija(m) for m in MODELOS], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=1.5)
    rutas = [os.path.join(SALIDA, "figura_5_2.pdf"), os.path.join(SALIDA, "figura_5_2.png")]
    fig.savefig(rutas[0], facecolor="white")
    fig.savefig(rutas[1], dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"figura 5.2: {', '.join(rutas)} | holm {r['holm']['significativas']} de {r['holm']['comparaciones']}", flush=True)
    return rutas


def pct_pm(xs):
    from tablas_latex import num, pct
    xs = np.array(xs, float)
    if len(xs) == 1 or xs.std() == 0:
        return pct(float(xs.mean()))
    return f"{num(100.0 * xs.mean(), 1)}\\,\\% $\\pm$ {num(100.0 * xs.std(), 1)}"


def texto_tabular(encabezados, filas):
    import tempfile
    from tablas_latex import tabular
    with tempfile.TemporaryDirectory() as tmp:
        with open(tabular(os.path.join(tmp, "t.tex"), encabezados, filas), encoding="utf-8") as f:
            return f.read()


def cuadro_5_8():
    from tablas_latex import num, miles
    r = leer_json(FIGLIB)
    if not r["control_detector_contra_cap5"]["igual"] or not r["control_vivo"]["igual"]:
        raise SystemExit("figlib no paso sus controles")
    import evaluacion_cap5 as ev
    filas = []
    for m in MODELOS:
        x = r["por_modelo"][m]
        con_alerta = sum(1 for a, b in zip(x["fa_antes"], x["alerta_despues"]) if a > 0 or b > 0)
        mins = [v for v in x["minutos_mediana"] if v is not None]
        filas.append([ev.NOMBRE[m], f"{con_alerta} de {len(x['fa_antes'])}", pct_pm(x["fa_antes"]), pct_pm(x["alerta_despues"]),
                      num(float(np.mean(mins)), 1) if mins else "--"])
    x = r["por_modelo"]["regla_humo"]
    filas.append(["Regla de humo en 2 im\u00e1genes seguidas", "--", pct_pm(x["fa_antes"]), pct_pm(x["alerta_despues"]),
                  num(x["minutos_mediana"][0], 1) if x["minutos_mediana"][0] is not None else "--"])
    encabezados = ["Modelo", "Corridas con alguna alerta", "Falsas alarmas antes de la aparici\u00f3n del humo",
                   "Secuencias con alerta despu\u00e9s de la aparici\u00f3n", "Minutos hasta la primera alerta (mediana)"]
    alertas = texto_tabular(encabezados, filas)
    det = []
    for col, nombre, tam in (("humo_conf_640", "Humo", "640"), ("fuego_conf_640", "Fuego", "640"), ("humo_conf_1280", "Humo (diagn\u00f3stico)", "1280")):
        for u in ("0.25", "0.1"):
            d = r["detector"][f"{col}|{u}"]
            pos = d["tp"] + d["fn"]
            if d["tp"] < 20:
                rec = f"{num(d['recall'])} ({d['tp']} de {miles(pos)})"
                pre = f"{d['tp']} de {d['tp'] + d['fp']}"
            else:
                rec = f"{num(d['recall'])} {ic_tex(d['recall_ic'])}"
                pre = f"{num(d['precision'])} {ic_tex(d['precision_ic'])}"
            det.append([nombre, tam, num(float(u), 2), rec, pre])
    detector = texto_tabular(["Detector", "Imagen", "Confianza", "Recall [IC 95\\,\\%]", "Precisi\u00f3n [IC 95\\,\\%]"], det)
    texto = ("{\\small (a) Alertas del sistema en las secuencias de FIgLib}\\par\\smallskip\n" + alertas + "\\par\\medskip\n"
             + "{\\small (b) Detector por imagen}\\par\\smallskip\n" + detector)
    ruta = os.path.join(SALIDA, "cuadro_5_8.tex")
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        f.write(texto)
    print(f"cuadro 5.8: {ruta} (dos tabular: alertas y detector; cuadro_5_8_detector.tex ya no se genera)", flush=True)
    return [ruta]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ancho_cm", type=float, default=16.0)
    p.add_argument("--dpi", type=int, default=150)
    a = p.parse_args()
    os.makedirs(SALIDA, exist_ok=True)
    archivos = [cuadro_5_6()] + figura_5_2(a.ancho_cm, a.dpi) + cuadro_5_8()
    print("archivos: " + ", ".join(x.replace(os.sep, "/") for x in archivos), flush=True)


if __name__ == "__main__":
    main()
