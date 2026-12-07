import os
import sys
import csv
import json
import time
import argparse
from types import SimpleNamespace

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(RAIZ)

import numpy as np

MODELOS = ["gru", "lstm", "cfc", "mamba"]
SEMILLAS = [42, 43, 44, 45, 46]
FINAL = os.path.join("datos_ampliacion", "v2", "final", "corridas")
UMBRALES = os.path.join("resultados", "v2", "final", "umbrales.json")
NORM_X = os.path.join("resultados", "v2", "escena", "normalizacion.json")
NORM_C = os.path.join("resultados", "v2", "escena", "normalizacion_contexto.json")
CONFIG_CAP5 = os.path.join("resultados", "configuracion_final.json")
PARTICION = os.path.join("resultados", "v2", "particion", "particion.csv")
LISTA = os.path.join("resultados", "figlib", "muestra60_lista.csv")
DATOS = os.path.join("..", "FIgLib_piloto")
CAP5 = os.path.join("resultados", "figlib", "muestra60")
SALIDA = os.path.join("resultados", "v2", "figlib")
COLUMNAS_DETECTOR = ["desfase_s", "humo_visible", "humo_conf_640", "fuego_conf_640", "humo_conf_1280", "fuego_conf_1280", "tray_humo", "tray_fuego"]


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
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


def lista_modelos():
    u = leer_json(UMBRALES)
    return [{"nombre": f"{m}_s{s}", "modelo": m, "pesos": os.path.join(FINAL, f"{m}_s{s}", "final.pt"), "umbral": u[m]["por_semilla"][str(s)]["0.1"],
             "congelada": False} for m in MODELOS for s in SEMILLAS]


def preparar_sistema():
    from sistema import Sistema
    from salidas_congeladas import leer_config
    from normalizacion import Normalizador
    from figlib_muestra import modelos_vivo
    from evaluar_prueba_v2 import revisar_pesos
    control = revisar_pesos()
    print(f"pesos de los {control['pesos_iguales']} modelos finales y umbrales.json con el sha256 declarado", flush=True)
    config = leer_config(CONFIG_CAP5)
    if list(config["decision"]["umbral_coral"]) != [0.5, 0.5]:
        raise SystemExit("la decision no tiene los umbrales de coral 0.5 / 0.5")
    sistema = Sistema(config, [])
    lista = lista_modelos()
    sistema.modelos = modelos_vivo(lista, config, Normalizador.cargar(NORM_X), Normalizador.cargar(NORM_C))
    unidades = {m.nombre: m.unidad for m in sistema.modelos}
    if any(u != 1.0 for u in unidades.values()):
        raise SystemExit(f"unidad de dt distinta de 1 s: {unidades}")
    return sistema, lista


def video_control(a):
    if a.video:
        return a.video
    particion = leer_csv(PARTICION)
    z = np.load(os.path.join(FINAL, "gru_s42", "salidas_calibracion.npz"))
    cuenta = {v: int((z["archivo"] == v).sum()) for v in np.unique(z["archivo"])}
    candidatos = sorted((cuenta[r["archivo"]], r["archivo"]) for r in particion
                        if r["conjunto"] == "calibracion" and r["clase"] == "fuego" and cuenta.get(r["archivo"], 0) >= 200)
    return candidatos[0][1]


def modo_control(a):
    from comun import revisar_memoria
    revisar_memoria("control del sistema en vivo", a.min_libre_gb, os.path.join(SALIDA, "memoria.jsonl"))
    from sistema import recorrer
    from preprocesamiento import buscar_rutas
    nombre = video_control(a)
    rutas = buscar_rutas([os.path.join("real_video", "real_video", "fire"), os.path.join("real_video", "real_video", "non_fire")])
    sistema, lista = preparar_sistema()
    vivo = {c["nombre"]: {} for c in lista}
    t0 = time.time()
    for m, s in recorrer(sistema, rutas[nombre], nombre):
        for n, r in s["resultados"].items():
            vivo[n][round(float(m.t), 3)] = (r["p1"], r["p2"], r["riesgo"], r["tau"])
    seg = time.time() - t0
    resumen = {"video": nombre, "conjunto": "calibracion", "segundos": seg, "corridas": {}}
    peor = {"p1": 0.0, "p2": 0.0, "riesgo": 0.0, "tau": 0.0}
    for c in lista:
        z = np.load(os.path.join(FINAL, c["nombre"], "salidas_calibracion.npz"))
        sel = np.flatnonzero(z["archivo"] == nombre)
        faltan, d = 0, {"p1": 0.0, "p2": 0.0, "riesgo": 0.0, "tau": 0.0}
        for i in sel:
            clave = round(float(z["t"][i]), 3)
            if clave not in vivo[c["nombre"]]:
                faltan += 1
                continue
            for j, k in enumerate(("p1", "p2", "riesgo", "tau")):
                d[k] = max(d[k], abs(float(vivo[c["nombre"]][clave][j]) - float(z[k][i])))
        resumen["corridas"][c["nombre"]] = dict(d, fotogramas=int(len(sel)), sin_pareja=faltan)
        for k in peor:
            peor[k] = max(peor[k], d[k])
    resumen["dif_max"] = peor
    resumen["fotogramas"] = int(next(iter(resumen["corridas"].values()))["fotogramas"])
    resumen["sin_pareja"] = int(sum(x["sin_pareja"] for x in resumen["corridas"].values()))
    resumen["igual"] = resumen["sin_pareja"] == 0 and peor["p1"] < 1e-5 and peor["p2"] < 1e-5 and peor["riesgo"] < 1e-5 and peor["tau"] < 1e-2
    escribir_json(os.path.join(SALIDA, "control_vivo.json"), resumen)
    print(f"control en vivo con {nombre} ({resumen['fotogramas']} fotogramas en secuencias, {seg:.0f} s): dif max p1 {peor['p1']:.1e}, p2 {peor['p2']:.1e}, "
          f"riesgo {peor['riesgo']:.1e}, tau {peor['tau']:.1e} s | sin pareja {resumen['sin_pareja']} | {'bien' if resumen['igual'] else 'distinto'}", flush=True)
    if not resumen["igual"]:
        raise SystemExit("el sistema en vivo con los modelos nuevos no reproduce las salidas por lotes; no se evalua figlib")


def modo_evaluar(a):
    from comun import revisar_memoria
    import cv2
    from figlib_piloto import Muestra, leer_secuencia
    ctl = leer_json(os.path.join(SALIDA, "control_vivo.json"))
    if not (ctl and ctl.get("igual")):
        raise SystemExit("falta el control del sistema en vivo; corre primero el modo control (o el modo todo)")
    revisar_memoria("figlib con los modelos de la fase 3", a.min_libre_gb, os.path.join(a.salida, "memoria.jsonl"))
    sistema, lista = preparar_sistema()
    secuencias = [r["secuencia"] for r in leer_csv(a.lista) if r["estado"] == "aceptada"]
    ruta_img, ruta_seq = os.path.join(a.salida, "imagenes.csv"), os.path.join(a.salida, "secuencias.csv")
    hechas = {r["secuencia"] for r in leer_csv(ruta_seq)} if os.path.exists(ruta_seq) else set()
    if hechas and not os.path.exists(ruta_img):
        raise SystemExit(f"existe {ruta_seq} pero falta {ruta_img}; borra los dos y vuelve a correr")
    if os.path.exists(ruta_img):
        filas = [r for r in leer_csv(ruta_img) if r["secuencia"] in hechas]
        campos = list(leer_csv(ruta_img)[0].keys()) if filas else None
        if campos is not None:
            with open(ruta_img, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=campos)
                w.writeheader()
                w.writerows(filas)
        else:
            os.remove(ruta_img)
    campos_img = ["secuencia", "imagen", "k", "desfase_s", "humo_visible", "humo_conf_640", "fuego_conf_640", "humo_conf_1280", "fuego_conf_1280",
                  "tray_humo", "tray_fuego"] + [f"alerta_{c['nombre']}" for c in lista]
    os.makedirs(a.salida, exist_ok=True)
    nuevo_img, nuevo_seq = not os.path.exists(ruta_img), not os.path.exists(ruta_seq)
    f_img = open(ruta_img, "a", newline="", encoding="utf-8")
    w_img = csv.DictWriter(f_img, fieldnames=campos_img)
    if nuevo_img:
        w_img.writeheader()
    f_seq = open(ruta_seq, "a", newline="", encoding="utf-8")
    w_seq = csv.DictWriter(f_seq, fieldnames=["secuencia", "imagenes", "paso_s", "segundos", "cortes", "trayectorias_humo", "trayectorias_fuego"])
    if nuevo_seq:
        w_seq.writeheader()
    inicio = time.time()
    hechas_ahora = 0
    for n_seq, seq in enumerate(secuencias, 1):
        if seq in hechas:
            continue
        carpeta = os.path.join(a.datos, seq)
        nombres, marcas, desfases, paso = leer_secuencia(carpeta)
        validos = [i for i, n in enumerate(nombres) if os.path.getsize(os.path.join(carpeta, n)) > 0]
        if len(validos) < len(nombres):
            print(f"{seq}: {len(nombres) - len(validos)} imagenes vacias omitidas", flush=True)
            nombres, marcas, desfases = ([x[i] for i in validos] for x in (nombres, marcas, desfases))
        sistema.iniciar()
        t0 = time.time()
        tray = {"humo": set(), "fuego": set()}
        cortes = 0
        for k, (nombre, marca, desfase) in enumerate(zip(nombres, marcas, desfases)):
            img = cv2.imread(os.path.join(carpeta, nombre))
            m = Muestra(k, k, float(marca - marcas[0]), paso if k == 0 else float(marca - marcas[k - 1]), img)
            conf = {}
            for tam in (640, 1280):
                r = sistema.yolo.predict(img, imgsz=tam, conf=0.1, device=sistema.dispositivo, verbose=False)[0]
                det = r.boxes.data.cpu().numpy() if r.boxes is not None else np.zeros((0, 6), np.float32)
                for clase, etiqueta in ((1, "humo"), (0, "fuego")):
                    sel = det[det[:, 5] == clase] if len(det) else det
                    conf[f"{etiqueta}_conf_{tam}"] = round(float(sel[:, 4].max()), 4) if len(sel) else 0.0
            s = sistema.paso(m)
            cortes += int(bool(s["corte"]))
            ids = {}
            for clase in ("humo", "fuego"):
                ids[clase] = [(s["tramo"], int(fila[4])) for fila in s[clase]]
                tray[clase] |= set(ids[clase])
            fila = {"secuencia": seq, "imagen": nombre, "k": k, "desfase_s": desfase, "humo_visible": int(desfase >= 0),
                    "tray_humo": len(ids["humo"]), "tray_fuego": len(ids["fuego"]), **conf}
            for c in lista:
                fila[f"alerta_{c['nombre']}"] = int(s["resultados"][c["nombre"]]["alerta"])
            w_img.writerow(fila)
        seg = time.time() - t0
        w_seq.writerow({"secuencia": seq, "imagenes": len(nombres), "paso_s": paso, "segundos": round(seg, 1), "cortes": cortes,
                        "trayectorias_humo": len(tray["humo"]), "trayectorias_fuego": len(tray["fuego"])})
        f_img.flush()
        f_seq.flush()
        hechas_ahora += 1
        print(f"[{n_seq}/{len(secuencias)}] {seq} | {len(nombres)} imagenes | {seg:.0f} s | llevo {(time.time() - inicio) / 60:.0f} min", flush=True)
    f_img.close()
    f_seq.close()
    modo_resumen(a)


def control_detector(salida):
    cap5 = {(r["secuencia"], r["imagen"]): r for r in leer_csv(os.path.join(CAP5, "imagenes.csv"))}
    nuevo = {(r["secuencia"], r["imagen"]): r for r in leer_csv(os.path.join(salida, "imagenes.csv"))}
    distintas = {c: 0 for c in COLUMNAS_DETECTOR}
    for clave, r in nuevo.items():
        for c in COLUMNAS_DETECTOR:
            if clave not in cap5 or r[c] != cap5[clave][c]:
                distintas[c] += 1
    s5 = {r["secuencia"]: r for r in leer_csv(os.path.join(CAP5, "secuencias.csv"))}
    sn = {r["secuencia"]: r for r in leer_csv(os.path.join(salida, "secuencias.csv"))}
    seq_dist = sum(1 for k, r in sn.items() if k not in s5 or any(r[c] != s5[k][c] for c in ("imagenes", "cortes", "trayectorias_humo", "trayectorias_fuego")))
    return {"imagenes": len(nuevo), "imagenes_cap5": len(cap5), "mismas_imagenes": set(nuevo) == set(cap5), "celdas_distintas": distintas,
            "secuencias_distintas": seq_dist, "igual": set(nuevo) == set(cap5) and not any(distintas.values()) and seq_dist == 0}


def modo_resumen(a):
    from figlib_muestra import resumen
    lista = lista_modelos()
    secuencias = [r["secuencia"] for r in leer_csv(a.lista) if r["estado"] == "aceptada"]
    hechas = {r["secuencia"] for r in leer_csv(os.path.join(a.salida, "secuencias.csv"))}
    if set(secuencias) != hechas:
        raise SystemExit(f"faltan {len(set(secuencias) - hechas)} secuencias; vuelve a correr el modo evaluar")
    resumen(SimpleNamespace(salida=a.salida, semilla=42, remuestreos=1000), [c["nombre"] for c in lista], {c["nombre"]: c["modelo"] for c in lista})
    r = leer_json(os.path.join(a.salida, "resumen.json"))
    r["control_detector_contra_cap5"] = control_detector(a.salida)
    r["control_vivo"] = {k: v for k, v in leer_json(os.path.join(SALIDA, "control_vivo.json")).items() if k != "corridas"}
    r["modelos"] = "modelos finales de la fase 3 (gru, lstm, cfc y mamba, semillas 42 a 46), umbral de alerta de cada corrida con alfa 0.1"
    escribir_json(os.path.join(a.salida, "resumen.json"), r)
    informe(r, os.path.join(a.salida, "resumen.md"))
    c = r["control_detector_contra_cap5"]
    print(f"control del detector y del seguimiento contra resultados/figlib/muestra60: {'igual' if c['igual'] else 'distinto ' + json.dumps(c)}", flush=True)
    print(f"resumen en {os.path.join(a.salida, 'resumen.md')}", flush=True)


def fmt(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def informe(r, ruta):
    L = ["# figlib con los modelos de la fase 3 (cuadro 5.8)", "",
         "generado con `python resultados/v2/figlib_v2.py todo`. sin reentrenar ni recalibrar nada. mismas 60 secuencias de "
         "`resultados/figlib/muestra60_lista.csv` (orden al azar con semilla 42, sin nocturnas ni en blanco y negro), una imagen por minuto, dt tomado del "
         "nombre de cada imagen. sistema en vivo completo (yolov8s a 640, bytetrack, camara, descriptores, vector de escena) con los 20 modelos finales "
         "(`datos_ampliacion/v2/final/corridas/`), la normalizacion del paso 4 y el umbral de alerta de cada corrida (alfa 0.1).", "",
         f"- secuencias: {r['secuencias']}; imagenes: {r['imagenes']}; desde la aparicion del humo (desfase >= 0): {r['imagenes_con_humo']}.",
         f"- secuencias con trayectorias de humo: {100 * r['trayectorias']['humo']:.0f} %; de fuego: {100 * r['trayectorias']['fuego']:.0f} %.",
         f"- tiempo medio por secuencia: {r['segundos_por_secuencia']:.1f} s.", "",
         "## detector por imagen (positiva si el desfase es >= 0; prediccion positiva si hay una caja de la clase con esa confianza)", "",
         "| detector | imagen | confianza | recall [ic 95 %] | precision [ic 95 %] | vp | fp | fn |", "|---|---|---|---|---|---|---|---|"]
    for clave, x in r["detector"].items():
        col, u = clave.split("|")
        clase, _, tam = col.split("_")
        L.append(f"| {clase} | {tam} | {float(u):.2f} | {fmt(x['recall'])} [{fmt(x['recall_ic'][0])}, {fmt(x['recall_ic'][1])}] | "
                 f"{fmt(x['precision'])} [{fmt(x['precision_ic'][0]) if x['precision_ic'] else '-'}, {fmt(x['precision_ic'][1]) if x['precision_ic'] else '-'}] | "
                 f"{x['tp']} | {x['fp']} | {x['fn']} |")
    L += ["", "## alerta (media y desviacion de las 5 semillas)", "",
          "| modelo | falsas alarmas antes de la aparicion del humo | secuencias con alerta despues de la aparicion | minutos hasta la primera alerta (mediana) |",
          "|---|---|---|---|"]
    for m, x in r["por_modelo"].items():
        fa, al = np.array(x["fa_antes"], float), np.array(x["alerta_despues"], float)
        mins = [v for v in x["minutos_mediana"] if v is not None]
        L.append(f"| {m} | {100 * fa.mean():.1f} % +- {100 * fa.std():.1f} | {100 * al.mean():.1f} % +- {100 * al.std():.1f} | "
                 f"{(f'{np.mean(mins):.1f}' if mins else '-')} |")
    c, v = r["control_detector_contra_cap5"], r["control_vivo"]
    L += ["", "- regla_humo = referencia sin modelo temporal: alerta cuando el detector ve humo con confianza >= 0.25 en 2 imagenes seguidas.",
          "", "## controles", "",
          f"- sistema en vivo con los modelos nuevos contra las salidas por lotes en el video de calibracion {v['video']} ({v['fotogramas']} fotogramas): "
          f"dif max p1 {v['dif_max']['p1']:.1e}, p2 {v['dif_max']['p2']:.1e}, riesgo {v['dif_max']['riesgo']:.1e}, tau {v['dif_max']['tau']:.1e} s.",
          f"- detector, desfases y trayectorias por imagen contra `resultados/figlib/muestra60/imagenes.csv` (no dependen del modelo temporal): "
          f"{c['imagenes']} imagenes, celdas distintas {sum(c['celdas_distintas'].values())}, secuencias distintas {c['secuencias_distintas']}."]
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def modo_diagnostico(a):
    from comun import revisar_memoria
    import cv2
    from figlib_piloto import Muestra, leer_secuencia
    revisar_memoria("diagnostico del dt en figlib", a.min_libre_gb, os.path.join(SALIDA, "memoria.jsonl"))
    sistema, lista = preparar_sistema()
    secuencias = [r["secuencia"] for r in leer_csv(a.lista) if r["estado"] == "aceptada"]
    filas = []
    for seq in secuencias:
        carpeta = os.path.join(a.datos, seq)
        nombres, _, _, paso = leer_secuencia(carpeta)
        nombre = next(n for n in nombres if os.path.getsize(os.path.join(carpeta, n)) > 0)
        img = cv2.imread(os.path.join(carpeta, nombre))
        salidas = {}
        for clave, dt in (("dt_real", paso), ("dt_01", 0.1)):
            sistema.iniciar()
            salidas[clave] = sistema.paso(Muestra(0, 0, 0.0, dt, img))
        dif_x = max(float(np.abs(salidas["dt_real"]["resultados"][c["nombre"]]["x"] - salidas["dt_01"]["resultados"][c["nombre"]]["x"]).max()) for c in lista)
        for c in lista:
            r1, r2 = salidas["dt_real"]["resultados"][c["nombre"]], salidas["dt_01"]["resultados"][c["nombre"]]
            filas.append({"secuencia": seq, "imagen": nombre, "paso_s": paso, "corrida": c["nombre"], "modelo": c["modelo"], "umbral": c["umbral"],
                          "riesgo_dt_real": r1["riesgo"], "alerta_dt_real": int(r1["alerta"]), "riesgo_dt_01": r2["riesgo"], "alerta_dt_01": int(r2["alerta"]),
                          "tray_fuego": len(salidas["dt_real"]["fuego"]), "dif_max_x_normalizado": dif_x})
    por_corrida = {}
    for c in lista:
        fs = [f for f in filas if f["corrida"] == c["nombre"]]
        por_corrida[c["nombre"]] = {"umbral": c["umbral"], "riesgo_dt_real_mediana": float(np.median([f["riesgo_dt_real"] for f in fs])),
                                    "riesgo_dt_01_mediana": float(np.median([f["riesgo_dt_01"] for f in fs])),
                                    "alerta_dt_real": int(sum(f["alerta_dt_real"] for f in fs)), "alerta_dt_01": int(sum(f["alerta_dt_01"] for f in fs)),
                                    "secuencias": len(fs)}
    pasos = [f["paso_s"] for f in filas if f["corrida"] == lista[0]["nombre"]]
    res = {"que_es": "primera imagen de cada secuencia (k = 0), sin historia; el mismo sistema en vivo con el dt real (paso de la secuencia) y con dt = 0.1 s",
           "secuencias": len(secuencias), "paso_s_mediana": float(np.median(pasos)), "imagenes_con_trayectoria_de_fuego": int(sum(f["tray_fuego"] > 0 for f in filas
                                                                                                                         if f["corrida"] == lista[0]["nombre"])),
           "dif_max_x_normalizado": float(max(f["dif_max_x_normalizado"] for f in filas)), "por_corrida": por_corrida}
    escribir_json(os.path.join(SALIDA, "diagnostico_dt.json"), res)
    with open(os.path.join(SALIDA, "diagnostico_dt.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    for n, x in por_corrida.items():
        if x["alerta_dt_real"] or x["alerta_dt_01"]:
            print(f"{n}: umbral {x['umbral']:.3f} | riesgo mediano dt real {x['riesgo_dt_real_mediana']:.3f}, dt 0.1 {x['riesgo_dt_01_mediana']:.3f} | "
                  f"alerta en k = 0: dt real {x['alerta_dt_real']} de {x['secuencias']}, dt 0.1 {x['alerta_dt_01']} de {x['secuencias']}", flush=True)
    print(f"paso mediano {res['paso_s_mediana']:.0f} s | dif max del vector normalizado entre los dos dt {res['dif_max_x_normalizado']:.1e} | "
          f"salida en {os.path.join(SALIDA, 'diagnostico_dt.json')}", flush=True)


def modo_todo(a):
    import subprocess
    if not (leer_json(os.path.join(SALIDA, "control_vivo.json")) or {}).get("igual"):
        r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "control", "--min_libre_gb", str(a.min_libre_gb)], cwd=RAIZ)
        if r.returncode != 0:
            raise SystemExit(f"fallo el control (codigo {r.returncode})")
    r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "evaluar", "--min_libre_gb", str(a.min_libre_gb)], cwd=RAIZ)
    if r.returncode != 0:
        raise SystemExit(f"fallo la evaluacion (codigo {r.returncode}); vuelve a correr el mismo comando, sigue donde quedo")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", nargs="?", default="todo", choices=["control", "evaluar", "resumen", "diagnostico", "todo"])
    p.add_argument("--video", default="")
    p.add_argument("--lista", default=LISTA)
    p.add_argument("--datos", default=DATOS)
    p.add_argument("--salida", default=SALIDA)
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    a = p.parse_args()
    {"control": modo_control, "evaluar": modo_evaluar, "resumen": modo_resumen, "diagnostico": modo_diagnostico, "todo": modo_todo}[a.modo](a)


if __name__ == "__main__":
    main()
