import os
import csv
import sys
import json
import glob
import math
import argparse

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import numpy as np
from secuencias import ventanas_de

SR = "sin registro"


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def corridas(patrones):
    salida = []
    for patron in patrones:
        for ruta in sorted(glob.glob(os.path.join("resultados", "cap5", "entrenamientos", patron, "metricas.json"))):
            if "descartada" in ruta:
                continue
            d = json.load(open(ruta, encoding="utf-8"))
            if d.get("variante") != "completo" or d["hiperparametros"]["lote"] != 32 or d["epocas_corridas"] != 60:
                continue
            hist = leer_csv(os.path.join(os.path.dirname(ruta), "historial.csv"))
            salida.append({"corrida": os.path.relpath(os.path.dirname(ruta), os.path.join("resultados", "cap5", "entrenamientos")).replace("\\", "/"),
                           "ent": sum(float(r["s_ent"]) for r in hist) / 60, "val": sum(float(r["s_val"]) for r in hist) / 60,
                           "salidas": (d["s_total"] - d["s_entrenamiento"]) / 60, "total": d["s_total"] / 60})
    return salida


def rango(valores):
    return (min(valores), max(valores)) if valores else None


def fmt(r, dec=1):
    if r is None:
        return SR
    a, b = r
    return f"{a:.{dec}f}" if round(a, dec) == round(b, dec) else f"{a:.{dec}f} a {b:.{dec}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datos", default=os.path.join("runs_fuego", "escena_v2"))
    p.add_argument("--reparto", default=os.path.join("datos_ampliacion", "fase2", "reparto.csv"))
    p.add_argument("--tabla_cfc", default=os.path.join("resultados", "pruebas_gpu", "cfc_gpu", "tabla_cfc_gpu_completa.csv"))
    p.add_argument("--tabla_temporales", default=os.path.join("resultados", "pruebas_gpu", "temporales", "temporales.csv"))
    p.add_argument("--semillas", type=int, default=5)
    p.add_argument("--epocas", type=int, default=60)
    p.add_argument("--lote", type=int, default=32)
    p.add_argument("--lote_grande", type=int, default=256)
    p.add_argument("--tasas_busqueda", nargs="+", default=["1e-3", "3e-3", "1e-2"])
    p.add_argument("--salida", default=os.path.join("datos_ampliacion", "fase2", "estimacion_reentrenamiento"))
    a = p.parse_args()

    v_ent = len(np.load(os.path.join(a.datos, "entrenamiento.npz"), allow_pickle=True)["ventanas"])
    v_val = len(np.load(os.path.join(a.datos, "validacion.npz"), allow_pickle=True)["ventanas"])
    part = leer_csv(os.path.join("resultados", "particion", "particion.csv"))
    rep = leer_csv(a.reparto)

    def predichas(filas):
        return sum(len(ventanas_de(int(round(float(r["duracion_s"]) * 10)), 300, 150)) for r in filas)

    pred_ent = predichas([r for r in part if r["conjunto"] == "entrenamiento"])
    pred_val = predichas([r for r in part if r["conjunto"] == "validacion"])
    nuevos = [r for r in rep if r["conjunto"] == "entrenamiento"]
    pred_nuevas = predichas(nuevos)
    ajuste = v_ent / pred_ent
    v_nuevo = v_ent + round(pred_nuevas * ajuste)
    lotes_antes = math.ceil(v_ent / a.lote)
    lotes_despues = math.ceil(v_nuevo / a.lote)
    lotes_grande = math.ceil(v_nuevo / a.lote_grande)
    factor = lotes_despues / lotes_antes

    reg = {"gru": corridas(["control/gru_s*", "semillas/gru_s*"]), "lstm": corridas(["control/lstm_s*", "semillas/lstm_s*"]),
           "mamba": corridas(["mamba_busqueda/*/mamba_s*"]), "cfc_cpu": corridas(["semillas/cfc_s*"])}

    medido = {r["modelo"]: float(r["ms_por_paso"]) for r in leer_csv(a.tabla_temporales) if r["dispositivo_pedido"] == "cuda"}
    reales_solo = {}
    for m, patron in (("gru", "control/gru_s42"), ("mamba", "mamba_busqueda/B_lr0.003/mamba_s42")):
        c = [x for x in reg[m] if x["corrida"] == patron]
        if c and m in medido:
            reales_solo[m] = c[0]["ent"] * 60000 / (lotes_antes * a.epocas) / medido[m]
    razon = max(reales_solo.values()) if reales_solo else None

    cfc = [r for r in leer_csv(a.tabla_cfc) if r["dispositivo"] == "cuda" and r["compilado"] == "no" and r["estado"] == "ok"]
    ms32 = [float(r["ms_por_paso"]) for r in cfc if int(r["lote"]) == a.lote] + ([medido["cfc"]] if "cfc" in medido else [])
    ms_grande = [float(r["ms_por_paso"]) for r in cfc if int(r["lote"]) == a.lote_grande]
    ms64 = [float(r["ms_por_paso"]) for r in cfc if int(r["lote"]) == 64]
    pasadas_val = a.epocas * math.ceil(v_val / 64)
    val_cota = pasadas_val * max(ms64) / 60000 if ms64 else None
    salidas_cfc = rango([x["salidas"] for x in reg["cfc_cpu"]])

    def cfc_cuda(lotes_epoca, ms):
        pasos = lotes_epoca * a.epocas
        bajo = pasos * min(ms) / 60000
        alto = pasos * max(ms) * (razon or 1.0) / 60000 + (val_cota or 0.0) + (salidas_cfc[1] if salidas_cfc else 0.0)
        return pasos, (bajo, alto)

    pasos32, cfc32 = cfc_cuda(lotes_despues, ms32)
    pasos_g, cfc_g = cfc_cuda(lotes_grande, ms_grande)

    def escalar(m):
        c = reg[m]
        if not c:
            return None
        return rango([x["ent"] * factor + x["val"] + x["salidas"] for x in c])

    filas = []
    por_corrida = {"gru": escalar("gru"), "lstm": escalar("lstm"), "mamba": escalar("mamba")}
    for m in ("gru", "lstm", "mamba"):
        r = por_corrida[m]
        filas.append({"modelo": m, "dispositivo": "cuda", "lote": a.lote, "corridas": a.semillas, "min_por_corrida": r,
                      "total_min": (r[0] * a.semillas, r[1] * a.semillas) if r else None,
                      "base": "corridas del cap. 5 (" + ", ".join(x["corrida"] for x in reg[m]) + f"); entrenamiento x {factor:.2f}, validacion igual"})
    n_busqueda = len(a.tasas_busqueda)
    opciones = {
        "1": {"modelo": "cfc", "dispositivo": "cuda", "lote": a.lote, "corridas": a.semillas, "min_por_corrida": cfc32,
              "total_min": (cfc32[0] * a.semillas, cfc32[1] * a.semillas),
              "base": f"{pasos32} pasos x {fmt(rango(ms32), 0)} ms medidos en cuda (lote {a.lote})"},
        "2": {"modelo": "cfc", "dispositivo": "cuda", "lote": a.lote_grande, "corridas": n_busqueda + a.semillas - 1, "min_por_corrida": cfc_g,
              "total_min": (cfc_g[0] * (n_busqueda + a.semillas - 1), cfc_g[1] * (n_busqueda + a.semillas - 1)),
              "base": f"{pasos_g} pasos x {fmt(rango(ms_grande), 0)} ms medidos en cuda (lote {a.lote_grande}); busqueda de tasa con la semilla 42 "
                      f"({', '.join(a.tasas_busqueda)}) y despues {a.semillas - 1} semillas"},
    }
    resto = [f["total_min"] for f in filas if f["total_min"]]
    resto_total = (sum(x[0] for x in resto), sum(x[1] for x in resto))

    md = ["# estimacion del reentrenamiento con los datos ampliados (no se entreno nada)", ""]
    md.append(f"comando: `python herramientas/ampliacion/estimar_reentrenamiento.py`. todo sale de registros: `{a.datos.replace(os.sep, '/')}/*.npz`, "
              "`resultados/particion/particion.csv`, `datos_ampliacion/fase2/reparto.csv`, `resultados/cap5/entrenamientos/*/metricas.json` e "
              "`historial.csv`, `resultados/pruebas_gpu/temporales/temporales.csv` y `resultados/pruebas_gpu/cfc_gpu/tabla_cfc_gpu_completa.csv`.")
    md += ["", "## 1. cuanto crece una epoca", ""]
    md.append(f"- ventanas de entrenamiento ahora: {v_ent} (validacion {v_val}). una epoca = ceil(ventanas / lote) lotes = {lotes_antes} lotes de {a.lote}.")
    md.append(f"- prediccion por duracion (una secuencia por video a 10 fps, ventanas de 300 con paso 150): {pred_ent} para el entrenamiento actual "
              f"(real {v_ent}, ajuste x {ajuste:.3f}) y {pred_val} para validacion (real {v_val}).")
    md.append(f"- 470 videos nuevos de entrenamiento: {pred_nuevas} ventanas predichas, {round(pred_nuevas * ajuste)} con el ajuste. total: unas {v_nuevo} "
              f"ventanas -> {lotes_despues} lotes de {a.lote} por epoca (x {factor:.2f}) o {lotes_grande} lotes de {a.lote_grande}.")
    md.append("- validacion y calibracion no cambian (los videos nuevos van a entrenamiento y a la prueba nueva), asi que el tiempo de validacion "
              "por epoca queda igual.")
    md.append("- el numero real de ventanas depende de los cortes y tramos utiles que salgan de las etapas 1 a 4; puede moverse unos pocos lotes.")
    md += ["", "## 2. tiempo por corrida y total (60 epocas, corridas una detras de otra)", ""]
    md += ["| modelo | dispositivo | lote | corridas | min por corrida | total (min) | base |", "|---|---|---|---|---|---|---|"]
    for f in filas:
        md.append(f"| {f['modelo']} | {f['dispositivo']} | {f['lote']} | {f['corridas']} | {fmt(f['min_por_corrida'])} | {fmt(f['total_min'])} | {f['base']} |")
    for k, o in opciones.items():
        md.append(f"| cfc, opcion {k} | {o['dispositivo']} | {o['lote']} | {o['corridas']} | {fmt(o['min_por_corrida'])} | {fmt(o['total_min'])} | {o['base']} |")
    md.append("")
    for k, o in opciones.items():
        t = (o["total_min"][0] + resto_total[0], o["total_min"][1] + resto_total[1])
        md.append(f"- **total con la opcion {k}** (cfc + gru + lstm + mamba, {a.semillas} semillas): {fmt(t)} min = {fmt((t[0] / 60, t[1] / 60), 2)} h.")
    md += ["", "## 3. como se calcula y que no tiene registro", ""]
    md.append(f"- gru, lstm y mamba: tiempo real de sus corridas del cap. 5 en cuda (entrenamiento + validacion + salidas), con la parte de "
              f"entrenamiento multiplicada por {factor:.2f}. el rango va de la corrida registrada mas rapida a la mas lenta (si corrian otros procesos a la vez: sin registro).")
    md.append(f"- cfc en cuda: no hay ninguna corrida real de entrenamiento en cuda ({SR}). se usa el ms por paso medido en las pruebas de gpu "
              f"(lote {a.lote}: {fmt(rango(ms32), 1)} ms; lote {a.lote_grande}: {fmt(rango(ms_grande), 1)} ms; incluye armar el lote) por el numero de pasos.")
    if reales_solo:
        md.append("  - el limite bajo es solo los pasos medidos. el alto multiplica por la razon entre el tiempo real y el medido de los modelos que "
                  "si tienen las dos cosas (" + ", ".join(f"{m} {v:.2f}" for m, v in reales_solo.items()) + f"; se usa {razon:.2f}) y suma la validacion y las salidas.")
    md.append(f"  - validacion de la cfc en cuda: {SR}. cota: {pasadas_val} pasadas hacia adelante de lote 64 por corrida, cada una a lo sumo un paso "
              f"de entrenamiento completo de lote 64 ({fmt(rango(ms64), 0)} ms) = {fmt((val_cota, val_cota), 1) if val_cota else SR} min. "
              f"salidas: {SR} en cuda; se suma lo de cpu ({fmt(salidas_cfc, 2)} min).")
    md.append(f"- opcion 1 (lote {a.lote}, misma configuracion del cap. 5: tasa 1e-3, factor incipiente 1.0): solo las {a.semillas} semillas. "
              "en las pruebas de gpu la cfc con lote 32 fue mas lenta en cuda que en cpu (ver `resultados/pruebas_gpu/cfc_gpu/`), asi que esta opcion "
              "tarda mas que entrenarla en cpu.")
    md.append(f"- opcion 2 (lote {a.lote_grande}): misma configuracion salvo el lote y la tasa. la tasa se elige solo con validacion (f1 suavizado, "
              f"semilla 42) entre {', '.join(a.tasas_busqueda)}, como en el cap. 5; la corrida de la semilla 42 con la tasa elegida se reusa, asi que son "
              f"{n_busqueda} + {a.semillas - 1} corridas. con lote {a.lote_grande} hay {lotes_grande} pasos por epoca ({pasos_g} en total, frente a "
              f"{pasos32} con lote {a.lote}); si gana la tasa mas alta de la rejilla, conviene agregar una mas (una corrida mas por cada tasa nueva).")
    md.append("- sin incluir: etapas 1 a 4 de los videos nuevos (1.7 a 2.1 h, ver `datos_ampliacion/fase1/resumen_fase1.md`), vectores de escena "
              f"({SR}), calibracion y evaluacion en la prueba nueva ({SR}). tampoco una nueva busqueda de tasa para gru, lstm y mamba "
              "(si se hiciera con 2 tasas, seria una corrida mas por modelo).")
    md.append(f"- correr varios modelos a la vez en la misma gpu: {SR}; los totales suponen corridas una detras de otra.")
    md += ["", "## 4. corridas del cap. 5 usadas", "", "| modelo | corrida | entrenamiento (min) | validacion (min) | salidas (min) | total (min) |",
           "|---|---|---|---|---|---|"]
    for m, c in reg.items():
        for x in c:
            md.append(f"| {m} | {x['corrida']} | {x['ent']:.2f} | {x['val']:.2f} | {x['salidas']:.2f} | {x['total']:.2f} |")
    md.append("")
    os.makedirs(os.path.dirname(a.salida), exist_ok=True)
    with open(a.salida + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(a.salida + ".json", "w", encoding="utf-8") as f:
        json.dump({"ventanas_entrenamiento": v_ent, "ventanas_validacion": v_val, "ventanas_nuevas_estimadas": v_nuevo, "lotes_epoca_antes": lotes_antes,
                   "lotes_epoca_despues": lotes_despues, "lotes_epoca_lote_grande": lotes_grande, "razon_real_medido": reales_solo,
                   "cota_validacion_cfc_cuda_min": val_cota, "filas": filas, "opciones_cfc": opciones,
                   "corridas": reg}, f, indent=1, default=str)
    print("\n".join(md))


if __name__ == "__main__":
    main()
