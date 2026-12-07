import os
import sys
import json
import time
import hashlib
import argparse

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
sys.path.insert(0, AQUI)
os.chdir(RAIZ)

import numpy as np

SALIDA = os.path.join("resultados", "v2", "tesis")
MEMORIA = os.path.join(SALIDA, "memoria.jsonl")
REFERENCIAS = os.path.join(SALIDA, "referencias_v2.json")
RUTA_HOLM = os.path.join(SALIDA, "holm_modelos.json")
RUTA_HOLM_MD = os.path.join(SALIDA, "holm_modelos.md")
RUTA_COSTO = os.path.join(SALIDA, "costo_v2.json")
RUTA_CUADRO = os.path.join(SALIDA, "cuadro_5_7.tex")
FINAL = os.path.join("datos_ampliacion", "v2", "final", "corridas")
UMBRALES = os.path.join("resultados", "v2", "final", "umbrales.json")
METRICAS_V2 = os.path.join("resultados", "v2", "prueba", "metricas.json")
CONFIG_CAP5 = os.path.join("resultados", "configuracion_final.json")
BLOQUE2 = os.path.join("resultados", "cap5", "bloque2.json")
PESOS_CAP5 = os.path.join("runs_fuego", "cap5")
ELECCION_MAMBA = os.path.join("resultados", "cap5", "entrenamientos", "mamba_eleccion.json")
TEMPORALES = ["cfc", "gru", "lstm", "mamba"]
SEMILLAS = [42, 43, 44, 45, 46]
PARES = [("gru", "cfc"), ("gru", "gradient boosting"), ("mamba", "gru"), ("mamba", "cfc")]
METRICAS = ["f1", "kappa"]
PRUEBAS = ["anterior_limpia", "nueva"]
TITULO = {"anterior_limpia": "prueba anterior sin fuga", "nueva": "prueba nueva"}
NOMBRE = {"cfc": "CfC", "gru": "GRU", "lstm": "LSTM", "mamba": "Mamba", "gradient boosting": "gradient boosting"}
BLOQUE_CAP5 = "fase F (5 semillas y Mamba)"
REMUESTREOS = 1000
SEMILLA_BOOT = 42
ALFA = 0.05
TOL = 1e-9


def leer_json(ruta):
    if not os.path.exists(ruta):
        raise SystemExit(f"falta {ruta}")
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


def dif(x, y):
    if x is None or y is None:
        return 0.0 if x is None and y is None else float("inf")
    return abs(float(x) - float(y))


def familia_cap5():
    cap5 = [x for x in leer_json(BLOQUE2)["pruebas"] if x["bloque"] == BLOQUE_CAP5 and x["referencia"] == "ia"]
    if sorted((x["x"], x["y"], x["metrica"]) for x in cap5) != sorted((x, y, k) for k in METRICAS for x, y in PARES):
        raise SystemExit("los pares y metricas no coinciden con la familia del cap. 5")
    return [{"descripcion": x["descripcion"], "punto": x["punto"], "ic": x["ic"], "p": x["p"], "p_holm_global": x["p_holm"],
             "significativa_holm_bloque": x["significativa_holm_bloque"]} for x in cap5]


def modo_holm(a):
    from comun import revisar_memoria
    revisar_memoria("holm entre modelos (familia del cap. 5)", a.min_libre_gb, MEMORIA)
    inicio = time.time()
    from evaluacion_cap5 import decidir, medir, pesos_bootstrap, muestras_modelo, ic, p_normal, holm, pred_modelo
    from salidas_congeladas import leer_config
    from analisis_prueba import desde_npz, predecir
    from ablaciones_v2 import escenarios_de, cargar_salidas, control_completo
    from cuadros_tesis_v2 import pares_corrida, ESCENA
    cap5 = familia_cap5()
    dec = leer_config(CONFIG_CAP5)["decision"]
    umbrales = leer_json(UMBRALES)
    m3 = leer_json(METRICAS_V2)
    ref = leer_json(REFERENCIAS)
    gb = ref["modelos"]["gradient boosting"]
    if sha256(gb["archivo"]) != gb["sha256"]:
        raise SystemExit("el modelo guardado de gradient boosting no coincide con referencias_v2.json")
    escenarios, conjuntos = escenarios_de(False)
    pruebas, controles = [], {}
    for esc in PRUEBAS:
        e, conjunto = escenarios[esc], conjuntos[esc]
        if list(e["refs"]) != ["ia"]:
            raise SystemExit("el escenario no esta medido solo con la referencia de la ia")
        confs, res = {m: [] for m in TEMPORALES}, {}
        for m in TEMPORALES:
            for s in SEMILLAS:
                n = f"{m}_s{s}"
                d = cargar_salidas(os.path.join(FINAL, n, f"salidas_{conjunto}.npz"), e)
                pred = pred_modelo(e["t"], e["archivo"], d["p1"], d["p2"], d["riesgo"], d["tau"], e["cache"])
                final, t_alerta = decidir(pred, umbrales[m]["por_semilla"][str(s)], dec)
                res[n] = medir(pred, final, t_alerta, e["refs"], e["sin_fuego"], e["tau_ref"], True)
                confs[m].append(res[n]["ia"]["conf_videos"])
        ctl_t = control_completo(res, m3["corridas"][esc])
        datos, info = desde_npz(os.path.join(ESCENA, f"{conjunto}.npz"))
        corrida = {"corrida": "gradient boosting", "modelo": "gradient boosting", "pesos": gb["archivo"], "sha256": gb["sha256"], "umbral": gb["umbral_alerta"]}
        pred_gb = predecir(datos, info, [], [corrida], dec)[0]["pred"]
        del datos, info
        final, t_alerta = decidir(pred_gb, gb["umbral_alerta"], dec)
        r_gb = medir(pred_gb, final, t_alerta, e["refs"], e["sin_fuego"], None, True)
        confs["gradient boosting"] = [r_gb["ia"]["conf_videos"]]
        pares_gb = pares_corrida(r_gb["ia"], ref["corridas"][esc]["gradient boosting"]["ia"])
        peor_gb = max(dif(u, w) for u, w in pares_gb)
        pesos = pesos_bootstrap(e["refs"], REMUESTREOS, SEMILLA_BOOT)["ia"]
        boot = {m: muestras_modelo(cf, pesos) for m, cf in confs.items()}
        peor_ic, n_ic = 0.0, 0
        guardados = {m: m3["fase3"][esc]["ia"][m] for m in TEMPORALES}
        guardados["gradient boosting"] = ref["resumen"][esc]["gradient boosting"]["ia"]
        for m, g in guardados.items():
            for k in METRICAS:
                for u, w in [(boot[m][k][0], g[k][0])] + list(zip(ic(boot[m][k][1]), g[f"{k}_ic"])):
                    n_ic += 1
                    peor_ic = max(peor_ic, dif(u, w))
        controles[esc] = {"temporales_contra_metricas_v2": ctl_t,
                          "gradient_boosting_contra_referencias_v2": {"comparaciones": len(pares_gb), "dif_max": peor_gb, "igual": peor_gb <= TOL},
                          "ic_contra_cuadro_5_4": {"comparaciones": n_ic, "dif_max": peor_ic, "igual": peor_ic <= TOL},
                          "videos_fuego": len(e["refs"]["ia"]["nivel"]), "videos_sin_fuego": len(e["sin_fuego"])}
        print(f"{TITULO[esc]}: control 20 corridas contra metricas.json {ctl_t['comparaciones']} valores, dif max {ctl_t['dif_max']:.2e} | "
              f"gradient boosting contra referencias_v2.json {len(pares_gb)} valores, dif max {peor_gb:.2e} | "
              f"puntos e ic de f1 y kappa {n_ic} valores, dif max {peor_ic:.2e}", flush=True)
        for k in METRICAS:
            for x, y in PARES:
                bx, by = boot[x][k], boot[y][k]
                d_p, d_s = bx[0] - by[0], bx[1] - by[1]
                pruebas.append({"prueba": esc, "descripcion": f"{x} - {y}, {k}, ia, {TITULO[esc]}", "x": x, "y": y, "metrica": k,
                                "corridas_x": len(confs[x]), "corridas_y": len(confs[y]), "x_punto": bx[0], "x_ic": ic(bx[1]), "y_punto": by[0],
                                "y_ic": ic(by[1]), "punto": float(d_p), "ic": ic(d_s), "p": p_normal(d_p, d_s)})
    ok = all(c["temporales_contra_metricas_v2"]["igual"] and c["gradient_boosting_contra_referencias_v2"]["igual"] and c["ic_contra_cuadro_5_4"]["igual"]
             for c in controles.values())
    if not ok:
        escribir_json(os.path.join(SALIDA, "holm_modelos_control_fallido.json"), controles)
        raise SystemExit("los controles no pasaron; no se escribe la familia de holm")
    holm(pruebas, ALFA)
    for esc in PRUEBAS:
        propias = [x for x in pruebas if x["prueba"] == esc]
        sub = holm([dict(x) for x in propias], ALFA)
        for x, y in zip(propias, sub):
            x["p_holm_prueba"], x["significativa_holm_prueba"] = y["p_holm"], y["significativa_holm"]
    salida = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
              "familia": "comparaciones pareadas entre modelos del cap. 5 (bloque fase F, 5 semillas y Mamba): gru - cfc, gru - gradient boosting, "
                         "mamba - gru y mamba - cfc, en f1 macro y kappa, solo referencia de la ia, dentro de cada prueba (anterior sin fuga y nueva)",
              "metodo": "bootstrap pareado por video con los mismos pesos para los dos modelos (1000 remuestreos, semilla 42, pesos_bootstrap de "
                        "evaluacion_cap5.py), modelos temporales con sus 5 semillas promediadas (muestras_modelo), gradient boosting una corrida; "
                        "p bilateral con aproximacion normal (p_normal); holm de evaluacion_cap5.py con alfa 0.05",
              "holm_principal": "familia de las 16 comparaciones (8 por prueba); p_holm_prueba repite holm dentro de cada prueba (8)",
              "alfa": ALFA, "remuestreos": REMUESTREOS, "semilla_bootstrap": SEMILLA_BOOT, "comparaciones": len(pruebas),
              "significativas_holm": sum(x["significativa_holm"] for x in pruebas),
              "significativas_holm_prueba": {esc: sum(x["significativa_holm_prueba"] for x in pruebas if x["prueba"] == esc) for esc in PRUEBAS},
              "ic_sin_el_cero": sum(x["significativa_sin_correccion"] for x in pruebas),
              "fuentes": {"metricas": METRICAS_V2.replace(os.sep, "/"), "sha256_metricas": sha256(METRICAS_V2), "referencias": REFERENCIAS.replace(os.sep, "/"),
                          "sha256_referencias": sha256(REFERENCIAS), "umbrales": UMBRALES.replace(os.sep, "/")},
              "controles": controles, "cap5_ia_misma_familia": cap5, "pruebas": pruebas, "segundos": time.time() - inicio}
    escribir_json(RUTA_HOLM, salida)
    escribir_texto(RUTA_HOLM_MD, md_holm(salida))
    for x in pruebas:
        print(f"{x['descripcion']}: {x['punto']:+.3f} [{x['ic'][0]:+.3f}; {x['ic'][1]:+.3f}] p {x['p']:.4f} | p holm (16) {x['p_holm']:.4f} | "
              f"p holm (8) {x['p_holm_prueba']:.4f}", flush=True)
    print(f"holm: {salida['significativas_holm']} de {len(pruebas)} (familia de 16); dentro de cada prueba: "
          + ", ".join(f"{TITULO[k]} {v} de 8" for k, v in salida["significativas_holm_prueba"].items())
          + f"; ic sin el cero antes de corregir: {salida['ic_sin_el_cero']} | {RUTA_HOLM} y {RUTA_HOLM_MD} | {(time.time() - inicio) / 60:.1f} min", flush=True)


def md_holm(s):
    L = ["# holm entre modelos con la familia del cap. 5 (solo referencia de la ia)", "",
         f"- familia: {s['familia']}.", f"- metodo: {s['metodo']}.", f"- {s['holm_principal']}.",
         f"- controles: las 20 corridas de cada prueba reproducen `resultados/v2/prueba/metricas.json`, gradient boosting reproduce "
         f"`resultados/v2/tesis/referencias_v2.json` y los puntos e ic de f1 y kappa de cada modelo son los del cuadro 5.4 (diferencia maxima "
         f"{max(c['ic_contra_cuadro_5_4']['dif_max'] for c in s['controles'].values()):.1e}).",
         f"- resultado: {s['significativas_holm']} de {s['comparaciones']} significativas tras holm con la familia de 16; dentro de cada prueba: "
         + ", ".join(f"{TITULO[k]} {v} de 8" for k, v in s["significativas_holm_prueba"].items())
         + f"; ic sin el cero antes de corregir: {s['ic_sin_el_cero']} de {s['comparaciones']}.", ""]
    L += ["| prueba | comparacion | metrica | x | y | diferencia x - y [ic 95 %] | p | p holm (16) | p holm (8, dentro de la prueba) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in s["pruebas"]:
        L.append(f"| {TITULO[x['prueba']]} | {x['x']} - {x['y']} | {x['metrica']} | {x['x_punto']:.3f} | {x['y_punto']:.3f} | "
                 f"{x['punto']:+.3f} [{x['ic'][0]:+.3f}; {x['ic'][1]:+.3f}] | {x['p']:.4f} | {x['p_holm']:.4f}"
                 f"{' *' if x['significativa_holm'] else ''} | {x['p_holm_prueba']:.4f}{' *' if x['significativa_holm_prueba'] else ''} |")
    L += ["", "\\* significativa con alfa 0.05 despues de holm.", "",
          "## la misma familia en el cap. 5 (solo las 8 de la ia; en el cap. 5 el bloque tenia 16 con la referencia humana)", "",
          "| comparacion | diferencia [ic 95 %] | p | significativa tras holm en el bloque |", "|---|---|---|---|"]
    for x in s["cap5_ia_misma_familia"]:
        L.append(f"| {x['descripcion'].lower()} | {x['punto']:+.3f} [{x['ic'][0]:+.3f}; {x['ic'][1]:+.3f}] | {x['p']:.4f} | "
                 f"{'si' if x['significativa_holm_bloque'] else 'no'} |")
    return "\n".join(L) + "\n"


def medir_mamba(modelo, dispositivo, n_x, pasos, calentamiento):
    import torch
    with torch.no_grad():
        modelo = modelo.to(dispositivo).eval()
        x = torch.randn(1, n_x, device=dispositivo)
        c = torch.randn(1, 6, device=dispositivo)
        ts = torch.full((1, 1), 0.1, device=dispositivo)
        cache = modelo.cache_inicial(1, dispositivo)
        tiempos = []
        for i in range(calentamiento + pasos):
            if dispositivo != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            *_, cache = modelo.paso(x, c, ts, cache)
            if dispositivo != "cpu":
                torch.cuda.synchronize()
            if i >= calentamiento:
                tiempos.append(1000.0 * (time.perf_counter() - t0))
    t = np.array(tiempos)
    return {"mediana_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "media_ms": float(t.mean())}


def modo_costo(a):
    from comun import revisar_memoria
    mem = revisar_memoria("costo por paso de los modelos", a.min_libre_gb, MEMORIA)
    inicio = time.time()
    import torch
    from metricas_sistema import medir as medir_paso
    from modelos_cap5 import cargar_modelo
    from modelo_escena import ModeloEscena
    from salidas_congeladas import leer_config
    from tablas_latex import tabular, num, miles
    if not torch.cuda.is_available():
        raise SystemExit("no hay cuda; el cuadro 5.7 necesita cpu y gpu")
    config = leer_config(CONFIG_CAP5)
    eleccion = leer_json(ELECCION_MAMBA)
    cap5_guardado = leer_json(BLOQUE2)["costos"]

    def cargar_v2(m):
        ruta = os.path.join(FINAL, f"{m}_s42", "final.pt")
        modelo, e = cargar_modelo(ruta)
        return modelo, e, ruta

    def cargar_cap5(m):
        if m == "mamba":
            ruta = os.path.join(PESOS_CAP5, eleccion["grupo"], "mamba_s42", "mejor.pt")
            modelo, e = cargar_modelo(ruta)
            return modelo, e, ruta
        ruta = config["corridas"][f"{m}_s42"]["archivo_pesos"]
        e = torch.load(ruta, map_location="cpu", weights_only=False)
        modelo = ModeloEscena(e["tipo"], n_x=e["n_x"], unidades=e["unidades"], dropout=e["dropout"])
        modelo.load_state_dict(e["modelo"])
        return modelo, e, ruta

    res = {"v2": {}, "cap5_misma_sesion": {}}
    for m in TEMPORALES:
        for grupo, cargar in (("v2", cargar_v2), ("cap5_misma_sesion", cargar_cap5)):
            modelo, e, ruta = cargar(m)
            if e.get("n_c", 6) != 6 or e["tipo"] != m or e.get("variante", "completo") != "completo":
                raise SystemExit(f"{ruta} no es un modelo completo de {m} con 6 entradas de contexto")
            n_x = e["n_x"]
            if m == "mamba":
                medidor = lambda d: medir_mamba(modelo, d, n_x, a.pasos, a.calentamiento)
            else:
                medidor = lambda d: medir_paso(modelo, d, n_x, a.pasos, a.calentamiento)
            r = {"pesos": ruta.replace(os.sep, "/"), "unidades": e["unidades"], "n_x": n_x, "parametros": int(sum(p.numel() for p in modelo.parameters())),
                 "cpu": medidor("cpu"), "gpu": medidor("cuda")}
            res[grupo][m] = r
            print(f"costo {grupo} {m}: {r['parametros']} parametros | cpu {r['cpu']['mediana_ms']:.3f} ms (p95 {r['cpu']['p95_ms']:.3f}) | "
                  f"gpu {r['gpu']['mediana_ms']:.3f} ms (p95 {r['gpu']['p95_ms']:.3f})", flush=True)
            del modelo
            torch.cuda.empty_cache()
    parametros_cap5 = {m: res["cap5_misma_sesion"][m]["parametros"] == cap5_guardado[m]["parametros"] for m in TEMPORALES}
    if not all(parametros_cap5.values()):
        raise SystemExit("los modelos del cap. 5 medidos hoy no tienen los parametros de e12_costo.tex")
    salida = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
              "metodo": "igual que e12 del cap. 5 (evaluacion_cap5.costo): un paso con lote 1, entrada aleatoria, dt 0.1 s, sin gradiente, "
                        f"{a.calentamiento} pasos de calentamiento y {a.pasos} pasos medidos con perf_counter (sincronizando cuda en gpu); "
                        "cfc, gru y lstm con metricas_sistema.medir y mamba con su paso recurrente (cache_inicial y paso); semilla 42 de cada modelo",
              "pasos": a.pasos, "calentamiento": a.calentamiento, "torch": torch.__version__, "hilos_cpu": torch.get_num_threads(),
              "gpu": torch.cuda.get_device_name(0), "memoria_antes": mem, "modelos": res["v2"],
              "control_cap5": {"descripcion": "los modelos de semilla 42 del cap. 5 medidos en la misma sesion, con sus valores de e12_costo.tex",
                               "parametros_iguales": parametros_cap5, "misma_sesion": res["cap5_misma_sesion"], "e12": cap5_guardado},
              "segundos": time.time() - inicio}
    escribir_json(RUTA_COSTO, salida)
    filas = [[NOMBRE[m], miles(r["parametros"]), num(r["cpu"]["mediana_ms"]), num(r["cpu"]["p95_ms"]), num(r["gpu"]["mediana_ms"]), num(r["gpu"]["p95_ms"])]
             for m, r in res["v2"].items()]
    tabular(RUTA_CUADRO, ["Modelo", "Parámetros", "CPU, mediana (ms)", "CPU, p95 (ms)", "GPU, mediana (ms)", "GPU, p95 (ms)"], filas)
    print(f"cuadro 5.7: {RUTA_CUADRO} | detalle y control en {RUTA_COSTO} | {time.time() - inicio:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", nargs="?", default="todo", choices=["holm", "costo", "todo"])
    p.add_argument("--pasos", type=int, default=2000)
    p.add_argument("--calentamiento", type=int, default=200)
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    a = p.parse_args()
    if a.modo in ("holm", "todo"):
        modo_holm(a)
    if a.modo in ("costo", "todo"):
        modo_costo(a)


if __name__ == "__main__":
    main()
