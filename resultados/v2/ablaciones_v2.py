import os
import sys
import csv
import json
import time
import random
import argparse
import subprocess

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(RAIZ)

import numpy as np

from ajuste import ejecutar, leer_json, config_de, FIJOS
from entrenar_final_v2 import eleccion_de, lista_calibracion, umbral_conformal, pesos_de, sha256, escribir_json, UNION, NORM_C, ESCENA, CAMPOS_HISTORIAL

MODELOS = ["gru", "cfc"]
SEMILLAS = [42, 43, 44]
VARIANTES = ["sin_camara", "dt_constante", "sin_compuerta", "sin_deteccion", "sin_tamano", "sin_posicion", "sin_tiempo", "sin_humo", "sin_escena",
             "sin_detecciones_fotograma"]
NOMBRE = {"sin_camara": "a. sin contexto de camara en la compuerta", "dt_constante": "b. dt constante de 0.1 s", "sin_compuerta": "c. sin compuerta",
          "umbral_fijo": "d. umbral de alerta fijo 0.5", "sin_deteccion": "e. sin deteccion (d1)", "sin_tamano": "e. sin tamano y crecimiento (d2 a d4)",
          "sin_posicion": "e. sin posicion y movimiento (d5 a d7)", "sin_tiempo": "e. sin comportamiento en el tiempo (d8 y d9)",
          "sin_humo": "e. sin humo (d10 a d12)", "sin_escena": "e. sin escena (d13)", "sin_detecciones_fotograma": "e. sin estadisticas de deteccion del fotograma"}
FINAL = os.path.join("datos_ampliacion", "v2", "final", "corridas")
UMBRALES = os.path.join("resultados", "v2", "final", "umbrales.json")
METRICAS_V2 = os.path.join("resultados", "v2", "prueba", "metricas.json")
CONFIG_CAP5 = os.path.join("resultados", "configuracion_final.json")
PESOS = os.path.join("datos_ampliacion", "v2", "ablaciones")
SALIDA = os.path.join("resultados", "v2", "ablaciones")
MEMORIA = os.path.join(SALIDA, "memoria.jsonl")
PRUEBAS = {"anterior_limpia": "prueba", "nueva": "prueba_nueva"}
TITULO = {"anterior_limpia": "prueba anterior sin fuga", "nueva": "prueba nueva"}
ALFAS = ["0.1", "0.05"]
TIOU = ["0.3", "0.5", "0.7"]
TOL = 1e-9


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def modo_uno(a):
    import torch
    from modelo_escena import perdidas
    from modelos_cap5 import crear_modelo
    from variantes_cap5 import preparar, columnas_x, columnas_c, VARIANTES as TODAS
    from entrenar_temporal import lote
    from entrenar_escena import cargar, frecuencias
    from evaluar_prueba import inferir
    from normalizacion import Normalizador

    if list(TODAS[1:]) != VARIANTES:
        raise SystemExit("la lista de variantes no coincide con variantes_cap5.py")
    if a.variante not in ["completo"] + VARIANTES:
        raise SystemExit(f"variante desconocida: {a.variante}")
    if not torch.cuda.is_available():
        raise SystemExit("no hay cuda")
    dispositivo = "cuda"
    config, epocas_elegidas = eleccion_de(a.modelo)
    cfg = config_de(config)
    epocas = a.epocas or epocas_elegidas
    nombre = f"{a.modelo}_s{a.semilla}"
    carpeta, carpeta_pesos = os.path.join(a.salida, a.variante, nombre), os.path.join(a.pesos, a.variante, nombre)
    random.seed(a.semilla)
    np.random.seed(a.semilla)
    torch.manual_seed(a.semilla)
    torch.cuda.manual_seed_all(a.semilla)
    rng = np.random.default_rng(a.semilla)
    inicio_total = time.time()
    norm_c = Normalizador.cargar(NORM_C)
    ent, info_ent = cargar(UNION, dispositivo)
    ent = preparar(ent, a.variante, norm_c)
    por_video, frec = frecuencias(info_ent)
    videos = sorted(por_video)
    pesos_np = pesos_de(frec, cfg["factor"])
    pesos = torch.tensor(pesos_np, dtype=torch.float32, device=dispositivo)
    lotes_epoca = int(np.ceil(len(info_ent["ventanas"]) / cfg["lote"]))
    modelo = crear_modelo(cfg["modelo"], ent["x"].shape[1], ent["c"].shape[1], cfg["unidades"], FIJOS["dropout"], a.variante == "sin_compuerta").to(dispositivo)
    parametros = sum(x.numel() for x in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["tasa"], weight_decay=FIJOS["decaimiento"])
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epocas_plan * lotes_epoca)
    torch.cuda.synchronize()
    s_carga = time.time() - inicio_total
    print(f"{a.variante} | {nombre} | {config} | entradas {ent['x'].shape[1]} | contexto {ent['c'].shape[1]} | {len(videos)} videos | "
          f"{lotes_epoca} pasos por epoca | {epocas} epocas | plan coseno de {a.epocas_plan} epocas | carga {s_carga:.0f} s", flush=True)
    historial = []
    for epoca in range(1, epocas + 1):
        modelo.train()
        t0 = time.time()
        acum, n_tau = np.zeros(4), 0
        for _ in range(lotes_epoca):
            tramos = []
            for v in rng.integers(0, len(videos), cfg["lote"]):
                vs = por_video[videos[v]]
                a0, a1, _ = vs[rng.integers(0, len(vs))]
                tramos.append((a0, a1))
            b = lote(ent, tramos)
            salida = modelo(b["x"], b["c"], b["ts"])
            total, ln, lr, lt, hay = perdidas(modelo, salida, b["nivel"], b["riesgo"], b["mascara"], b["tau"], b["tau_valida"], pesos)
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), FIJOS["recorte"])
            opt.step()
            plan.step()
            acum += [float(total), float(ln), float(lr), float(lt) if hay else 0.0]
            n_tau += int(bool(hay))
        torch.cuda.synchronize()
        s_ent = time.time() - t0
        historial.append({"epoca": epoca, "tasa": plan.get_last_lr()[0], "perdida_ent": acum[0] / lotes_epoca, "nivel_ent": acum[1] / lotes_epoca,
                          "riesgo_ent": acum[2] / lotes_epoca, "tau_ent": acum[3] / max(1, n_tau), "s_ent": s_ent})
        if epoca == 1 or epoca == epocas or epoca % 10 == 0:
            print(f"epoca {epoca:3d} de {epocas} | perdida ent {historial[-1]['perdida_ent']:.4f} | tasa {historial[-1]['tasa']:.2e} | {s_ent:.1f} s", flush=True)
    s_entrenamiento = time.time() - inicio_total
    estado = {k: v.detach().cpu() for k, v in modelo.state_dict().items()}
    os.makedirs(carpeta, exist_ok=True)
    os.makedirs(carpeta_pesos, exist_ok=True)
    with open(os.path.join(carpeta, "historial.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_HISTORIAL)
        w.writeheader()
        for h in historial:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in h.items()})
    torch.save({"modelo": estado, "tipo": cfg["modelo"], "variante": a.variante, "unidades": cfg["unidades"], "dropout": FIJOS["dropout"],
                "epoca": epocas, "n_x": int(ent["x"].shape[1]), "n_c": int(ent["c"].shape[1]), "columnas_x": columnas_x(a.variante),
                "columnas_c": columnas_c(a.variante), "pesos_nivel": pesos_np.tolist(), "riesgo": "escalon", "lr": cfg["tasa"], "lote": cfg["lote"],
                "semilla": a.semilla, "factor_incipiente": cfg["factor"], "epocas_plan": a.epocas_plan, "config": config, "datos": UNION},
               os.path.join(carpeta_pesos, "final.pt"))
    del ent
    torch.cuda.empty_cache()
    modelo.eval()
    t0 = time.time()
    cal, fuera = lista_calibracion()
    datos, info = cargar(os.path.join(ESCENA, "calibracion.npz"), dispositivo)
    datos = preparar(datos, a.variante, norm_c)
    with torch.no_grad():
        p1, p2, riesgo, tau = inferir(modelo, datos, info, 1.0, 64)
    archivo = np.repeat(info["archivo"], info["inicio"][1:] - info["inicio"][:-1])
    np.savez_compressed(os.path.join(carpeta_pesos, "salidas_calibracion.npz"), t=info["t"], archivo=archivo, p1=p1, p2=p2, riesgo=riesgo, tau=tau)
    umbral, maximo = umbral_conformal(archivo, riesgo, cal)
    escribir_json(os.path.join(carpeta, "umbral.json"), {"umbral_alerta": umbral, "videos_calibracion": len(cal), "fuera_de_la_lista": fuera,
                                                         "videos_sin_secuencias": sorted(v for v in cal if not (archivo == v).any()),
                                                         "riesgo_maximo_por_video": maximo, "dispositivo_inferencia": dispositivo})
    resumen = {"variante": a.variante, "modelo": a.modelo, "config": config, "semilla": a.semilla, "parametros": parametros, "lote": cfg["lote"],
               "tasa": cfg["tasa"], "unidades": cfg["unidades"], "factor_incipiente": cfg["factor"], "epocas": epocas, "epocas_plan": a.epocas_plan,
               "pasos_por_epoca": lotes_epoca, "pasos_totales": epocas * lotes_epoca, "tasa_final": historial[-1]["tasa"],
               "n_x": int(datos["x"].shape[1]), "n_c": int(datos["c"].shape[1]), "videos_entrenamiento": len(videos),
               "ventanas": int(len(info_ent["ventanas"])), "frecuencia_niveles": frec.tolist(), "pesos_nivel": pesos_np.tolist(),
               "perdida_final": {k: historial[-1][k] for k in ("perdida_ent", "nivel_ent", "riesgo_ent", "tau_ent")}, "fijos": FIJOS, "datos": UNION,
               "norm_c": NORM_C, "dispositivo": dispositivo, "s_carga": s_carga, "s_entrenamiento": s_entrenamiento,
               "s_ent_por_epoca": float(np.mean([h["s_ent"] for h in historial])), "memoria_gpu_max_mib": torch.cuda.max_memory_reserved() / 2 ** 20,
               "umbral_alerta": umbral, "videos_calibracion": len(cal), "s_calibracion": time.time() - t0, "s_total": time.time() - inicio_total}
    escribir_json(os.path.join(carpeta, "metricas.json"), resumen)
    print(f"{a.variante} | {nombre}: {epocas} epocas | perdida final {historial[-1]['perdida_ent']:.4f} | umbral 0.1 {umbral['0.1']:.4f}, "
          f"0.05 {umbral['0.05']:.4f} | {resumen['s_total'] / 60:.1f} min", flush=True)


def comando_uno(variante, modelo, semilla, pesos, salida, epocas_plan, epocas=0):
    cmd = [sys.executable, "-X", "faulthandler", "-B", os.path.abspath(__file__), "uno", "--modelo", modelo, "--variante", variante,
           "--semilla", str(semilla), "--pesos", pesos, "--salida", salida, "--epocas_plan", str(epocas_plan)]
    return cmd + (["--epocas", str(epocas)] if epocas else [])


def correr(variante, modelo, semilla, a, pesos, salida):
    from comun import revisar_memoria
    nombre = f"{variante}__{modelo}_s{semilla}"
    if os.path.exists(os.path.join(salida, variante, f"{modelo}_s{semilla}", "metricas.json")):
        print(f"{nombre}: ya hecho", flush=True)
        return
    cmd = comando_uno(variante, modelo, semilla, pesos, salida, a.epocas_plan)
    for intento in range(1, a.reintentos + 2):
        try:
            revisar_memoria(nombre, a.min_libre_gb, MEMORIA)
        except SystemExit:
            print("alto por memoria: libera memoria y vuelve a correr el mismo comando; sigue donde quedo", flush=True)
            raise SystemExit(3)
        inicio = time.strftime("%Y-%m-%d %H:%M:%S")
        codigo = ejecutar(cmd, os.path.join(PESOS, "registros", f"{nombre}.txt"), f"=== intento {intento} | {inicio}")
        if codigo == 0:
            return
        with open(os.path.join(SALIDA, "fallos.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"corrida": nombre, "intento": intento, "codigo": codigo, "inicio": inicio}) + "\n")
        print(f"fallo {nombre} (codigo {codigo}) en el intento {intento} de {a.reintentos + 1}", flush=True)
        time.sleep(15)
    raise SystemExit(f"fallo {nombre} {a.reintentos + 1} veces; vuelve a correr el mismo comando para reintentar")


def modo_verificar(a):
    import torch
    umbrales = leer_json(UMBRALES)
    control = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "modelos": {}}
    for m in MODELOS:
        n = f"{m}_s42"
        nuevo = torch.load(os.path.join(PESOS, "control", "completo", n, "final.pt"), map_location="cpu", weights_only=False)
        ref = torch.load(os.path.join(FINAL, n, "final.pt"), map_location="cpu", weights_only=False)
        claves = sorted(nuevo["modelo"]) == sorted(ref["modelo"])
        dif = max(float((nuevo["modelo"][k].double() - ref["modelo"][k].double()).abs().max()) for k in ref["modelo"]) if claves else float("inf")
        u_nuevo = leer_json(os.path.join(SALIDA, "control", "completo", n, "umbral.json"))["umbral_alerta"]
        u_ref = umbrales[m]["por_semilla"]["42"]
        z1 = np.load(os.path.join(PESOS, "control", "completo", n, "salidas_calibracion.npz"))
        z2 = np.load(os.path.join(FINAL, n, "salidas_calibracion.npz"))
        alineado = bool(np.array_equal(z1["t"], z2["t"]) and np.array_equal(z1["archivo"], z2["archivo"]))
        dif_sal = max(float(np.max(np.abs(z1[k].astype(np.float64) - z2[k]))) for k in ("p1", "p2", "riesgo", "tau")) if alineado else float("inf")
        dif_u = max(abs(u_nuevo[k] - u_ref[k]) for k in ALFAS)
        control["modelos"][m] = {"corrida": n, "mismas_claves": claves, "dif_max_pesos": dif, "dif_max_salidas_calibracion": dif_sal,
                                 "dif_max_umbral": dif_u, "igual": claves and dif == 0.0 and dif_sal == 0.0 and dif_u == 0.0}
        print(f"control {n}: pesos dif max {dif:g} | salidas de calibracion dif max {dif_sal:g} | umbral dif max {dif_u:g} | "
              f"{'igual' if control['modelos'][m]['igual'] else 'distinto'} a datos_ampliacion/v2/final/corridas/{n}", flush=True)
    control["igual"] = all(x["igual"] for x in control["modelos"].values())
    escribir_json(os.path.join(SALIDA, "control.json"), control)
    if not control["igual"]:
        raise SystemExit(4)


def modo_control(a):
    from comun import revisar_memoria
    for m in MODELOS:
        if os.path.exists(os.path.join(SALIDA, "control", "completo", f"{m}_s42", "metricas.json")):
            print(f"control {m}_s42: ya entrenado", flush=True)
            continue
        revisar_memoria(f"control completo {m}_s42", a.min_libre_gb, MEMORIA)
        cmd = comando_uno("completo", m, 42, os.path.join(PESOS, "control"), os.path.join(SALIDA, "control"), a.epocas_plan)
        codigo = ejecutar(cmd, os.path.join(PESOS, "registros", f"control__{m}_s42.txt"), f"=== control | {time.strftime('%Y-%m-%d %H:%M:%S')}")
        if codigo != 0:
            raise SystemExit(f"fallo el control de {m}_s42 (codigo {codigo})")
    r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "verificar"], cwd=RAIZ)
    if r.returncode != 0:
        raise SystemExit("el control no reproduce los modelos finales; no se entrena ninguna ablacion. pasame resultados/v2/ablaciones/control.json")


def modo_todo(a):
    if not os.path.exists(UNION) or sha256(UNION) != leer_json(os.path.join("resultados", "v2", "final", "union.json"))["sha256"]:
        raise SystemExit("falta la union de entrenamiento y validacion o no coincide con resultados/v2/final/union.json")
    c = leer_json(os.path.join(SALIDA, "control.json"))
    if not (c and c.get("igual")):
        print("--- control: variante completa con la semilla 42 (gru y cfc), debe dar los mismos pesos que los modelos finales", flush=True)
        modo_control(a)
    pendientes = [(v, m, s) for m in MODELOS for v in VARIANTES for s in SEMILLAS]
    inicio = time.time()
    print(f"ablaciones: {len(pendientes)} corridas ({len(VARIANTES)} variantes x {len(MODELOS)} modelos x {len(SEMILLAS)} semillas), entrenamiento + validacion",
          flush=True)
    for i, (v, m, s) in enumerate(pendientes, 1):
        print(f"--- {i}/{len(pendientes)}: {v} {m}_s{s} | llevo {(time.time() - inicio) / 60:.0f} min", flush=True)
        correr(v, m, s, a, PESOS, SALIDA)
    print(f"entrenamientos terminados en {(time.time() - inicio) / 3600:.2f} h; ahora la evaluacion en las dos pruebas", flush=True)
    r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "evaluar", "--min_libre_gb", str(a.min_libre_gb)], cwd=RAIZ)
    if r.returncode != 0:
        raise SystemExit(f"fallo la evaluacion (codigo {r.returncode}); los entrenamientos quedan guardados: corre `python resultados/v2/ablaciones_v2.py evaluar`")


def lista_corridas(pesos, salida, exigir):
    lista, faltan = [], []
    for v in VARIANTES:
        for m in MODELOS:
            for s in SEMILLAS:
                n = f"{m}_s{s}"
                c = {"variante": v, "modelo": m, "semilla": s, "nombre": f"{v}__{n}", "pesos": os.path.join(pesos, v, n), "resultados": os.path.join(salida, v, n)}
                if all(os.path.exists(x) for x in (os.path.join(c["pesos"], "final.pt"), os.path.join(c["resultados"], "umbral.json"),
                                                    os.path.join(c["resultados"], "metricas.json"))):
                    lista.append(c)
                else:
                    faltan.append(c["nombre"])
    if exigir and faltan:
        raise SystemExit(f"faltan {len(faltan)} corridas de ablacion (por ejemplo {', '.join(faltan[:3])}); corre primero el modo todo")
    return lista


def inferir_pruebas(lista, conjuntos, ensayo):
    import torch
    from modelos_cap5 import cargar_modelo
    from variantes_cap5 import preparar
    from entrenar_escena import cargar
    from evaluar_prueba import inferir
    from normalizacion import Normalizador
    norm_c = Normalizador.cargar(NORM_C)
    base, reinferencia = {}, {}
    for c in lista:
        for conjunto in sorted(set(conjuntos.values())):
            ruta = os.path.join(c["pesos"], f"salidas_{conjunto}.npz")
            if os.path.exists(ruta) and not ensayo:
                continue
            modelo, estado = cargar_modelo(os.path.join(c["pesos"], "final.pt"), "cuda")
            if estado["variante"] != c["variante"]:
                raise SystemExit(f"{c['nombre']}: la variante guardada es {estado['variante']}")
            if conjunto not in base:
                base[conjunto] = cargar(os.path.join(ESCENA, f"{conjunto}.npz"), "cuda")
            datos, info = base[conjunto]
            t0 = time.time()
            with torch.no_grad():
                p1, p2, riesgo, tau = inferir(modelo, preparar(datos, c["variante"], norm_c), info, 1.0, 64)
            d = {"t": info["t"], "archivo": np.repeat(info["archivo"], np.diff(info["inicio"])), "p1": p1, "p2": p2, "riesgo": riesgo, "tau": tau}
            if ensayo:
                z = np.load(ruta)
                reinferencia[c["nombre"]] = max(float(np.max(np.abs(d[k].astype(np.float64) - z[k]))) for k in ("p1", "p2", "riesgo", "tau"))
            else:
                tmp = ruta[:-4] + ".tmp.npz"
                np.savez_compressed(tmp, **d)
                os.replace(tmp, ruta)
                print(f"{c['nombre']} | {conjunto}: {len(p1)} fotogramas | {time.time() - t0:.1f} s", flush=True)
            del modelo
        torch.cuda.empty_cache()
    return reinferencia


def escenarios_de(ensayo):
    from evaluar_prueba_v2 import escenario, PARTICION, METAS, EXCLUIDOS
    particion = {r["archivo"]: r for r in leer_csv(PARTICION)}
    if ensayo:
        npz = os.path.join(ESCENA, "calibracion.npz")
        return {esc: escenario(esc, "calibracion", particion, METAS, npz, ("ia",)) for esc in PRUEBAS}, {esc: "calibracion" for esc in PRUEBAS}
    excl = sorted(r["archivo"] for r in leer_csv(EXCLUIDOS))
    no_limpios = sorted(v for v, r in particion.items() if r["conjunto"] == "prueba" and r["prueba_limpia"] != "si")
    if excl != no_limpios:
        raise SystemExit("prueba_excluidos.csv no coincide con la columna prueba_limpia de la particion v2")
    esc = {"anterior_limpia": escenario("anterior_limpia", "prueba", particion, METAS, os.path.join(ESCENA, "prueba.npz"), ("ia",), excl),
           "nueva": escenario("nueva", "prueba_nueva", particion, METAS, os.path.join(ESCENA, "prueba_nueva.npz"), ("ia",))}
    return esc, dict(PRUEBAS)


def cargar_salidas(ruta, e):
    z = np.load(ruta)
    d = {k: z[k] for k in ("t", "archivo", "p1", "p2", "riesgo", "tau")}
    if not (np.array_equal(d["t"], e["t"]) and np.array_equal(d["archivo"], e["archivo"])):
        raise SystemExit(f"{ruta} no esta alineado con los vectores")
    return d


def dif(x, y):
    if x is None or y is None:
        return 0.0 if x is None and y is None else float("inf")
    return abs(float(x) - float(y))


def control_completo(res, guardado):
    peor, n = 0.0, 0
    for nombre, x in res.items():
        y = guardado[nombre]["ia"]
        x = x["ia"]
        pares = [(x["f1"], y["f1"]), (x["kappa"], y["kappa"]), (x["exactitud"], y["exactitud"])] + list(zip(x["f1_clase"], y["f1_clase"]))
        pares += [(x["map"][u]["promedio"], y["map"][u]["promedio"]) for u in TIOU]
        for alfa in ALFAS:
            pares += [(x["alerta"][alfa][k], y["alerta"][alfa][k]) for k in ("fpr_sin_fuego", "fpr_controlado", "ewt_mediana", "antes_del_cambio", "sin_alerta")]
        pares += [(x["confiabilidad"][k], y["confiabilidad"][k]) for k in ("ece", "brier")] + [(x["tau"][k], y["tau"][k]) for k in ("mae_s", "mediana_s")]
        for u, w in pares:
            n += 1
            peor = max(peor, dif(u, w))
    return {"comparaciones": n, "dif_max": peor, "igual": peor <= TOL}


def media(xs):
    v = [x for x in xs if x is not None]
    return (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else None) if v else (None, None)


def sin_matrices(r):
    return {c: {k: v for k, v in x.items() if k != "conf_videos"} for c, x in r.items()}


def modo_evaluar(a):
    from comun import revisar_memoria
    destino = os.path.join(PESOS, "ensayo") if a.ensayo else SALIDA
    revisar_memoria("evaluacion de las ablaciones" + (" (ensayo con la calibracion)" if a.ensayo else ""), a.min_libre_gb,
                    os.path.join(destino, "memoria.jsonl"))
    import torch
    from evaluacion_cap5 import decidir, medir, pesos_bootstrap, muestras_modelo, ic, p_normal, holm
    from evaluacion_cap5 import pred_modelo
    from salidas_congeladas import leer_config
    if not torch.cuda.is_available():
        raise SystemExit("no hay cuda")
    inicio = time.time()
    lista = lista_corridas(a.pesos, a.salida, not a.ensayo)
    print(f"{len(lista)} corridas de ablacion disponibles", flush=True)
    escenarios, conjuntos = escenarios_de(a.ensayo)
    reinferencia = inferir_pruebas(lista, conjuntos, a.ensayo)
    dec = leer_config(CONFIG_CAP5)["decision"]
    umbrales = leer_json(UMBRALES)
    res, umbral_fijo = {esc: {} for esc in escenarios}, {esc: {} for esc in escenarios}
    for esc, e in escenarios.items():
        conjunto = conjuntos[esc]
        for m in MODELOS:
            for s in SEMILLAS:
                n = f"{m}_s{s}"
                d = cargar_salidas(os.path.join(FINAL, n, f"salidas_{conjunto}.npz"), e)
                pred = pred_modelo(e["t"], e["archivo"], d["p1"], d["p2"], d["riesgo"], d["tau"], e["cache"])
                final, t_alerta = decidir(pred, umbrales[m]["por_semilla"][str(s)], dec)
                res[esc][f"completo__{n}"] = medir(pred, final, t_alerta, e["refs"], e["sin_fuego"], e["tau_ref"], True)
                final_f, t_fijo = decidir(pred, None, dec, umbral_fijo=0.5)
                umbral_fijo[esc][n] = {"ia": medir(pred, final_f, {"0.1": t_fijo["0.1"]}, e["refs"], e["sin_fuego"], None, False)["ia"]["alerta"]["0.1"]}
        for c in lista:
            d = cargar_salidas(os.path.join(c["pesos"], f"salidas_{conjunto}.npz"), e)
            u = leer_json(os.path.join(c["resultados"], "umbral.json"))["umbral_alerta"]
            pred = pred_modelo(e["t"], e["archivo"], d["p1"], d["p2"], d["riesgo"], d["tau"], e["cache"])
            final, t_alerta = decidir(pred, u, dec)
            res[esc][c["nombre"]] = medir(pred, final, t_alerta, e["refs"], e["sin_fuego"], e["tau_ref"], True)
        print(f"{TITULO[esc]}: medidas {len(res[esc])} corridas", flush=True)
    controles = {"reinferencia_ensayo_dif_max": max(reinferencia.values()) if reinferencia else None}
    if not a.ensayo:
        guardado = leer_json(METRICAS_V2)["corridas"]
        controles["completo_contra_metricas_v2"] = {esc: control_completo({k.split("__")[1]: v for k, v in res[esc].items() if k.startswith("completo__")},
                                                                         guardado[esc]) for esc in escenarios}
        for esc, x in controles["completo_contra_metricas_v2"].items():
            print(f"control: sistema completo (semillas 42 a 44) en la {TITULO[esc]} contra resultados/v2/prueba/metricas.json: "
                  f"{x['comparaciones']} valores, dif max {x['dif_max']:.2e}", flush=True)
        if not all(x["igual"] for x in controles["completo_contra_metricas_v2"].values()):
            escribir_json(os.path.join(destino, "controles_fallidos.json"), controles)
            raise SystemExit("el sistema completo no reproduce resultados/v2/prueba/metricas.json; no se comparan las ablaciones")
    pruebas, base, variantes = [], {}, {}
    for esc, e in escenarios.items():
        pesos = pesos_bootstrap(e["refs"], 1000, 42)["ia"]
        for m in MODELOS:
            b = muestras_modelo([res[esc][f"completo__{m}_s{s}"]["ia"]["conf_videos"] for s in SEMILLAS], pesos)
            base[(esc, m)] = b
            for v in VARIANTES:
                nombres = [f"{v}__{m}_s{s}" for s in SEMILLAS if f"{v}__{m}_s{s}" in res[esc]]
                if len(nombres) < len(SEMILLAS):
                    continue
                bv = muestras_modelo([res[esc][n]["ia"]["conf_videos"] for n in nombres], pesos)
                variantes[(esc, m, v)] = bv
                d_p, d_s = bv["f1"][0] - b["f1"][0], bv["f1"][1] - b["f1"][1]
                k_p, k_s = bv["kappa"][0] - b["kappa"][0], bv["kappa"][1] - b["kappa"][1]
                pruebas.append({"prueba": esc, "modelo": m, "variante": v, "metrica": "f1", "completo": b["f1"][0], "completo_sd": b["f1_sd"],
                                "variante_f1": bv["f1"][0], "variante_f1_sd": bv["f1_sd"], "punto": float(d_p), "ic": ic(d_s), "p": p_normal(d_p, d_s),
                                "kappa_completo": b["kappa"][0], "kappa_variante": bv["kappa"][0], "kappa_dif": float(k_p), "kappa_dif_ic": ic(k_s)})
    holm(pruebas)
    fijo = {}
    for esc in escenarios:
        for m in MODELOS:
            con = [res[esc][f"completo__{m}_s{s}"]["ia"]["alerta"]["0.1"] for s in SEMILLAS]
            fij = [umbral_fijo[esc][f"{m}_s{s}"]["ia"] for s in SEMILLAS]
            fijo[f"{esc}|{m}"] = {k: {"conformal": media([x[k] for x in con]), "fijo": media([x[k] for x in fij])}
                                  for k in ("fpr_sin_fuego", "fpr_controlado", "ewt_mediana", "antes_del_cambio", "sin_alerta")}
            fijo[f"{esc}|{m}"]["n"] = {k: con[0][k] for k in ("n_sin_fuego", "n_controlado", "n_cambio")}
    entrenamiento = {}
    for c in lista:
        x = leer_json(os.path.join(c["resultados"], "metricas.json"))
        entrenamiento[c["nombre"]] = {k: x[k] for k in ("epocas", "parametros", "n_x", "n_c", "s_total", "umbral_alerta")}
    pr = {esc: {"conjunto": conjuntos[esc], "titulo": TITULO[esc], "videos_fuego": len(e["refs"]["ia"]["nivel"]), "sin_fuego": len(e["sin_fuego"]),
                "segundos": np.asarray(res[esc][f"completo__gru_s42"]["ia"]["conf"]).sum(1).tolist()} for esc, e in escenarios.items()}
    salida = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "ensayo": a.ensayo, "pruebas": pr, "decision": dec, "controles": controles,
              "holm": {"familia": "ablaciones, f1 macro, referencia de la ia", "comparaciones": len(pruebas), "alfa": 0.05,
                       "significativas": int(sum(x["significativa_holm"] for x in pruebas)),
                       "ic_sin_el_cero": int(sum(x["significativa_sin_correccion"] for x in pruebas))},
              "completo": {f"{esc}|{m}": {"f1": [b["f1"][0], b["f1_sd"]], "kappa": [b["kappa"][0], b["kappa_sd"]]} for (esc, m), b in base.items()},
              "comparaciones": pruebas, "umbral_fijo": fijo, "entrenamiento": entrenamiento,
              "corridas": {esc: {n: sin_matrices(r) for n, r in res[esc].items()} for esc in escenarios}, "segundos": time.time() - inicio}
    escribir_json(os.path.join(destino, "resultados.json"), salida)
    informe(salida, os.path.join(destino, "resultados.md"))
    print(f"ablaciones evaluadas: {os.path.join(destino, 'resultados.md')} | holm: {salida['holm']['significativas']} de {len(pruebas)} | "
          f"{(time.time() - inicio) / 60:.1f} min", flush=True)


def fmt(x, d=3, signo=False):
    if x is None:
        return "-"
    return f"{x:+.{d}f}" if signo else f"{x:.{d}f}"


def informe(r, ruta):
    L = []
    if r["ensayo"]:
        L += ["# ensayo de la evaluacion de las ablaciones con la calibracion (no es la prueba)", "",
              "la calibracion reemplaza a las dos pruebas; estos numeros no son resultados y no se usan para nada.", ""]
    else:
        L += ["# ablaciones con los modelos de la fase 3 (cuadro 5.6)", "",
              f"fecha: {r['fecha'][:10]}. generado con `python resultados/v2/ablaciones_v2.py todo` (o `evaluar`).", ""]
    L += ["- gru y cfc con la configuracion elegida en el ajuste y sus epocas, entrenados con entrenamiento + validacion como los modelos finales; "
          "semillas 42 a 44; una pieza quitada a la vez; umbral de alerta recalibrado con los 51 videos de calibracion (alfa 0.1 y 0.05).",
          "- sistema completo = modelos finales del paso 5 con las mismas semillas (42 a 44).",
          "- decision: umbrales de coral 0.5 / 0.5, histeresis de 2 s, nivel por segundo por mayoria; referencia de la ia.",
          "- diferencia = f1 macro de la variante menos el del sistema completo (media de 3 semillas); ic 95 % pareado por bootstrap de videos "
          "(1000 remuestreos, semilla 42); p por la aproximacion normal; holm al 5 % sobre las "
          f"{r['holm']['comparaciones']} comparaciones (familia de la ia).",
          "- f. sin compensacion de camara no se corrio (requiere reprocesar los videos).", "",
          "| prueba | videos con fuego | videos sin fuego | segundos controlado / incipiente / incontrolado |", "|---|---|---|---|"]
    for esc, p in r["pruebas"].items():
        L.append(f"| {p['titulo']} | {p['videos_fuego']} | {p['sin_fuego']} | " + " / ".join(str(int(s)) for s in p["segundos"]) + " |")
    L += ["", "## diferencia de f1 macro frente al sistema completo", ""]
    cab = [f"{m} {TITULO[esc]}" for m in MODELOS for esc in r["pruebas"]]
    L += ["| variante | " + " | ".join(cab) + " |", "|---|" + "---|" * len(cab)]
    L.append("| sistema completo (f1) | " + " | ".join(f"{fmt(r['completo'][f'{esc}|{m}']['f1'][0])} +- {fmt(r['completo'][f'{esc}|{m}']['f1'][1])}"
                                                   for m in MODELOS for esc in r["pruebas"]) + " |")
    por = {(x["prueba"], x["modelo"], x["variante"]): x for x in r["comparaciones"]}
    for v in VARIANTES[:3] + ["umbral_fijo"] + VARIANTES[3:]:
        if v == "umbral_fijo":
            L.append(f"| {NOMBRE[v]} | " + " | ".join("+0.000 (no cambia el nivel)" for _ in cab) + " |")
            continue
        celdas = []
        for m in MODELOS:
            for esc in r["pruebas"]:
                x = por.get((esc, m, v))
                celdas.append("-" if x is None else f"{fmt(x['punto'], 3, True)} [{fmt(x['ic'][0], 3, True)}, {fmt(x['ic'][1], 3, True)}]"
                              + ("*" if x["significativa_holm"] else ""))
        L.append(f"| {NOMBRE[v]} | " + " | ".join(celdas) + " |")
    L += ["", f"- holm: {r['holm']['significativas']} de {r['holm']['comparaciones']} significativas (*); sin corregir, {r['holm']['ic_sin_el_cero']} ic no incluyen el cero.",
          "", "## detalle de cada comparacion", "",
          "| prueba | modelo | variante | f1 completo | f1 variante | diferencia [ic 95 %] | p | p de holm | kappa completo | kappa variante | diferencia de kappa [ic 95 %] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["comparaciones"]:
        L.append(f"| {TITULO[x['prueba']]} | {x['modelo']} | {NOMBRE[x['variante']]} | {fmt(x['completo'])} +- {fmt(x['completo_sd'])} | "
                 f"{fmt(x['variante_f1'])} +- {fmt(x['variante_f1_sd'])} | {fmt(x['punto'], 3, True)} [{fmt(x['ic'][0], 3, True)}, {fmt(x['ic'][1], 3, True)}] | "
                 f"{x['p']:.4f} | {x['p_holm']:.4f} | {fmt(x['kappa_completo'])} | {fmt(x['kappa_variante'])} | "
                 f"{fmt(x['kappa_dif'], 3, True)} [{fmt(x['kappa_dif_ic'][0], 3, True)}, {fmt(x['kappa_dif_ic'][1], 3, True)}] |")
    L += ["", "## d. umbral de alerta fijo 0.5 (sin reentrenar, modelos finales con semillas 42 a 44, alfa 0.1)", "",
          "| prueba | modelo | falsas alarmas sin fuego: conformal / fijo | en controlados: conformal / fijo | ewt mediana (s): conformal / fijo | "
          "antes del cambio: conformal / fijo | sin alerta: conformal / fijo |", "|---|---|---|---|---|---|---|"]
    for clave, x in r["umbral_fijo"].items():
        esc, m = clave.split("|")
        n = x["n"]
        L.append(f"| {TITULO[esc]} | {m} | {fmt(x['fpr_sin_fuego']['conformal'][0])} / {fmt(x['fpr_sin_fuego']['fijo'][0])} (de {n['n_sin_fuego']}) | "
                 f"{fmt(x['fpr_controlado']['conformal'][0])} / {fmt(x['fpr_controlado']['fijo'][0])} (de {n['n_controlado']}) | "
                 f"{fmt(x['ewt_mediana']['conformal'][0], 1, True)} / {fmt(x['ewt_mediana']['fijo'][0], 1, True)} | "
                 f"{fmt(x['antes_del_cambio']['conformal'][0], 1)} / {fmt(x['antes_del_cambio']['fijo'][0], 1)} de {n['n_cambio']} | "
                 f"{fmt(x['sin_alerta']['conformal'][0], 1)} / {fmt(x['sin_alerta']['fijo'][0], 1)} |")
    c = r["controles"]
    L += ["", "## controles", ""]
    if r["ensayo"]:
        L.append(f"- reinferencia de la calibracion contra las salidas guardadas al entrenar: dif max {fmt(c['reinferencia_ensayo_dif_max'], 2)}.")
    else:
        for esc, x in c["completo_contra_metricas_v2"].items():
            L.append(f"- sistema completo (semillas 42 a 44) en la {TITULO[esc]} contra `resultados/v2/prueba/metricas.json`: {x['comparaciones']} valores, "
                     f"dif max {x['dif_max']:.2e}.")
        ctl = leer_json(os.path.join(SALIDA, "control.json"))
        if ctl:
            for m, x in ctl["modelos"].items():
                L.append(f"- control de entrenamiento: variante completa {x['corrida']} con este script contra `datos_ampliacion/v2/final/corridas/{x['corrida']}`: "
                         f"pesos dif max {x['dif_max_pesos']:g}, salidas de calibracion {x['dif_max_salidas_calibracion']:g}, umbral {x['dif_max_umbral']:g}.")
    L.append(f"- tiempo de la evaluacion: {r['segundos'] / 60:.1f} min.")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["todo", "control", "verificar", "uno", "evaluar"])
    p.add_argument("--modelo", choices=MODELOS, default="gru")
    p.add_argument("--variante", default="completo")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--epocas", type=int, default=0)
    p.add_argument("--epocas_plan", type=int, default=120)
    p.add_argument("--pesos", default=os.path.join(PESOS, "corridas"))
    p.add_argument("--salida", default=os.path.join(SALIDA, "corridas"))
    p.add_argument("--ensayo", action="store_true")
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    p.add_argument("--reintentos", type=int, default=2)
    a = p.parse_args()
    {"todo": modo_todo, "control": modo_control, "verificar": modo_verificar, "uno": modo_uno, "evaluar": modo_evaluar}[a.modo](a)


if __name__ == "__main__":
    main()
