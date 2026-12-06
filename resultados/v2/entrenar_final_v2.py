import os
import sys
import csv
import json
import time
import random
import hashlib
import argparse

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(RAIZ)

import numpy as np

from ajuste import ejecutar, leer_json, config_de, FIJOS

ESCENA = os.path.join("datos_ampliacion", "escena_v2")
UNION = os.path.join(ESCENA, "entrenamiento_validacion.npz")
NORM_C = os.path.join("resultados", "v2", "escena", "normalizacion_contexto.json")
PARTICION = os.path.join("resultados", "v2", "particion", "particion.csv")
RESUMEN_PARTICION = os.path.join("resultados", "v2", "particion", "resumen.json")
METAS = os.path.join("resultados", "v2", "particion", "metas.csv")
AJUSTE = os.path.join("resultados", "v2", "ajuste")
PESOS = os.path.join("datos_ampliacion", "v2", "final")
SALIDA = os.path.join("resultados", "v2", "final")
MEMORIA = os.path.join(SALIDA, "memoria.jsonl")
MODELOS = ["gru", "lstm", "cfc", "mamba"]
SEMILLAS = [42, 43, 44, 45, 46]
ALFAS = (0.10, 0.05)
POR_FOTOGRAMA = ["x", "c", "dt", "t", "nivel", "riesgo", "mascara", "tau", "tau_mascara", "con_larga", "sin_tray"]
POR_SECUENCIA = ["seq_archivo", "seq_tramo", "seq_ref_humano"]
CAMPOS_HISTORIAL = ["epoca", "tasa", "perdida_ent", "nivel_ent", "riesgo_ent", "tau_ent", "s_ent"]


def escribir_json(ruta, d):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def eleccion_de(modelo):
    eleccion = leer_json(os.path.join(AJUSTE, "eleccion.json"))
    epocas = leer_json(os.path.join(AJUSTE, "epocas_elegidas.json"))["modelos"]
    config = eleccion[modelo]["config"]
    if epocas[modelo]["config"] != config:
        raise SystemExit(f"epocas_elegidas.json y eleccion.json no coinciden para {modelo}")
    return config, int(epocas[modelo]["epocas_elegidas"])


def lista_calibracion(particion=PARTICION, resumen=RESUMEN_PARTICION, quitar=True):
    filas = leer_csv(particion)
    fuera = set()
    if quitar:
        dec = leer_json(resumen)["decisiones"]
        fuera = {d["archivo"] for d in dec["fuera_de_recalibracion_paso5"]}
    cal = sorted(r["archivo"] for r in filas if r["conjunto"] == "calibracion" and r["calibra_umbral"] == "si" and r["archivo"] not in fuera)
    if quitar and len(cal) != dec["videos_umbral_paso5"]:
        raise SystemExit(f"la lista de calibracion tiene {len(cal)} videos y la decision dice {dec['videos_umbral_paso5']}")
    return cal, sorted(fuera)


def umbral_conformal(archivo, riesgo, cal):
    maximo = {}
    for v in cal:
        sel = archivo == v
        maximo[v] = max(0.0, float(riesgo[sel].max())) if sel.any() else 0.0
    puntajes = sorted(maximo[v] for v in cal)
    n = len(puntajes)
    umbral = {}
    for alfa in ALFAS:
        k = int(np.ceil((n + 1) * (1.0 - alfa)))
        umbral[f"{alfa:g}"] = puntajes[k - 1] if k <= n else float("inf")
    return umbral, maximo


def info_de(z):
    return {"inicio": z["seq_inicio"], "ventanas": z["ventanas"], "mascara": z["mascara"], "nivel": z["nivel"], "archivo": z["seq_archivo"]}


def pesos_de(frec, factor):
    p = np.minimum(1.0 / (3.0 * np.maximum(frec, 1e-9)), FIJOS["tope_peso"])
    p[1] *= factor
    return p


def modo_unir(a):
    from entrenar_escena import frecuencias
    ent = np.load(os.path.join(ESCENA, "entrenamiento.npz"))
    val = np.load(os.path.join(ESCENA, "validacion.npz"))
    for k in ("columnas_x", "columnas_c"):
        if not np.array_equal(ent[k], val[k]):
            raise SystemExit(f"{k} distinto entre entrenamiento y validacion")
    claves = set(POR_FOTOGRAMA + POR_SECUENCIA + ["seq_inicio", "ventanas", "columnas_x", "columnas_c"])
    if set(ent.files) != claves or set(val.files) != claves:
        raise SystemExit("las claves de los npz no son las esperadas")
    comunes = sorted(set(ent["seq_archivo"].tolist()) & set(val["seq_archivo"].tolist()))
    if comunes:
        raise SystemExit(f"videos en entrenamiento y validacion a la vez: {comunes[:5]}")
    n_f, n_s = len(ent["t"]), len(ent["seq_archivo"])
    salida = {k: np.concatenate([ent[k], val[k]]) for k in POR_FOTOGRAMA + POR_SECUENCIA}
    salida["seq_inicio"] = np.concatenate([ent["seq_inicio"], val["seq_inicio"][1:] + n_f])
    vv = val["ventanas"].copy()
    vv[:, 0] += n_s
    salida["ventanas"] = np.concatenate([ent["ventanas"], vv])
    salida["columnas_x"], salida["columnas_c"] = ent["columnas_x"], ent["columnas_c"]
    np.savez_compressed(a.union, **salida)
    u = np.load(a.union)
    control = {}
    control["fotogramas_iguales"] = all(np.array_equal(u[k][:n_f], ent[k]) and np.array_equal(u[k][n_f:], val[k]) for k in POR_FOTOGRAMA)
    control["secuencias_iguales"] = all(np.array_equal(u[k][:n_s], ent[k]) and np.array_equal(u[k][n_s:], val[k]) for k in POR_SECUENCIA)
    ini_u, ini_e, ini_v = u["seq_inicio"], ent["seq_inicio"], val["seq_inicio"]
    vu, ve, vv0 = u["ventanas"], ent["ventanas"], val["ventanas"]
    inicio_u = ini_u[vu[:, 0]] + vu[:, 1]
    inicio_o = np.concatenate([ini_e[ve[:, 0]] + ve[:, 1], ini_v[vv0[:, 0]] + vv0[:, 1] + n_f])
    largo_u = vu[:, 2] - vu[:, 1]
    largo_o = np.concatenate([ve[:, 2] - ve[:, 1], vv0[:, 2] - vv0[:, 1]])
    archivo_u = u["seq_archivo"][vu[:, 0]]
    archivo_o = np.concatenate([ent["seq_archivo"][ve[:, 0]], val["seq_archivo"][vv0[:, 0]]])
    control["ventanas_iguales"] = bool(np.array_equal(inicio_u, inicio_o) and np.array_equal(largo_u, largo_o) and np.array_equal(archivo_u, archivo_o))
    control["secuencias_contiguas"] = bool(ini_u[0] == 0 and ini_u[-1] == len(u["t"]) and np.all(np.diff(ini_u) > 0))
    _, f_ent = frecuencias(info_de(ent))
    _, f_union = frecuencias(info_de(u))
    eleccion = leer_json(os.path.join(AJUSTE, "eleccion.json"))
    pesos = {}
    for m in MODELOS:
        cfg = config_de(eleccion[m]["config"])
        m4 = leer_json(os.path.join(AJUSTE, "corridas", f"{eleccion[m]['config']}_s42", "metricas.json"))
        pesos[m] = {"config": eleccion[m]["config"], "factor_incipiente": cfg["factor"], "pesos_entrenamiento": pesos_de(f_ent, cfg["factor"]).tolist(),
                    "pesos_paso4_metricas": m4["pesos_nivel"], "pesos_entrenamiento_validacion": pesos_de(f_union, cfg["factor"]).tolist(),
                    "lote": cfg["lote"], "pasos_por_epoca_entrenamiento": int(np.ceil(len(ent["ventanas"]) / cfg["lote"])),
                    "pasos_por_epoca_entrenamiento_validacion": int(np.ceil(len(u["ventanas"]) / cfg["lote"]))}
        control[f"pesos_iguales_paso4_{m}"] = bool(np.allclose(pesos[m]["pesos_entrenamiento"], m4["pesos_nivel"], rtol=0, atol=1e-12))
    resumen = {"fecha": time.strftime("%Y-%m-%d"), "archivo": a.union.replace("\\", "/"), "sha256": sha256(a.union),
               "entrenamiento": {"videos": int(len(set(ent["seq_archivo"].tolist()))), "secuencias": n_s, "fotogramas": n_f, "ventanas": int(len(ent["ventanas"]))},
               "validacion": {"videos": int(len(set(val["seq_archivo"].tolist()))), "secuencias": int(len(val["seq_archivo"])), "fotogramas": int(len(val["t"])),
                              "ventanas": int(len(val["ventanas"]))},
               "union": {"videos": int(len(set(u["seq_archivo"].tolist()))), "secuencias": int(len(u["seq_archivo"])), "fotogramas": int(len(u["t"])),
                         "ventanas": int(len(u["ventanas"]))},
               "normalizacion": "la del paso 4 (ajustada solo con el entrenamiento v2); la validacion ya estaba normalizada con ella",
               "frecuencia_niveles": {"entrenamiento": f_ent.tolist(), "entrenamiento_validacion": f_union.tolist()},
               "pesos": pesos, "control": control}
    escribir_json(os.path.join(SALIDA, "union.json"), resumen)
    ok = all(control.values())
    print(f"union: {resumen['union']['videos']} videos, {resumen['union']['secuencias']} secuencias, {resumen['union']['fotogramas']} fotogramas, "
          f"{resumen['union']['ventanas']} ventanas | controles {'bien' if ok else 'con fallas'}: {json.dumps(control)}", flush=True)
    if not ok:
        raise SystemExit("fallo algun control de la union")


def modo_uno(a):
    import torch
    from modelo_escena import perdidas
    from modelos_cap5 import crear_modelo
    from variantes_cap5 import preparar, columnas_x, columnas_c
    from entrenar_temporal import lote, verdad_escena
    from entrenar_escena import cargar, evaluar, frecuencias
    from evaluar_prueba import inferir
    from normalizacion import Normalizador

    if not torch.cuda.is_available():
        raise SystemExit("no hay cuda")
    dispositivo = "cuda"
    config, epocas_elegidas = eleccion_de(a.modelo)
    cfg = config_de(config)
    epocas = a.epocas or epocas_elegidas
    nombre = f"{a.modelo}_s{a.semilla}"
    carpeta, carpeta_pesos = os.path.join(a.salida, nombre), os.path.join(a.pesos, nombre)
    random.seed(a.semilla)
    np.random.seed(a.semilla)
    torch.manual_seed(a.semilla)
    torch.cuda.manual_seed_all(a.semilla)
    rng = np.random.default_rng(a.semilla)
    inicio_total = time.time()
    norm_c = Normalizador.cargar(a.norm_c)
    ent, info_ent = cargar(a.datos, dispositivo)
    ent = preparar(ent, FIJOS["variante"], norm_c)
    por_video, frec = frecuencias(info_ent)
    videos = sorted(por_video)
    pesos_np = pesos_de(frec, cfg["factor"])
    pesos = torch.tensor(pesos_np, dtype=torch.float32, device=dispositivo)
    lotes_epoca = int(np.ceil(len(info_ent["ventanas"]) / cfg["lote"]))
    modelo = crear_modelo(cfg["modelo"], ent["x"].shape[1], ent["c"].shape[1], cfg["unidades"], FIJOS["dropout"], False).to(dispositivo)
    parametros = sum(x.numel() for x in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["tasa"], weight_decay=FIJOS["decaimiento"])
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epocas_plan * lotes_epoca)
    torch.cuda.synchronize()
    s_carga = time.time() - inicio_total
    print(f"{nombre} | {config} | {len(videos)} videos, {len(info_ent['ventanas'])} ventanas | {lotes_epoca} pasos por epoca | {epocas} epocas | "
          f"plan coseno de {a.epocas_plan} epocas | carga {s_carga:.0f} s", flush=True)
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
        print(f"epoca {epoca:3d} de {epocas} | perdida ent {historial[-1]['perdida_ent']:.4f} (nivel {historial[-1]['nivel_ent']:.4f}, "
              f"riesgo {historial[-1]['riesgo_ent']:.4f}, tau {historial[-1]['tau_ent']:.4f}) | tasa {historial[-1]['tasa']:.2e} | {s_ent:.1f} s", flush=True)
    s_entrenamiento = time.time() - inicio_total
    estado = {k: v.detach().cpu() for k, v in modelo.state_dict().items()}
    resumen = {"modelo": a.modelo, "config": config, "semilla": a.semilla, "parametros": parametros, "lote": cfg["lote"], "tasa": cfg["tasa"],
               "unidades": cfg["unidades"], "factor_incipiente": cfg["factor"], "epocas": epocas, "epocas_plan": a.epocas_plan,
               "pasos_por_epoca": lotes_epoca, "pasos_totales": epocas * lotes_epoca, "t_max_pasos": a.epocas_plan * lotes_epoca,
               "tasa_final": historial[-1]["tasa"], "videos_entrenamiento": len(videos), "ventanas": int(len(info_ent["ventanas"])),
               "frecuencia_niveles": frec.tolist(), "pesos_nivel": pesos_np.tolist(), "perdida_final": {k: historial[-1][k] for k in ("perdida_ent", "nivel_ent", "riesgo_ent", "tau_ent")},
               "log_var_final": estado["log_var"].tolist(), "fijos": FIJOS, "datos": a.datos, "norm_c": a.norm_c, "dispositivo": dispositivo,
               "s_carga": s_carga, "s_entrenamiento": s_entrenamiento, "s_ent_por_epoca": float(np.mean([h["s_ent"] for h in historial])),
               "memoria_gpu_max_mib": torch.cuda.max_memory_reserved() / 2 ** 20}
    os.makedirs(carpeta, exist_ok=True)
    with open(os.path.join(carpeta, "historial.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_HISTORIAL)
        w.writeheader()
        for h in historial:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in h.items()})
    if not a.sin_guardar:
        os.makedirs(carpeta_pesos, exist_ok=True)
        torch.save({"modelo": estado, "tipo": cfg["modelo"], "variante": FIJOS["variante"], "unidades": cfg["unidades"], "dropout": FIJOS["dropout"],
                    "epoca": epocas, "n_x": int(ent["x"].shape[1]), "n_c": int(ent["c"].shape[1]), "columnas_x": columnas_x(FIJOS["variante"]),
                    "columnas_c": columnas_c(FIJOS["variante"]), "pesos_nivel": pesos_np.tolist(), "riesgo": "escalon", "lr": cfg["tasa"],
                    "lote": cfg["lote"], "semilla": a.semilla, "factor_incipiente": cfg["factor"], "epocas_plan": a.epocas_plan, "config": config,
                    "datos": a.datos}, os.path.join(carpeta_pesos, "final.pt"))
    del ent
    torch.cuda.empty_cache()
    modelo.eval()
    lote_inf = 4 if cfg["modelo"] == "mamba" else 64
    if a.evaluar_validacion:
        val, info_val = cargar(os.path.join(ESCENA, "validacion.npz"), dispositivo)
        val = preparar(val, FIJOS["variante"], norm_c)
        metas = {m["archivo"]: m for m in leer_csv(METAS) if m["fuente"] == "ia" and m["conjunto"] == "validacion"}
        r = evaluar(modelo, val, info_val, verdad_escena(metas, sorted(metas)), pesos, 8 if cfg["modelo"] == "mamba" else 64)
        resumen["validacion_control"] = {"f1_escena": r["f1_escena"], "perdida": r["perdida"]}
        del val
    if not a.sin_calibracion:
        t0 = time.time()
        cal, fuera = lista_calibracion()
        datos, info = cargar(os.path.join(ESCENA, "calibracion.npz"), dispositivo)
        datos = preparar(datos, FIJOS["variante"], norm_c)
        with torch.no_grad():
            p1, p2, riesgo, tau = inferir(modelo, datos, info, 1.0, lote_inf)
        largos = info["inicio"][1:] - info["inicio"][:-1]
        archivo = np.repeat(info["archivo"], largos)
        os.makedirs(carpeta_pesos, exist_ok=True)
        np.savez_compressed(os.path.join(carpeta_pesos, "salidas_calibracion.npz"), t=info["t"], archivo=archivo, p1=p1, p2=p2, riesgo=riesgo, tau=tau)
        umbral, maximo = umbral_conformal(archivo, riesgo, cal)
        escribir_json(os.path.join(carpeta, "umbral.json"), {"umbral_alerta": umbral, "videos_calibracion": len(cal), "fuera_de_la_lista": fuera,
                                                             "videos_sin_secuencias": sorted(v for v in cal if not (archivo == v).any()),
                                                             "riesgo_maximo_por_video": maximo, "dispositivo_inferencia": dispositivo})
        resumen.update({"umbral_alerta": umbral, "videos_calibracion": len(cal), "s_calibracion": time.time() - t0})
    resumen["s_total"] = time.time() - inicio_total
    with open(os.path.join(carpeta, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=1)
    extra = (f" | umbral 0.1 {resumen['umbral_alerta']['0.1']:.4f}, 0.05 {resumen['umbral_alerta']['0.05']:.4f}" if "umbral_alerta" in resumen else "")
    extra += f" | f1 escena validacion {resumen['validacion_control']['f1_escena']:.6f}" if "validacion_control" in resumen else ""
    print(f"{nombre}: {epocas} epocas, {epocas * lotes_epoca} pasos | perdida final {historial[-1]['perdida_ent']:.4f}{extra} | "
          f"{resumen['s_total'] / 60:.1f} min", flush=True)


def correr(modelo, semilla, a):
    from comun import revisar_memoria
    nombre = f"{modelo}_s{semilla}"
    if os.path.exists(os.path.join(SALIDA, "corridas", nombre, "metricas.json")):
        print(f"{nombre}: ya hecho", flush=True)
        return
    cmd = [sys.executable, "-X", "faulthandler", "-B", os.path.abspath(__file__), "uno", "--modelo", modelo, "--semilla", str(semilla),
           "--epocas_plan", str(a.epocas_plan)]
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


def modo_todo(a):
    if not os.path.exists(a.union) or sha256(a.union) != leer_json(os.path.join(SALIDA, "union.json"))["sha256"]:
        raise SystemExit("falta la union de entrenamiento y validacion o no coincide con union.json; corre primero el modo unir")
    ruta_control = os.path.join(SALIDA, "control.json")
    if not os.path.exists(ruta_control) or "entrenamiento" not in leer_json(ruta_control):
        print("--- control antes de entrenar (gru s42 con solo el entrenamiento, comparado con el paso 4)", flush=True)
        modo_control(a)
    c = leer_json(ruta_control)
    if not (c["entrenamiento"]["igual"] and c["umbral_cap5"]["iguales"] == c["umbral_cap5"]["corridas"] and not c["lista"]["con_grupo_en_entrenamiento_o_validacion"]):
        raise SystemExit("el control no dio igual; no se entrena nada. pasame esta salida y resultados/v2/final/control.json")
    pendientes = [(m, s) for m in MODELOS for s in SEMILLAS]
    print(f"paso 5: {len(pendientes)} corridas ({', '.join(f'{m} {eleccion_de(m)[1]} epocas' for m in MODELOS)}), entrenamiento + validacion", flush=True)
    for i, (m, s) in enumerate(pendientes, 1):
        print(f"--- {i}/{len(pendientes)}: {m}_s{s}", flush=True)
        correr(m, s, a)
    modo_resumen(a)
    print("paso 5 completo: modelos entrenados y umbrales recalibrados", flush=True)


def salidas_cap5_calibracion():
    congeladas = np.load(os.path.join("runs_fuego", "salidas_congeladas", "calibracion.npz"))
    cf = leer_json(os.path.join("resultados", "configuracion_final.json"))["corridas"]
    casos = []
    for m in ["cfc", "gru", "lstm"]:
        for s in SEMILLAS:
            if s <= 44:
                casos.append((f"{m}_s{s}", congeladas["archivo"], congeladas[f"{m}_s{s}__riesgo"], cf[f"{m}_s{s}"]["umbral_alerta"]))
            else:
                z = np.load(os.path.join("runs_fuego", "cap5", "semillas", f"{m}_s{s}", "salidas_calibracion.npz"))
                casos.append((f"{m}_s{s}", z["archivo"], z["riesgo"], leer_json(os.path.join("runs_fuego", "cap5", "semillas", f"{m}_s{s}", "umbral.json"))["umbral_alerta"]))
    for s in SEMILLAS:
        base = os.path.join("runs_fuego", "cap5", "mamba_busqueda", "B_lr0.003", f"mamba_s{s}")
        z = np.load(os.path.join(base, "salidas_calibracion.npz"))
        casos.append((f"mamba_s{s}", z["archivo"], z["riesgo"], leer_json(os.path.join(base, "umbral.json"))["umbral_alerta"]))
    return casos


def modo_control(a):
    import subprocess
    from comun import revisar_memoria
    control = {"fecha": time.strftime("%Y-%m-%d")}
    cal_v1, _ = lista_calibracion(os.path.join("resultados", "particion", "particion.csv"), quitar=False)
    cal_v2, fuera = lista_calibracion()
    filas = leer_csv(PARTICION)
    grupos_ent_val = {r["grupo_escena"] for r in filas if r["conjunto"] in ("entrenamiento", "validacion")}
    grupo = {r["archivo"]: r["grupo_escena"] for r in filas}
    control["lista"] = {"videos_cap5": len(cal_v1), "videos_paso5": len(cal_v2), "quitados": sorted(set(cal_v1) - set(cal_v2)), "agregados": sorted(set(cal_v2) - set(cal_v1)),
                        "fuera_por_decision": fuera, "con_grupo_en_entrenamiento_o_validacion": sorted(v for v in cal_v2 if grupo[v] in grupos_ent_val)}
    casos = salidas_cap5_calibracion()
    rep = []
    for nombre, archivo, riesgo, registrado in casos:
        u, _ = umbral_conformal(archivo, riesgo, cal_v1)
        u51, _ = umbral_conformal(archivo, riesgo, cal_v2)
        rep.append({"corrida": nombre, "registrado": registrado, "recalculado_52": u, "igual": all(u[k] == registrado[k] for k in registrado), "con_51": u51})
    control["umbral_cap5"] = {"corridas": len(rep), "iguales": sum(r["igual"] for r in rep), "detalle": rep}
    escribir_json(os.path.join(SALIDA, "control.json"), control)
    print(f"control del umbral: {control['umbral_cap5']['iguales']} de {len(rep)} umbrales del cap. 5 reproducidos con los 52 videos | "
          f"lista del paso 5: {len(cal_v2)} videos, {len(control['lista']['con_grupo_en_entrenamiento_o_validacion'])} con grupo de escena en entrenamiento o validacion",
          flush=True)
    revisar_memoria("control paso 5", a.min_libre_gb, MEMORIA)
    destino = os.path.join(PESOS, "control")
    cmd = [sys.executable, "-B", os.path.abspath(__file__), "uno", "--modelo", "gru", "--semilla", "42", "--datos", os.path.join(ESCENA, "entrenamiento.npz"),
           "--evaluar_validacion", "--sin_calibracion", "--sin_guardar", "--salida", destino, "--pesos", destino]
    r = subprocess.run(cmd, cwd=RAIZ)
    if r.returncode != 0:
        raise SystemExit("fallo el control de entrenamiento")
    config, epocas = eleccion_de("gru")
    nuevo = leer_json(os.path.join(destino, "gru_s42", "metricas.json"))
    h_nuevo = leer_csv(os.path.join(destino, "gru_s42", "historial.csv"))
    h_ref = leer_csv(os.path.join(AJUSTE, "corridas", f"{config}_s42", "historial.csv"))[:epocas]
    campos = ["perdida_ent", "nivel_ent", "riesgo_ent", "tau_ent"]
    dif = max(abs(float(x[c]) - float(y[c])) for x, y in zip(h_nuevo, h_ref) for c in campos)
    control["entrenamiento"] = {"corrida": f"{config}_s42 con solo el entrenamiento, {epocas} epocas, plan de {a.epocas_plan} epocas",
                                "epocas_comparadas": len(h_ref), "dif_max_perdidas": dif, "f1_escena_epoca": [nuevo["validacion_control"]["f1_escena"], float(h_ref[-1]["f1_escena"])],
                                "igual": dif == 0.0 and abs(nuevo["validacion_control"]["f1_escena"] - float(h_ref[-1]["f1_escena"])) < 5e-7,
                                "s_ent_por_epoca": nuevo["s_ent_por_epoca"]}
    escribir_json(os.path.join(SALIDA, "control.json"), control)
    print(f"control del entrenamiento: perdidas de {len(h_ref)} epocas con diferencia maxima {dif:g}; f1 de escena en la epoca {epocas}: "
          f"{nuevo['validacion_control']['f1_escena']:.6f} contra {float(h_ref[-1]['f1_escena']):.6f} del paso 4 | "
          f"{'igual' if control['entrenamiento']['igual'] else 'distinto'}", flush=True)


def modo_resumen(a):
    filas, umbrales = [], {}
    cal, fuera = lista_calibracion()
    cap5 = {n: (arch, rg) for n, arch, rg, _ in salidas_cap5_calibracion()}
    for m in MODELOS:
        config, epocas = eleccion_de(m)
        ms, sal = [], []
        for s in SEMILLAS:
            r = os.path.join(SALIDA, "corridas", f"{m}_s{s}", "metricas.json")
            if not os.path.exists(r):
                print(f"falta {m}_s{s}; el resumen queda incompleto", flush=True)
                return
            ms.append(leer_json(r))
            sal.append(np.load(os.path.join(PESOS, "corridas", f"{m}_s{s}", "salidas_calibracion.npz")))
        for z in sal[1:]:
            if not (np.array_equal(z["archivo"], sal[0]["archivo"]) and np.array_equal(z["t"], sal[0]["t"])):
                raise SystemExit(f"salidas de calibracion no alineadas en {m}")
        riesgo_e = np.mean([z["riesgo"] for z in sal], 0)
        u_e, max_e = umbral_conformal(sal[0]["archivo"], riesgo_e, cal)
        c5 = [umbral_conformal(cap5[f"{m}_s{s}"][0], cap5[f"{m}_s{s}"][1], cal)[0] for s in SEMILLAS]
        c5_e = umbral_conformal(cap5[f"{m}_s42"][0], np.mean([cap5[f"{m}_s{s}"][1] for s in SEMILLAS], 0), cal)[0] \
            if all(np.array_equal(cap5[f"{m}_s{s}"][0], cap5[f"{m}_s42"][0]) for s in SEMILLAS) else None
        umbrales[m] = {"config": config, "epocas": epocas, "por_semilla": {str(x["semilla"]): x["umbral_alerta"] for x in ms},
                       "media": {k: float(np.mean([x["umbral_alerta"][k] for x in ms])) for k in ("0.1", "0.05")},
                       "desv": {k: float(np.std([x["umbral_alerta"][k] for x in ms])) for k in ("0.1", "0.05")},
                       "ensamble": u_e, "ensamble_riesgo_maximo_por_video": max_e,
                       "cap5_con_51": {"por_semilla": dict(zip([str(s) for s in SEMILLAS], c5)), "ensamble": c5_e}}
        for x in ms:
            filas.append(x)
    t_suma = sum(x["s_total"] for x in filas)
    resumen = {"fecha": time.strftime("%Y-%m-%d"), "decisiones_usuario": {"umbrales_coral": [0.5, 0.5], "resultado_principal": "media y desviacion de las 5 semillas",
               "ensamble": "fila extra", "epocas": "las de epocas_elegidas.json tal cual"},
               "calibracion": {"videos": len(cal), "fuera": fuera, "alfas": list(ALFAS)}, "umbrales": umbrales, "h_computo": t_suma / 3600,
               "corridas": {f"{x['modelo']}_s{x['semilla']}": {k: x[k] for k in ("config", "epocas", "pasos_por_epoca", "pasos_totales", "tasa_final", "perdida_final",
                                                                                  "umbral_alerta", "s_total", "memoria_gpu_max_mib")} for x in filas}}
    escribir_json(os.path.join(SALIDA, "umbrales.json"), {m: {k: v for k, v in u.items() if k != "ensamble_riesgo_maximo_por_video"} for m, u in umbrales.items()})
    escribir_json(os.path.join(SALIDA, "resumen.json"), resumen)
    informe(resumen, filas, os.path.join(SALIDA, "resumen.md"))
    print(f"resumen en {os.path.join(SALIDA, 'resumen.md')}", flush=True)


def informe(r, filas, ruta):
    L = ["# fase 3, paso 5: modelos finales (entrenamiento + validacion) y umbral de alerta recalibrado", ""]
    L.append(f"fecha: {r['fecha']}. ninguna de las dos pruebas se uso ni se proceso. generado con `python resultados/v2/entrenar_final_v2.py resumen`.")
    L.append("")
    d = r["decisiones_usuario"]
    L.append(f"decisiones del usuario: umbrales de coral {d['umbrales_coral'][0]}/{d['umbrales_coral'][1]}; resultado principal = {d['resultado_principal']}; "
             f"ensamble como {d['ensamble']}; epocas = {d['epocas']}.")
    L.append("")
    L.append("## entrenamiento")
    L.append("")
    L.append("| corrida | configuracion | epocas | pasos (por epoca) | tasa final | perdida final (nivel / riesgo / tau) | min |")
    L.append("|---|---|---|---|---|---|---|")
    for x in filas:
        p = x["perdida_final"]
        L.append(f"| {x['modelo']}_s{x['semilla']} | `{x['config']}` | {x['epocas']} | {x['pasos_totales']} ({x['pasos_por_epoca']}) | {x['tasa_final']:.2e} | "
                 f"{p['perdida_ent']:.4f} ({p['nivel_ent']:.4f} / {p['riesgo_ent']:.4f} / {p['tau_ent']:.4f}) | {x['s_total'] / 60:.1f} |")
    L.append("")
    L.append(f"tiempo de computo: {r['h_computo']:.2f} h (suma de `s_total`).")
    L.append("")
    L.append(f"## umbral de alerta (conformal por video, riesgo maximo, {r['calibracion']['videos']} videos de calibracion sin fuego o controlados)")
    L.append("")
    L.append("| modelo | semillas 42..46, alfa 0.1 | media +- desv | semillas 42..46, alfa 0.05 | media +- desv | ensamble 0.1 / 0.05 | cap. 5 con los mismos 51 videos, media 0.1 / 0.05 |")
    L.append("|---|---|---|---|---|---|---|")
    for m, u in r["umbrales"].items():
        s1 = ", ".join(f"{u['por_semilla'][str(s)]['0.1']:.4f}" for s in SEMILLAS)
        s2 = ", ".join(f"{u['por_semilla'][str(s)]['0.05']:.4f}" for s in SEMILLAS)
        c = u["cap5_con_51"]["por_semilla"]
        L.append(f"| {m} | {s1} | {u['media']['0.1']:.4f} +- {u['desv']['0.1']:.4f} | {s2} | {u['media']['0.05']:.4f} +- {u['desv']['0.05']:.4f} | "
                 f"{u['ensamble']['0.1']:.4f} / {u['ensamble']['0.05']:.4f} | {np.mean([c[str(s)]['0.1'] for s in SEMILLAS]):.4f} / "
                 f"{np.mean([c[str(s)]['0.05'] for s in SEMILLAS]):.4f} |")
    L.append("")
    L.append(f"- lista: los 52 videos de calibracion del cap. 5 menos {', '.join(r['calibracion']['fuera'])} (decision del 2026-12-05).")
    L.append("- regla (igual que el cap. 5): puntaje = riesgo maximo del video (0 si el video no tiene secuencias); umbral = puntaje numero ceil((n + 1)(1 - alfa)) en orden creciente.")
    L.append("- alfa principal 0.1 y secundario 0.05, factor de desactivacion 0.8 y permanencia de 2 s (configuracion congelada del cap. 5); la alerta se evalua en el paso 6.")
    L.append("- ensamble: riesgo medio de las 5 semillas por fotograma y el mismo procedimiento.")
    L.append("")
    L.append("## para el paso 6")
    L.append("")
    L.append("- pesos en `datos_ampliacion/v2/final/corridas/<modelo>_s<semilla>/final.pt`; umbrales en `resultados/v2/final/umbrales.json`.")
    L.append("- en el tiempo al peligro reportar tambien la mediana del error, ademas del mae (pedido del usuario por los valores extremos de mamba).")
    L.append("")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["unir", "control", "todo", "uno", "resumen"])
    p.add_argument("--modelo", choices=MODELOS, default="gru")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--epocas", type=int, default=0)
    p.add_argument("--epocas_plan", type=int, default=120)
    p.add_argument("--datos", default=UNION)
    p.add_argument("--union", default=UNION)
    p.add_argument("--norm_c", default=NORM_C)
    p.add_argument("--salida", default=os.path.join(SALIDA, "corridas"))
    p.add_argument("--pesos", default=os.path.join(PESOS, "corridas"))
    p.add_argument("--evaluar_validacion", action="store_true")
    p.add_argument("--sin_calibracion", action="store_true")
    p.add_argument("--sin_guardar", action="store_true")
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    p.add_argument("--reintentos", type=int, default=2)
    a = p.parse_args()
    {"unir": modo_unir, "control": modo_control, "todo": modo_todo, "uno": modo_uno, "resumen": modo_resumen}[a.modo](a)


if __name__ == "__main__":
    main()
