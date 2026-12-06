import os
import sys
import csv
import json
import time
import copy
import random
import argparse
import subprocess

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "reduccion"))
os.chdir(RAIZ)

import numpy as np

DATOS = os.path.join("datos_ampliacion", "escena_v2")
NORM_C = os.path.join("resultados", "v2", "escena", "normalizacion_contexto.json")
METAS = os.path.join("resultados", "v2", "particion", "metas.csv")
PESOS = os.path.join("datos_ampliacion", "v2", "ajuste")
SALIDA = os.path.join("resultados", "v2", "ajuste")
MEMORIA = os.path.join(SALIDA, "memoria.jsonl")
SEMILLAS = [42, 43, 44, 45, 46]
MODELOS = ["cfc", "gru", "lstm", "mamba"]
CAP5 = {"cfc": {"lote": 32, "tasa": 1e-3, "unidades": 64, "factor": 1.0},
        "gru": {"lote": 32, "tasa": 3e-3, "unidades": 64, "factor": 2.0},
        "lstm": {"lote": 32, "tasa": 1e-3, "unidades": 64, "factor": 1.0},
        "mamba": {"lote": 32, "tasa": 3e-3, "unidades": 64, "factor": 2.0}}
FIJOS = {"dropout": 0.2, "decaimiento": 1e-3, "recorte": 1.0, "tope_peso": 5.0, "permanencia": 2.0, "variante": "completo"}


def nombre_config(c):
    return f"{c['modelo']}_l{c['lote']}_t{c['tasa']:g}_u{c['unidades']}_f{c['factor']:g}"


def config_de(nombre):
    m, l, t, u, f = nombre.split("_")
    return {"modelo": m, "lote": int(l[1:]), "tasa": float(t[1:]), "unidades": int(u[1:]), "factor": float(f[1:])}


def rejilla():
    lista = []
    for t in (1e-3, 3e-3, 1e-2):
        for u in (64, 128):
            for f in (1.0, 1.5):
                lista.append({"modelo": "cfc", "lote": 256, "tasa": t, "unidades": u, "factor": f})
    lista.append(dict(CAP5["cfc"], modelo="cfc"))
    for m in ("gru", "lstm", "mamba"):
        lista.append(dict(CAP5[m], modelo=m))
        for u in (64, 128):
            for f in (1.0, 1.5):
                lista.append({"modelo": m, "lote": CAP5[m]["lote"], "tasa": CAP5[m]["tasa"], "unidades": u, "factor": f})
    vistos, salida = set(), []
    for c in lista:
        n = nombre_config(c)
        if n not in vistos:
            vistos.add(n)
            salida.append(n)
    orden = {"gru": 0, "lstm": 1, "cfc": 2, "mamba": 3}
    return sorted(salida, key=lambda n: (orden[config_de(n)["modelo"]], config_de(n)["lote"] == 32 and config_de(n)["modelo"] == "cfc", salida.index(n)))


def es_cap5(nombre):
    c = config_de(nombre)
    return nombre == nombre_config(dict(CAP5[c["modelo"]], modelo=c["modelo"]))


def leer_json(ruta):
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def f1_final(t, archivo, p1, p2, verdad, permanencia, u1=0.5, u2=0.5):
    from fase_e import histeresis, por_segundo
    niveles, tiempos = {}, {}
    for v in np.unique(archivo):
        sel = np.flatnonzero(archivo == v)
        sel = sel[np.argsort(t[sel], kind="stable")]
        arriba = p1[sel] > u1
        crudo = arriba.astype(np.int64) + (arriba & (p2[sel] > u2)).astype(np.int64)
        tiempos[str(v)] = t[sel].astype(np.float64)
        niveles[str(v)] = histeresis(crudo, tiempos[str(v)], permanencia)
    return por_segundo(niveles, tiempos, verdad)


def suavizar(f1s):
    return [float(np.mean(f1s[max(0, e - 1):e + 2])) for e in range(len(f1s))]


def modo_uno(a):
    import torch
    from modelo_escena import perdidas
    from modelos_cap5 import crear_modelo
    from variantes_cap5 import preparar, columnas_x, columnas_c
    from entrenar_temporal import lote, verdad_escena
    from entrenar_escena import cargar, evaluar, frecuencias, CAMPOS_HISTORIAL
    from evaluar_prueba import inferir
    from normalizacion import Normalizador
    from secuencias import leer_csv

    cfg = config_de(a.config)
    dispositivo = "cuda"
    if not torch.cuda.is_available():
        raise SystemExit("no hay cuda")
    nombre = f"{a.config}_s{a.semilla}"
    carpeta, carpeta_pesos = os.path.join(a.salida, nombre), os.path.join(a.pesos, nombre)
    random.seed(a.semilla)
    np.random.seed(a.semilla)
    torch.manual_seed(a.semilla)
    torch.cuda.manual_seed_all(a.semilla)
    rng = np.random.default_rng(a.semilla)
    inicio_total = time.time()
    norm_c = Normalizador.cargar(a.norm_c)
    ent, info_ent = cargar(os.path.join(a.datos, "entrenamiento.npz"), dispositivo)
    val, info_val = cargar(os.path.join(a.datos, "validacion.npz"), dispositivo)
    ent, val = preparar(ent, FIJOS["variante"], norm_c), preparar(val, FIJOS["variante"], norm_c)
    metas = {m["archivo"]: m for m in leer_csv(a.metas) if m["fuente"] == "ia" and m["conjunto"] == "validacion"}
    verdad = verdad_escena(metas, sorted(metas))
    por_video, frec = frecuencias(info_ent)
    videos = sorted(por_video)
    pesos_np = np.minimum(1.0 / (3.0 * np.maximum(frec, 1e-9)), FIJOS["tope_peso"])
    pesos_np[1] *= cfg["factor"]
    pesos = torch.tensor(pesos_np, dtype=torch.float32, device=dispositivo)
    lotes_epoca = int(np.ceil(len(info_ent["ventanas"]) / cfg["lote"]))
    modelo = crear_modelo(cfg["modelo"], ent["x"].shape[1], ent["c"].shape[1], cfg["unidades"], FIJOS["dropout"], False).to(dispositivo)
    parametros = sum(x.numel() for x in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["tasa"], weight_decay=FIJOS["decaimiento"])
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epocas_max * lotes_epoca)
    lote_eval = 8 if cfg["modelo"] == "mamba" else 64
    torch.cuda.synchronize()
    s_carga = time.time() - inicio_total
    print(f"{nombre} | lote {cfg['lote']} | tasa {cfg['tasa']:g} | unidades {cfg['unidades']} | factor incipiente {cfg['factor']:g} | "
          f"{lotes_epoca} pasos por epoca | hasta {a.epocas_max} epocas | paciencia {a.paciencia} | carga {s_carga:.0f} s", flush=True)
    historial, estados, resultados = [], [], []
    parada = "maximo"
    for epoca in range(1, a.epocas_max + 1):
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
        t0 = time.time()
        r = evaluar(modelo, val, info_val, verdad, pesos, lote_eval)
        torch.cuda.synchronize()
        s_val = time.time() - t0
        historial.append({"epoca": epoca, "tasa": plan.get_last_lr()[0], "perdida_ent": acum[0] / lotes_epoca,
                          "nivel_ent": acum[1] / lotes_epoca, "riesgo_ent": acum[2] / lotes_epoca, "tau_ent": acum[3] / max(1, n_tau),
                          "perdida_val": r["perdida"], "nivel_val": r["nivel"], "riesgo_val": r["riesgo"], "tau_val": r["tau"],
                          "f1_escena": r["f1_escena"], "f1_suavizado": float("nan"), "exactitud_escena": r["todo"]["exactitud"],
                          "kappa": r["todo"]["kappa"], "mae_tau_s": r["mae_tau_s"], "s_ent": s_ent, "s_val": s_val})
        estados.append(copy.deepcopy({k: v.detach().cpu() for k, v in modelo.state_dict().items()}))
        resultados.append(r)
        suave = suavizar([h["f1_escena"] for h in historial])
        mejor = int(np.argmax(suave))
        print(f"epoca {epoca:3d} | perdida ent {acum[0] / lotes_epoca:.4f} val {r['perdida']:.4f} | f1 escena {r['f1_escena']:.4f} | "
              f"mejor epoca {mejor + 1} ({suave[mejor]:.4f}) | {s_ent:.1f} s + {s_val:.1f} s", flush=True)
        if epoca - (mejor + 1) >= a.paciencia:
            parada = "temprana"
            break
    suave = suavizar([h["f1_escena"] for h in historial])
    for h, s in zip(historial, suave):
        h["f1_suavizado"] = s
    mejor = int(np.argmax(suave))
    s_entrenamiento = time.time() - inicio_total
    resumen = {"config": a.config, "modelo": cfg["modelo"], "semilla": a.semilla, "parametros": parametros, "lote": cfg["lote"], "tasa": cfg["tasa"],
               "unidades": cfg["unidades"], "factor_incipiente": cfg["factor"], "epocas_max": a.epocas_max, "paciencia": a.paciencia,
               "pasos_por_epoca": lotes_epoca, "epocas_corridas": len(historial), "parada": parada, "mejor_epoca": mejor + 1,
               "f1_escena": historial[mejor]["f1_escena"], "f1_suavizado": suave[mejor], "kappa_escena": historial[mejor]["kappa"],
               "s_carga": s_carga, "s_entrenamiento": s_entrenamiento,
               "s_por_epoca": float(np.mean([h["s_ent"] + h["s_val"] for h in historial])),
               "s_ent_por_epoca": float(np.mean([h["s_ent"] for h in historial])), "s_val_por_epoca": float(np.mean([h["s_val"] for h in historial])),
               "frecuencia_niveles": frec.tolist(), "pesos_nivel": pesos_np.tolist(), "plan_tasa": f"coseno con t_max = {a.epocas_max} epocas",
               "fijos": FIJOS, "datos": a.datos, "metas": a.metas, "norm_c": a.norm_c, "dispositivo": dispositivo,
               "memoria_gpu_max_mib": torch.cuda.max_memory_reserved() / 2 ** 20}
    os.makedirs(carpeta, exist_ok=True)
    with open(os.path.join(carpeta, "historial.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_HISTORIAL)
        w.writeheader()
        for h in historial:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in h.items()})
    if not a.solo_medir:
        os.makedirs(carpeta_pesos, exist_ok=True)
        torch.save({"modelo": estados[mejor], "tipo": cfg["modelo"], "variante": FIJOS["variante"], "unidades": cfg["unidades"],
                    "dropout": FIJOS["dropout"], "epoca": mejor + 1, "n_x": int(ent["x"].shape[1]), "n_c": int(ent["c"].shape[1]),
                    "columnas_x": columnas_x(FIJOS["variante"]), "columnas_c": columnas_c(FIJOS["variante"]), "pesos_nivel": pesos_np.tolist(),
                    "riesgo": "escalon", "lr": cfg["tasa"], "lote": cfg["lote"], "semilla": a.semilla, "factor_incipiente": cfg["factor"],
                    "epocas_max": a.epocas_max, "paciencia": a.paciencia}, os.path.join(carpeta_pesos, "mejor.pt"))
        t0 = time.time()
        modelo.load_state_dict(estados[mejor])
        modelo.eval()
        with torch.no_grad():
            p1, p2, riesgo, tau = inferir(modelo, val, info_val, 1.0, 4 if cfg["modelo"] == "mamba" else 64)
        largos = info_val["inicio"][1:] - info_val["inicio"][:-1]
        archivo = np.repeat(info_val["archivo"], largos)
        np.savez_compressed(os.path.join(carpeta_pesos, "salidas_validacion.npz"), t=info_val["t"], archivo=archivo, p1=p1, p2=p2, riesgo=riesgo, tau=tau)
        r = f1_final(info_val["t"], archivo, p1, p2, verdad, FIJOS["permanencia"])
        resumen.update({"f1_final": r["f1"], "f1_final_clase": r["f1_clase"], "kappa_final": r["kappa"], "cambios_final": r["cambios"],
                        "s_salidas": time.time() - t0})
    resumen["s_total"] = time.time() - inicio_total
    with open(os.path.join(carpeta, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=1)
    extra = f" | f1 final {resumen['f1_final']:.4f}" if "f1_final" in resumen else ""
    print(f"{nombre}: mejor epoca {mejor + 1} de {len(historial)} ({parada}) | f1 escena {historial[mejor]['f1_escena']:.4f} "
          f"(suavizado {suave[mejor]:.4f}){extra} | {resumen['s_total'] / 60:.1f} min", flush=True)


def ejecutar(cmd, registro, cabecera):
    os.makedirs(os.path.dirname(registro), exist_ok=True)
    entorno = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(registro, "a", encoding="utf-8") as log:
        log.write(cabecera + "\n")
        p = subprocess.Popen(cmd, cwd=RAIZ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=entorno, encoding="utf-8", errors="replace")
        for linea in p.stdout:
            print(linea, end="", flush=True)
            log.write(linea)
            log.flush()
        return p.wait()


def correr(config, semilla, a, extra=()):
    from comun import revisar_memoria
    nombre = f"{config}_s{semilla}"
    if leer_json(os.path.join(SALIDA, "corridas", nombre, "metricas.json")):
        print(f"{nombre}: ya hecho")
        return
    cmd = [sys.executable, "-X", "faulthandler", "-B", os.path.abspath(__file__), "uno", "--config", config, "--semilla", str(semilla),
           "--epocas_max", str(a.epocas_max), "--paciencia", str(a.paciencia), "--salida", os.path.join(SALIDA, "corridas"),
           "--pesos", os.path.join(PESOS, "corridas")] + list(extra)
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


def elegir():
    eleccion = {}
    for m in MODELOS:
        filas = []
        for n in rejilla():
            if config_de(n)["modelo"] != m:
                continue
            r = leer_json(os.path.join(SALIDA, "corridas", f"{n}_s42", "metricas.json"))
            if r is None:
                return None
            filas.append((r["f1_final"], r["f1_suavizado"], -r["parametros"], n))
        mejor = max(filas)
        eleccion[m] = {"config": mejor[3], "f1_final_s42": mejor[0], "regla": "mayor f1 final en validacion con la semilla 42 "
                       "(desempate: f1 suavizado y luego menos parametros)", "candidatas": {n: f for f, _, _, n in sorted(filas, reverse=True)}}
    return eleccion


def modo_todo(a):
    plan = rejilla()
    print(f"rejilla: {len(plan)} configuraciones con la semilla 42 | luego semillas {SEMILLAS[1:]} de la mejor de cada modelo", flush=True)
    for i, n in enumerate(plan, 1):
        print(f"--- rejilla {i}/{len(plan)}: {n}", flush=True)
        correr(n, 42, a)
    eleccion = elegir()
    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "eleccion.json"), "w", encoding="utf-8") as f:
        json.dump(eleccion, f, indent=1)
    for m in MODELOS:
        print(f"elegida para {m}: {eleccion[m]['config']} (f1 final {eleccion[m]['f1_final_s42']:.4f})", flush=True)
    if a.sin_semillas:
        return
    pendientes = [(eleccion[m]["config"], s) for m in MODELOS for s in SEMILLAS[1:]]
    for i, (n, s) in enumerate(pendientes, 1):
        print(f"--- semillas {i}/{len(pendientes)}: {n}_s{s}", flush=True)
        correr(n, s, a)
    print("ajuste completo: rejilla y semillas terminadas", flush=True)


def modo_medir(a):
    from comun import revisar_memoria
    destino = a.medicion
    casos = ["cfc_l256_t0.001_u64_f1", "cfc_l256_t0.001_u128_f1", "cfc_l32_t0.001_u64_f1", "gru_l32_t0.003_u64_f1", "gru_l32_t0.003_u128_f1",
             "lstm_l32_t0.001_u64_f1", "lstm_l32_t0.001_u128_f1", "mamba_l32_t0.003_u64_f1", "mamba_l32_t0.003_u128_f1"]
    for n in casos:
        if leer_json(os.path.join(destino, f"{n}_s42", "metricas.json")):
            continue
        revisar_memoria(f"medicion {n}", a.min_libre_gb, MEMORIA)
        cmd = [sys.executable, "-B", os.path.abspath(__file__), "uno", "--config", n, "--semilla", "42", "--epocas_max", str(a.epocas_medir),
               "--paciencia", "1000", "--salida", destino, "--pesos", destino, "--solo_medir"]
        r = subprocess.run(cmd, cwd=RAIZ)
        if r.returncode != 0:
            raise SystemExit(f"fallo la medicion de {n}")
    medidas = {n: leer_json(os.path.join(destino, f"{n}_s42", "metricas.json")) for n in casos}
    with open(os.path.join(SALIDA, "medicion_tiempos.json"), "w", encoding="utf-8") as f:
        json.dump({n: {k: m[k] for k in ("s_carga", "s_ent_por_epoca", "s_val_por_epoca", "s_por_epoca", "pasos_por_epoca", "parametros",
                                          "memoria_gpu_max_mib", "epocas_corridas")} for n, m in medidas.items()}, f, indent=1)
    for n, m in medidas.items():
        print(f"{n}: {m['s_ent_por_epoca']:.1f} s de entrenamiento + {m['s_val_por_epoca']:.1f} s de validacion por epoca | carga {m['s_carga']:.0f} s | "
              f"{m['pasos_por_epoca']} pasos | gpu max {m['memoria_gpu_max_mib']:.0f} mib", flush=True)


def modo_control(a):
    from comun import revisar_memoria
    revisar_memoria("control gru cap5", a.min_libre_gb, MEMORIA)
    config = nombre_config(dict(CAP5["gru"], modelo="gru"))
    cmd = [sys.executable, "-B", os.path.abspath(__file__), "uno", "--config", config, "--semilla", "42", "--epocas_max", "60", "--paciencia", "1000",
           "--datos", os.path.join("runs_fuego", "escena_v2"), "--norm_c", os.path.join("resultados", "escena_v2", "normalizacion_contexto.json"),
           "--metas", os.path.join("resultados", "particion", "metas.csv"), "--salida", a.medicion, "--pesos", a.medicion]
    r = subprocess.run(cmd, cwd=RAIZ)
    if r.returncode != 0:
        raise SystemExit("fallo el control")
    nuevo = leer_json(os.path.join(a.medicion, f"{config}_s42", "metricas.json"))
    ref = leer_json(os.path.join("resultados", "cap5", "entrenamientos", "control", "gru_s42", "metricas.json"))
    with open(os.path.join(a.medicion, f"{config}_s42", "historial.csv"), encoding="utf-8") as f:
        h1 = [float(r["f1_escena"]) for r in csv.DictReader(f)]
    with open(os.path.join("resultados", "cap5", "entrenamientos", "control", "gru_s42", "historial.csv"), encoding="utf-8") as f:
        h2 = [float(r["f1_escena"]) for r in csv.DictReader(f)]
    res = {"mejor_epoca": [nuevo["mejor_epoca"], ref["mejor_epoca"]], "f1_escena": [nuevo["f1_escena"], ref["validacion"]["f1_escena"]],
           "f1_final": [nuevo["f1_final"], ref["fase_e"]["validacion_final"]["f1"]], "epocas_con_f1_igual": int(sum(x == y for x, y in zip(h1, h2))),
           "epocas": [len(h1), len(h2)], "dif_max_f1_por_epoca": float(max(abs(x - y) for x, y in zip(h1, h2)))}
    with open(os.path.join(SALIDA, "control_cap5.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("control contra resultados/cap5/entrenamientos/control/gru_s42: " + json.dumps(res), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["todo", "uno", "medir", "control", "plan"])
    p.add_argument("--config", default="")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--epocas_max", type=int, default=120)
    p.add_argument("--paciencia", type=int, default=20)
    p.add_argument("--datos", default=DATOS)
    p.add_argument("--norm_c", default=NORM_C)
    p.add_argument("--metas", default=METAS)
    p.add_argument("--salida", default=os.path.join(SALIDA, "corridas"))
    p.add_argument("--pesos", default=os.path.join(PESOS, "corridas"))
    p.add_argument("--solo_medir", action="store_true")
    p.add_argument("--sin_semillas", action="store_true")
    p.add_argument("--medicion", default=os.path.join(PESOS, "medicion"))
    p.add_argument("--epocas_medir", type=int, default=2)
    p.add_argument("--min_libre_gb", type=float, default=3.5)
    p.add_argument("--reintentos", type=int, default=2)
    a = p.parse_args()
    if a.modo == "plan":
        for n in rejilla():
            print(n + (" (cap. 5)" if es_cap5(n) else ""))
        print(f"{len(rejilla())} configuraciones")
        return
    {"todo": modo_todo, "uno": modo_uno, "medir": modo_medir, "control": modo_control}[a.modo](a)


if __name__ == "__main__":
    main()
