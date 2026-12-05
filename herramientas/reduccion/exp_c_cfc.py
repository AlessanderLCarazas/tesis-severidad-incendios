import os
import sys
import time
import random
import argparse
import subprocess

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from comun import RAIZ, SALIDA, revisar_memoria, guardar_json, leer_json

os.chdir(RAIZ)
CARPETA = os.path.join(SALIDA, "cfc")


def sincronizar(dispositivo):
    import torch
    if dispositivo == "cuda":
        torch.cuda.synchronize()


def modo_uno(a):
    import numpy as np
    import torch
    from modelo_escena import perdidas
    from modelos_cap5 import crear_modelo
    from variantes_cap5 import preparar
    from entrenar_temporal import lote, verdad_escena
    from entrenar_escena import cargar, evaluar, frecuencias
    from normalizacion import Normalizador
    from secuencias import leer_csv
    from salidas_congeladas import leer_config
    cfg = leer_config(os.path.join("resultados", "configuracion_final.json"))["por_modelo"]["cfc"]
    dispositivo = a.dispositivo
    random.seed(a.semilla)
    np.random.seed(a.semilla)
    torch.manual_seed(a.semilla)
    torch.cuda.manual_seed_all(a.semilla)
    rng = np.random.default_rng(a.semilla)
    if dispositivo == "cuda":
        torch.cuda.reset_peak_memory_stats()
    inicio = time.perf_counter()
    norm_c = Normalizador.cargar(os.path.join("resultados", "escena_v2", "normalizacion_contexto.json"))
    ent, info_ent = cargar(os.path.join("runs_fuego", "escena_v2", "entrenamiento.npz"), dispositivo)
    val, info_val = cargar(os.path.join("runs_fuego", "escena_v2", "validacion.npz"), dispositivo)
    ent, val = preparar(ent, "completo", norm_c), preparar(val, "completo", norm_c)
    metas = {m["archivo"]: m for m in leer_csv(os.path.join("resultados", "particion", "metas.csv")) if m["fuente"] == "ia" and m["conjunto"] == "validacion"}
    verdad = verdad_escena(metas, sorted(metas))
    por_video, frec = frecuencias(info_ent)
    videos = sorted(por_video)
    pesos_np = np.minimum(1.0 / (3.0 * np.maximum(frec, 1e-9)), cfg["tope_peso"])
    pesos_np[1] *= cfg["factor_incipiente"]
    pesos = torch.tensor(pesos_np, dtype=torch.float32, device=dispositivo)
    lotes_epoca = int(np.ceil(len(info_ent["ventanas"]) / a.lote))
    modelo = crear_modelo("cfc", ent["x"].shape[1], ent["c"].shape[1], cfg["unidades"], cfg["dropout"], False).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["tasa"], weight_decay=cfg["decaimiento"])
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epocas * lotes_epoca)
    sincronizar(dispositivo)
    s_carga = time.perf_counter() - inicio
    epocas = []
    for epoca in range(1, a.epocas + 1):
        modelo.train()
        sincronizar(dispositivo)
        t0 = time.perf_counter()
        for _ in range(lotes_epoca):
            tramos = []
            for v in rng.integers(0, len(videos), a.lote):
                vs = por_video[videos[v]]
                a0, a1, _ = vs[rng.integers(0, len(vs))]
                tramos.append((a0, a1))
            b = lote(ent, tramos)
            salida = modelo(b["x"], b["c"], b["ts"])
            total, ln, lr, lt, hay = perdidas(modelo, salida, b["nivel"], b["riesgo"], b["mascara"], b["tau"], b["tau_valida"], pesos)
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), cfg["recorte"])
            opt.step()
            plan.step()
        sincronizar(dispositivo)
        s_ent = time.perf_counter() - t0
        t0 = time.perf_counter()
        r = evaluar(modelo, val, info_val, verdad, pesos, 64)
        sincronizar(dispositivo)
        s_val = time.perf_counter() - t0
        epocas.append({"epoca": epoca, "s_entrenamiento": s_ent, "s_validacion": s_val, "f1_escena": r["f1_escena"], "kappa": r["todo"]["kappa"],
                       "perdida_val": r["perdida"]})
        print(f"{dispositivo} lote {a.lote} | epoca {epoca} | {s_ent:.1f} s + {s_val:.1f} s | f1 escena {r['f1_escena']:.4f}", flush=True)
    s_total = time.perf_counter() - inicio
    res = {"dispositivo": dispositivo, "lote": a.lote, "epocas": a.epocas, "pasos_por_epoca": lotes_epoca, "ventanas_entrenamiento": len(info_ent["ventanas"]),
           "hilos_cpu": torch.get_num_threads(), "tasa": cfg["tasa"], "factor_incipiente": cfg["factor_incipiente"], "unidades": cfg["unidades"],
           "s_carga": s_carga, "s_entrenamiento": sum(e["s_entrenamiento"] for e in epocas), "s_validacion": sum(e["s_validacion"] for e in epocas),
           "s_total": s_total, "f1_ultima_epoca": epocas[-1]["f1_escena"], "f1_mejor_epoca": max(e["f1_escena"] for e in epocas),
           "kappa_ultima_epoca": epocas[-1]["kappa"], "epocas_detalle": epocas,
           "memoria_gpu_reservada_max_mib": torch.cuda.max_memory_reserved() / 2 ** 20 if dispositivo == "cuda" else None,
           "pesos_guardados": False}
    guardar_json(os.path.join(CARPETA, f"{dispositivo}_lote{a.lote}.json"), res)
    print(f"{dispositivo} lote {a.lote} | total {s_total:.1f} s | f1 ultima epoca {res['f1_ultima_epoca']:.4f}", flush=True)


def modo_correr(a):
    for dispositivo in a.dispositivos:
        for lote_n in a.lotes:
            if leer_json(os.path.join(CARPETA, f"{dispositivo}_lote{lote_n}.json")):
                print(f"{dispositivo} lote {lote_n}: ya hecho")
                continue
            if dispositivo == "cuda":
                revisar_memoria(f"cfc cuda lote {lote_n}", a.min_libre_gb, os.path.join(SALIDA, "memoria.jsonl"))
            cmd = [sys.executable, "-B", os.path.abspath(__file__), "uno", "--dispositivo", dispositivo, "--lote", str(lote_n), "--epocas", str(a.epocas),
                   "--semilla", str(a.semilla)]
            r = subprocess.run(cmd, cwd=RAIZ)
            if r.returncode != 0:
                raise SystemExit(f"fallo {dispositivo} lote {lote_n} (codigo {r.returncode})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["correr", "uno"])
    p.add_argument("--dispositivos", nargs="+", default=["cpu", "cuda"])
    p.add_argument("--lotes", type=int, nargs="+", default=[32, 256])
    p.add_argument("--dispositivo", default="cpu")
    p.add_argument("--lote", type=int, default=32)
    p.add_argument("--epocas", type=int, default=3)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--min_libre_gb", type=float, default=4.0)
    a = p.parse_args()
    {"correr": modo_correr, "uno": modo_uno}[a.modo](a)


if __name__ == "__main__":
    main()
