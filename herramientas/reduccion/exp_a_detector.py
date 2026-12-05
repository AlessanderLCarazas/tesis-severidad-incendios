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

DATOS = os.path.join(RAIZ, "FASDD_yolo")
CARPETA = os.path.join(SALIDA, "detector")
NOMBRES = {0: "fuego", 1: "humo"}


def a_ruta(p):
    return p.replace("\\", "/")


def modo_preparar(a):
    imagenes = sorted(os.listdir(os.path.join(DATOS, "images", "train")))
    n = max(1, round(len(imagenes) * a.fraccion))
    elegidas = sorted(random.Random(a.semilla).sample(imagenes, n))
    val = sorted(os.listdir(os.path.join(DATOS, "images", "val_mini5000")))
    minima = sorted(random.Random(a.semilla).sample(val, a.n_val_entreno))
    os.makedirs(CARPETA, exist_ok=True)
    lista_ent = os.path.join(CARPETA, f"entrenamiento_{a.fraccion:g}.txt")
    lista_min = os.path.join(CARPETA, "val_minima_entrenamiento.txt")
    with open(lista_ent, "w", encoding="utf-8") as f:
        f.write("\n".join(a_ruta(os.path.join(DATOS, "images", "train", x)) for x in elegidas) + "\n")
    with open(lista_min, "w", encoding="utf-8") as f:
        f.write("\n".join(a_ruta(os.path.join(DATOS, "images", "val_mini5000", x)) for x in minima) + "\n")
    nombres = "names:\n  0: fuego\n  1: humo\n"
    with open(os.path.join(CARPETA, "data_entreno.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {a_ruta(DATOS)}\ntrain: {a_ruta(lista_ent)}\nval: {a_ruta(lista_min)}\n{nombres}")
    with open(os.path.join(CARPETA, "data_eval.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {a_ruta(DATOS)}\ntrain: {a_ruta(lista_ent)}\nval: images/val_mini5000\n{nombres}")
    negativas = sum(x.startswith("negdf_") for x in elegidas)
    guardar_json(os.path.join(CARPETA, "subconjunto.json"), {"imagenes_entrenamiento": len(imagenes), "fraccion": a.fraccion, "elegidas": n,
                                                            "negativas_negdf": negativas, "semilla": a.semilla, "val_eval": len(val),
                                                            "val_minima_entrenamiento": len(minima)})
    print(f"entrenamiento: {n} de {len(imagenes)} imagenes ({a.fraccion:g}, semilla {a.semilla}; {negativas} negativas negdf_) | "
          f"evaluacion: {len(val)} imagenes de val_mini5000 | val minima durante el entrenamiento: {len(minima)}")


def sin_cache_nueva():
    import ultralytics.data.dataset as dsm

    def no_guardar(prefix, path, x, version):
        x["version"] = version

    dsm.save_dataset_cache_file = no_guardar


def modo_uno(a):
    import torch
    from ultralytics import YOLO
    sin_cache_nueva()
    nombre = f"img{a.imgsz}"
    epocas = []
    marca = {}

    def inicio_epoca(tr):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        marca["t"] = time.perf_counter()

    def fin_epoca(tr):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        epocas.append(time.perf_counter() - marca["t"])

    modelo = YOLO(os.path.join(RAIZ, a.pesos))
    modelo.add_callback("on_train_epoch_start", inicio_epoca)
    modelo.add_callback("on_train_epoch_end", fin_epoca)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    reloj = time.perf_counter()
    modelo.train(data=os.path.join(CARPETA, "data_entreno.yaml"), epochs=a.epocas, imgsz=a.imgsz, batch=a.batch, device=0, workers=a.workers,
                 seed=a.semilla, deterministic=True, amp=True, val=False, plots=False, patience=100, project=os.path.join(CARPETA, "corridas"),
                 name=nombre, exist_ok=True, pretrained=True, verbose=False)
    s_entrenamiento = time.perf_counter() - reloj
    memoria_ent = torch.cuda.max_memory_reserved() / 2 ** 20 if torch.cuda.is_available() else None
    ultimo = os.path.join(CARPETA, "corridas", nombre, "weights", "last.pt")
    del modelo
    torch.cuda.empty_cache()
    evaluado = YOLO(ultimo)
    reloj = time.perf_counter()
    m = evaluado.val(data=os.path.join(CARPETA, "data_eval.yaml"), split="val", imgsz=a.imgsz, batch=a.batch_val, device=0, workers=a.workers,
                     plots=False, project=os.path.join(CARPETA, "corridas"), name=f"{nombre}_val", exist_ok=True, verbose=False)
    s_val = time.perf_counter() - reloj
    indices = list(m.box.ap_class_index)
    ap50 = {NOMBRES[i]: float(m.box.ap50[indices.index(i)]) if i in indices else None for i in NOMBRES}
    res = {"reduccion": a.imgsz / 640, "imgsz": a.imgsz, "epocas": a.epocas, "s_por_epoca": epocas, "s_por_epoca_media": sum(epocas) / len(epocas),
           "s_entrenamiento_total": s_entrenamiento, "s_validacion_5000": s_val, "map50": float(m.box.map50), "map50_95": float(m.box.map),
           "map50_fuego": ap50["fuego"], "map50_humo": ap50["humo"], "memoria_gpu_reservada_max_mib_entrenamiento": memoria_ent,
           "imagenes_val": int(m.seen) if hasattr(m, "seen") else None, "pesos_evaluados": os.path.relpath(ultimo, RAIZ).replace("\\", "/"),
           "ms_por_imagen_val": {k: float(v) for k, v in m.speed.items()}}
    guardar_json(os.path.join(CARPETA, f"{nombre}.json"), res)
    print(f"{nombre}: {res['s_por_epoca_media']:.1f} s por epoca | map50 fuego {ap50['fuego']:.4f} | map50 humo {ap50['humo']:.4f} | "
          f"validacion {s_val:.0f} s", flush=True)


def modo_correr(a):
    for imgsz in a.tamanos:
        if leer_json(os.path.join(CARPETA, f"img{imgsz}.json")):
            print(f"img{imgsz}: ya hecho")
            continue
        revisar_memoria(f"detector img{imgsz}", a.min_libre_gb, os.path.join(SALIDA, "memoria.jsonl"))
        cmd = [sys.executable, "-B", os.path.abspath(__file__), "uno", "--imgsz", str(imgsz), "--epocas", str(a.epocas), "--batch", str(a.batch),
               "--batch_val", str(a.batch_val), "--workers", str(a.workers), "--semilla", str(a.semilla), "--pesos", a.pesos]
        r = subprocess.run(cmd, cwd=RAIZ)
        if r.returncode != 0:
            raise SystemExit(f"fallo img{imgsz} (codigo {r.returncode})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["preparar", "correr", "uno"])
    p.add_argument("--fraccion", type=float, default=0.03)
    p.add_argument("--n_val_entreno", type=int, default=16)
    p.add_argument("--tamanos", type=int, nargs="+", default=[640, 576, 512, 448])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epocas", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--batch_val", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--pesos", default="yolov8s.pt")
    p.add_argument("--min_libre_gb", type=float, default=4.0)
    a = p.parse_args()
    {"preparar": modo_preparar, "correr": modo_correr, "uno": modo_uno}[a.modo](a)


if __name__ == "__main__":
    main()
