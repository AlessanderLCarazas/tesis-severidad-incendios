import os
import sys
import json
import subprocess

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "herramientas", "pruebas_gpu"))

SALIDA = os.path.join(RAIZ, "resultados", "reduccion")
SR = "sin registro"


def memoria():
    from monitor import compromiso_libre_gb
    libre = compromiso_libre_gb()
    gpu = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=20)
        libre_mib, total_mib = [float(x) for x in r.stdout.strip().splitlines()[0].split(",")]
        gpu = {"gpu_libre_mib": libre_mib, "gpu_total_mib": total_mib}
    except Exception:
        gpu = {"gpu_libre_mib": SR, "gpu_total_mib": SR}
    return dict({"compromiso_libre_gb": round(libre, 2) if libre is not None else SR}, **gpu)


def revisar_memoria(etiqueta, minimo_gb, registro):
    m = memoria()
    m["prueba"] = etiqueta
    os.makedirs(os.path.dirname(registro), exist_ok=True)
    with open(registro, "a", encoding="utf-8") as f:
        f.write(json.dumps(m) + "\n")
    libre = m["compromiso_libre_gb"]
    print(f"memoria antes de {etiqueta}: comprometida libre {libre} gb | gpu libre {m['gpu_libre_mib']} de {m['gpu_total_mib']} mib", flush=True)
    if libre == SR or libre < minimo_gb:
        print(f"alto: hay menos de {minimo_gb:g} gb de memoria libre antes de {etiqueta}; no se corre la prueba", flush=True)
        raise SystemExit(3)
    return m


def guardar_json(ruta, datos):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=1)


def leer_json(ruta):
    if not os.path.exists(ruta):
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)
