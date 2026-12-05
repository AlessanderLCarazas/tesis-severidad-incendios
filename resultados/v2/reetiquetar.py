import os
import sys
import csv
import json
import random
import shutil
import difflib
import hashlib
import argparse
import unicodedata
from types import SimpleNamespace
from collections import Counter

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import numpy as np
import cv2
import etiquetar_ia_v2 as ev2

R = "datos_ampliacion/reetiquetado"
TIRAS = R + "/tiras_v2"
LOTES = R + "/lotes_v2"
CRUDO = R + "/ia_crudo_v2"
PROMPTS = R + "/prompts"
LISTA = R + "/lista.csv"
SALIDA = R + "/etiquetas_ia_reetiquetado.csv"
COMPARACION = R + "/comparacion_v1_v2.csv"
FOTO = R + "/foto_antes_de_los_agentes.json"
HASHES = R + "/tiempos_sha256.json"
INFORME = "resultados/v2/reetiquetado.md"
PARTICION = os.path.join("resultados", "particion", "particion.csv")
ETIQUETAS_V1 = os.path.join("resultados", "etiquetas_ia.csv")
VIDEOS = os.path.join("real_video", "real_video", "fire")
CONJUNTOS = ("entrenamiento", "validacion", "calibracion")
VIGILADAS = ("resultados", "prompts", "datos_ampliacion")
NIVELES = ["controlado", "incipiente", "incontrolado"]


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def escribir_csv(ruta, campos, filas):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def modo_lista(a):
    part = leer_csv(PARTICION)
    filas = [r for r in part if r["conjunto"] in CONJUNTOS and r["clase"] == "fuego" and r["version_ia"] == "ia_v1"]
    if any(r["lista_prueba"] for r in filas):
        raise SystemExit("hay videos de la prueba anterior en la lista")
    reparto = {r["archivo"] for r in leer_csv(os.path.join("datos_ampliacion", "fase2", "reparto.csv"))}
    if reparto & {r["archivo"] for r in filas}:
        raise SystemExit("hay videos del reparto de la ampliacion en la lista")
    v1 = {r["archivo"] for r in leer_csv(ETIQUETAS_V1)}
    faltan = [r["archivo"] for r in filas if r["archivo"] not in v1]
    if faltan:
        raise SystemExit(f"{len(faltan)} videos sin etiqueta v1")
    salida = [{"archivo": r["archivo"], "conjunto": r["conjunto"], "grupo": r["grupo"], "tipo_v1": r["tipo"],
               "calibra_umbral": r["calibra_umbral"], "duracion_s": r["duracion_s"]} for r in sorted(filas, key=lambda r: r["archivo"])]
    escribir_csv(LISTA, ["archivo", "conjunto", "grupo", "tipo_v1", "calibra_umbral", "duracion_s"], salida)
    print(f"videos con etiqueta v1 a reetiquetar: {len(salida)} | por conjunto: {dict(Counter(r['conjunto'] for r in salida))}")
    print(f"salida en {LISTA}")


def lista():
    return [r["archivo"] for r in leer_csv(LISTA)]


def modo_prompt(a):
    with open(os.path.join("prompts", "prompt_severidad_v2.txt"), encoding="utf-8") as f:
        original = f.read()
    copia = original
    reemplazos = [("resultados/ia_crudo_v2/", CRUDO + "/"),
                  ("ni ningun otro archivo de resultados/ (salvo", "ni ningun otro archivo de resultados/ ni de datos_ampliacion/ (salvo")]
    for viejo, nuevo in reemplazos:
        if viejo not in copia:
            raise SystemExit(f"no se encontro el texto a reemplazar: {viejo}")
        copia = copia.replace(viejo, nuevo)
    os.makedirs(PROMPTS, exist_ok=True)
    destino = os.path.join(PROMPTS, "prompt_severidad_v2.txt")
    with open(destino, "w", encoding="utf-8", newline="") as f:
        f.write(copia)

    def seccion(texto, nombre):
        i = texto.index("\n" + nombre)
        j = texto.index("\n\n", i + 1)
        return texto[i:j]

    secciones = ("NIVELES DE SEVERIDAD (", "REGLAS\n", "ENTRADA\nTu lote es un archivo CSV con las columnas archivo, tira_a",
                 "ENTRADA\nTu lote es un archivo CSV con las columnas archivo, cambio", "TAREA\n")
    iguales = all(seccion(original, s) == seccion(copia, s) for s in secciones)
    diff = list(difflib.unified_diff(original.splitlines(), copia.splitlines(), "prompts/prompt_severidad_v2.txt", destino, lineterm="", n=0))
    with open(os.path.join("datos_ampliacion", "prompts", "prompt_severidad_v2.txt"), encoding="utf-8") as f:
        ampliacion = f.read()
    diff_amp = list(difflib.unified_diff(ampliacion.splitlines(), copia.splitlines(), "datos_ampliacion/prompts/prompt_severidad_v2.txt", destino,
                                         lineterm="", n=0))
    with open(os.path.join(PROMPTS, "diferencias.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(diff) + "\n\n" + "\n".join(diff_amp) + "\n")
    mensaje = ("La carpeta del proyecto es: {ruta}. Lee el archivo datos_ampliacion\\reetiquetado\\prompts\\prompt_severidad_v2.txt de esa carpeta y "
               "sigue exactamente sus instrucciones. Sigue la PASADA {pasada}. Tu lote es datos_ampliacion\\reetiquetado\\lotes_v2\\{lote}.")
    with open(os.path.join(PROMPTS, "mensaje_subagente.txt"), "w", encoding="utf-8") as f:
        f.write(mensaje + "\n")
    print("\n".join(diff))
    print("\n".join(diff_amp))
    print(f"niveles, reglas, entradas y tarea identicos: {'si' if iguales else 'no'} | lineas cambiadas contra la ampliacion: "
          f"{sum(l.startswith('+') for l in diff_amp) - 1}")
    print(f"copia en {destino} | mensaje a cada subagente: {mensaje}")


def modo_tiras(a):
    ruta_t = os.path.join(TIRAS, "tiempos.csv")
    videos = lista()
    os.makedirs(TIRAS, exist_ok=True)
    if not os.path.exists(ruta_t) and any(os.path.exists(os.path.join(TIRAS, os.path.splitext(v)[0] + "_a.jpg")) for v in videos):
        raise SystemExit("hay tiras pero no esta tiempos.csv (quizas esta fuera del proyecto); vuelve a ponerlo antes de seguir")
    rutas = ev2.buscar_rutas(VIDEOS)
    hechos = set(ev2.leer_archivos(ruta_t)) if os.path.exists(ruta_t) else set()
    nuevo = not os.path.exists(ruta_t)
    faltan = [v for v in videos if v not in hechos]
    print(f"videos {len(videos)} | ya con tira {len(set(videos) & hechos)} | por hacer {len(faltan)}", flush=True)
    with open(ruta_t, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["archivo", "foto", "frame", "t_s"])
        for i, nombre in enumerate(faltan, 1):
            if nombre not in rutas:
                print(f"no encontrado: {nombre}")
                continue
            cap = cv2.VideoCapture(rutas[nombre])
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            capturas, leidos = ev2.capturar(rutas[nombre], np.linspace(0, max(total - 1, 0), a.fotos).astype(int).tolist())
            if len(capturas) < a.fotos and leidos > 0:
                capturas, leidos = ev2.capturar(rutas[nombre], np.linspace(0, leidos - 1, a.fotos).astype(int).tolist())
                print(f"   recontado: {nombre[:50]} | metadatos {total} fotogramas, reales {leidos}")
            if len(capturas) < a.fotos:
                print(f"menos de {a.fotos} fotos ({len(capturas)}): {nombre}")
                if not capturas:
                    continue
            base = os.path.splitext(nombre)[0]
            for parte, inicio in zip("ab", range(0, len(capturas), ev2.POR_IMAGEN)):
                img = ev2.armar_imagen(capturas[inicio:inicio + ev2.POR_IMAGEN], inicio + 1, a.ancho_foto)
                ev2.guardar_jpg(os.path.join(TIRAS, f"{base}_{parte}.jpg"), img)
            for k, (fr, t, _) in enumerate(capturas, 1):
                w.writerow([nombre, k, fr, round(t, 3)])
            f.flush()
            if i % 10 == 0:
                print(f"tiras: {i} de {len(faltan)}", flush=True)
    print(f"tiras en {TIRAS}")


def modo_preparar(a):
    hechos = [n for n in os.listdir(LOTES) if n.startswith("p1_lote_")] if os.path.isdir(LOTES) else []
    if hechos and not a.forzar:
        raise SystemExit(f"ya hay {len(hechos)} lotes en {LOTES}; usa --forzar para rehacerlos")
    fotos = Counter(r["archivo"] for r in leer_csv(os.path.join(TIRAS, "tiempos.csv")))
    videos = sorted(lista())
    faltan = [v for v in videos if v not in fotos]
    if faltan:
        raise SystemExit(f"faltan tiras de {len(faltan)} videos")
    duracion = {r["archivo"]: r["duracion_s"] for r in leer_csv("metadatos_videos.csv")}
    random.Random(a.semilla).shuffle(videos)
    os.makedirs(LOTES, exist_ok=True)
    n = 0
    for i in range(0, len(videos), a.tam_lote):
        n += 1
        filas = []
        for v in videos[i:i + a.tam_lote]:
            base = os.path.splitext(v)[0]
            filas.append({"archivo": v, "tira_a": f"{TIRAS}/{base}_a.jpg", "tira_b": f"{TIRAS}/{base}_b.jpg", "fotos": fotos[v], "duracion_s": duracion[v]})
        escribir_csv(os.path.join(LOTES, f"p1_lote_{n:02d}.csv"), ["archivo", "tira_a", "tira_b", "fotos", "duracion_s"], filas)
    print(f"videos {len(videos)} | lotes de {a.tam_lote}: {n} | en {LOTES} | menos de {a.fotos} fotos: {sum(fotos[v] < a.fotos for v in videos)}")


def mover_tiempos(a, sacar):
    pares = [(os.path.join(TIRAS, "tiempos.csv"), os.path.join(a.fuera, "tiempos.csv")),
             (os.path.join(TIRAS, "precision", "tiempos.csv"), os.path.join(a.fuera, "precision_tiempos.csv"))]
    hashes = json.load(open(HASHES, encoding="utf-8")) if os.path.exists(HASHES) else {}
    for dentro, fuera in pares:
        origen, destino = (dentro, fuera) if sacar else (fuera, dentro)
        if not os.path.exists(origen):
            continue
        if os.path.exists(destino):
            raise SystemExit(f"ya existe {destino}; revisa antes de mover")
        h = sha256(origen)
        if not sacar and hashes.get(dentro) not in (None, h):
            raise SystemExit(f"el sha-256 de {origen} no coincide con el registrado")
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        shutil.move(origen, destino)
        hashes[dentro] = h
        print(f"{'fuera' if sacar else 'dentro'}: {destino} | sha-256 {h[:16]}")
    with open(HASHES, "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=1)


def foto_carpetas():
    s = {}
    for carpeta in VIGILADAS:
        for raiz, _, archivos in os.walk(carpeta):
            for n in archivos:
                p = os.path.join(raiz, n).replace("\\", "/")
                if p.startswith(CRUDO + "/") or p == FOTO:
                    continue
                st = os.stat(p)
                s[p] = [st.st_size, st.st_mtime_ns]
    return s


def modo_foto(a):
    s = foto_carpetas()
    with open(FOTO, "w", encoding="utf-8") as f:
        json.dump(s, f)
    print(f"archivos vigilados {len(s)} en {', '.join(VIGILADAS)} (sin {CRUDO}) | foto en {FOTO}")


def modo_control(a):
    antes = json.load(open(FOTO, encoding="utf-8"))
    ahora = foto_carpetas()
    nuevos = sorted(set(ahora) - set(antes))
    quitados = sorted(set(antes) - set(ahora))
    cambiados = sorted(p for p in set(antes) & set(ahora) if antes[p] != ahora[p])
    print(f"fuera de {CRUDO}: nuevos {len(nuevos)} | quitados {len(quitados)} | cambiados {len(cambiados)}")
    for p in (nuevos + quitados + cambiados)[:20]:
        print(f"   {p}")
    esperados = {os.path.splitext(r["archivo"])[0] + ".json" for p in ev2.lotes_p1(espacio(a)) for r in ev2.leer_lote(p)}
    hay = {n for n in os.listdir(CRUDO) if os.path.isfile(os.path.join(CRUDO, n))} if os.path.isdir(CRUDO) else set()
    print(f"json en {CRUDO}: {len(hay)} | fuera de la lista: {sorted(hay - esperados)}")
    print(f"tiempos.csv dentro del proyecto: {'si' if os.path.exists(os.path.join(TIRAS, 'tiempos.csv')) else 'no'}")


def espacio(a, tiras=TIRAS):
    return SimpleNamespace(tiras=tiras, lotes=LOTES, crudo=CRUDO, videos=VIDEOS, modelo=a.modelo, tolerancia=a.tolerancia, repetir=a.repetir,
                           archivos_lote=a.archivos_lote, sep_min=a.sep_min, paso=a.paso, max_fotos=a.max_fotos, ancho_foto=a.ancho_foto,
                           tam_lote_p2=a.tam_lote_p2, semilla=a.semilla, alias=a.alias, agente=a.agente, salida_v2=SALIDA)


def tiras_para_revisar(a):
    if os.path.exists(os.path.join(TIRAS, "tiempos.csv")):
        return TIRAS
    if a.fuera and os.path.exists(os.path.join(a.fuera, "tiempos.csv")):
        return a.fuera
    raise SystemExit("no se encuentra tiempos.csv ni dentro ni fuera")


def modo_estado(a):
    tiempos = ev2.cargar_tiempos(os.path.join(tiras_para_revisar(a), "tiempos.csv"))
    ns = espacio(a)
    estado = {}
    rutas = ev2.lotes_p1(ns) + sorted(os.path.join(LOTES, n) for n in os.listdir(LOTES) if n.startswith("p1_repetir_"))
    for ruta in rutas:
        filas = ev2.leer_lote(ruta)
        ok = 0
        for r in filas:
            rj = os.path.join(CRUDO, os.path.splitext(r["archivo"])[0] + ".json")
            if os.path.exists(rj):
                try:
                    if ev2.revisar_json(ev2.leer_json(rj), r["archivo"], tiempos[r["archivo"]], ns) is None:
                        ok += 1
                except Exception:
                    pass
        estado[os.path.basename(ruta)] = f"{ok} de {len(filas)}"
    completos = [k for k, v in estado.items() if v.split(" de ")[0] == v.split(" de ")[1]]
    pendientes = [k for k in estado if k not in completos and k.startswith("p1_lote_")]
    with open(os.path.join(R, "estado_pasada1.json"), "w", encoding="utf-8") as f:
        json.dump({"lotes": estado, "completos": len(completos), "pendientes": pendientes}, f, indent=1)
    print(f"lotes completos {len(completos)} de {len([k for k in estado if k.startswith('p1_lote_')])} | pendientes: {', '.join(pendientes)}")


def tipo(r):
    if r["descartar"] == "1":
        return "descartado"
    ini = r["nivel_inicial"]
    if r["t_incontrolado"] and ini != "incontrolado":
        return f"{ini}_a_incontrolado"
    if r["t_incipiente"] and ini == "controlado":
        return "controlado_a_incipiente"
    return ini


def n_cambios(r):
    if r["descartar"] == "1":
        return 0
    ini, ti, tu = r["nivel_inicial"], r["t_incipiente"], r["t_incontrolado"]
    if ini == "controlado" and ti and tu:
        return 1 if float(ti) == float(tu) else 2
    return int(bool(ti) and ini == "controlado") + int(bool(tu) and ini != "incontrolado")


def nivel_max(r):
    if r["descartar"] == "1":
        return "descartado"
    return ev2.nivel_max_fila(r)


def sin_tildes(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").lower()


def modo_comparar(a):
    info = {r["archivo"]: r for r in leer_csv(LISTA)}
    v1 = {r["archivo"]: r for r in leer_csv(ETIQUETAS_V1)}
    v2 = {r["archivo"]: r for r in leer_csv(SALIDA)}
    faltan = [v for v in info if v not in v2]
    filas = []
    for v in sorted(info):
        if v not in v2:
            continue
        x, y = v1[v], v2[v]
        filas.append({"archivo": v, "conjunto": info[v]["conjunto"], "calibra_umbral": info[v]["calibra_umbral"],
                      "tipo_v1": tipo(x), "tipo_v2": tipo(y), "nivel_inicial_v1": "" if x["descartar"] == "1" else x["nivel_inicial"],
                      "nivel_inicial_v2": "" if y["descartar"] == "1" else y["nivel_inicial"], "nivel_max_v1": nivel_max(x), "nivel_max_v2": nivel_max(y),
                      "cambios_v1": n_cambios(x), "cambios_v2": n_cambios(y), "t_incipiente_v2": y["t_incipiente"], "t_incontrolado_v2": y["t_incontrolado"],
                      "descartar_v2": y["descartar"], "motivo_v2": y["motivo"], "cambia_etiqueta": int(tipo(x) != tipo(y))})
    escribir_csv(COMPARACION, list(filas[0].keys()), filas)
    L = ["# reetiquetado con el protocolo v2 de los videos de entrenamiento, validacion y calibracion con etiqueta v1", "",
         f"generado por `python resultados/v2/reetiquetar.py comparar`. etiquetas nuevas en `{SALIDA}` (aparte; `resultados/etiquetas_ia.csv` no se toca). "
         f"comparacion por video en `{COMPARACION}`.", "",
         f"videos en la lista: {len(info)} | con etiqueta v2 valida: {len(filas)} | sin etiqueta v2: {len(faltan)}", ""]
    for titulo, clave in (("cambia la etiqueta (tipo: descartado, nivel inicial y cambios)", "tipo"), ("cambia el nivel inicial", "nivel_inicial"),
                          ("cambia el nivel maximo", "nivel_max")):
        L += [f"## {titulo}", "", "| conjunto | videos | cambian |", "|---|---|---|"]
        for c in CONJUNTOS + ("total",):
            sub = [f for f in filas if c == "total" or f["conjunto"] == c]
            L.append(f"| {c} | {len(sub)} | {sum(f[clave + '_v1'] != f[clave + '_v2'] for f in sub)} |")
        L.append("")
    L += ["## tipo v1 contra tipo v2", "", "| v1 \\ v2 | " + " | ".join(sorted({f["tipo_v2"] for f in filas})) + " |",
          "|---|" + "---|" * len({f["tipo_v2"] for f in filas})]
    columnas = sorted({f["tipo_v2"] for f in filas})
    for t1 in sorted({f["tipo_v1"] for f in filas}):
        L.append(f"| {t1} | " + " | ".join(str(sum(f["tipo_v1"] == t1 and f["tipo_v2"] == t2 for f in filas)) for t2 in columnas) + " |")
    L += ["", "## cambios de nivel", "", "| conjunto | videos con cambio v1 | videos con cambio v2 | cambios v1 | cambios v2 | cambios nuevos |",
          "|---|---|---|---|---|---|"]
    for c in CONJUNTOS + ("total",):
        sub = [f for f in filas if c == "total" or f["conjunto"] == c]
        nuevos = sum(max(0, f["cambios_v2"] - f["cambios_v1"]) for f in sub)
        L.append(f"| {c} | {sum(f['cambios_v1'] > 0 for f in sub)} | {sum(f['cambios_v2'] > 0 for f in sub)} | {sum(f['cambios_v1'] for f in sub)} | "
                 f"{sum(f['cambios_v2'] for f in sub)} | {nuevos} |")
    cal = [f for f in filas if f["calibra_umbral"] == "si"]
    if cal:
        L += ["", f"videos de calibracion que hoy calibran el umbral (`calibra_umbral` = si): {len(cal)}; con v2 dejan de ser controlados sin cambio: "
              f"{sum(f['tipo_v2'] != 'controlado' for f in cal)}"]
    cambian = [f for f in filas if f["cambia_etiqueta"]]
    if cambian:
        L += ["", "## videos que cambian de etiqueta", "", "| video | conjunto | tipo v1 | tipo v2 | motivo v2 |", "|---|---|---|---|---|"]
        L += [f"| {f['archivo']} | {f['conjunto']} | {f['tipo_v1']} | {f['tipo_v2']} | {sin_tildes(f['motivo_v2'])} |" for f in cambian]
    desc = [f for f in filas if f["descartar_v2"] == "1"]
    if desc:
        L += ["", "## descartados por la ia en v2", "", "| video | conjunto | tipo v1 | motivo |", "|---|---|---|---|"]
        L += [f"| {f['archivo']} | {f['conjunto']} | {f['tipo_v1']} | {sin_tildes(f['motivo_v2'])} |" for f in desc]
    con = [f for f in filas if f["cambios_v2"] > 0]
    if con:
        L += ["", "## videos con cambio de nivel en v2", "", "| video | conjunto | tipo v1 | tipo v2 | t incipiente (s) | t incontrolado (s) |",
              "|---|---|---|---|---|---|"]
        L += [f"| {f['archivo']} | {f['conjunto']} | {f['tipo_v1']} | {f['tipo_v2']} | {f['t_incipiente_v2']} | {f['t_incontrolado_v2']} |" for f in con]
    os.makedirs(os.path.dirname(INFORME), exist_ok=True)
    with open(INFORME, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["lista", "prompt", "tiras", "preparar", "sacar_tiempos", "poner_tiempos", "foto", "control", "estado", "revisar",
                                    "precision", "revisar_p2", "juntar", "comparar"])
    p.add_argument("--forzar", action="store_true")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--fotos", type=int, default=48)
    p.add_argument("--ancho_foto", type=int, default=320)
    p.add_argument("--tam_lote", type=int, default=10)
    p.add_argument("--fuera", default="")
    p.add_argument("--modelo", default="claude-sonnet-5-5")
    p.add_argument("--tolerancia", type=float, default=0.1)
    p.add_argument("--repetir", default="")
    p.add_argument("--archivos_lote", nargs="+", default=[f"p1_lote_{i:02d}.csv" for i in range(1, 6)])
    p.add_argument("--sep_min", type=float, default=1.0)
    p.add_argument("--paso", type=float, default=0.5)
    p.add_argument("--max_fotos", type=int, default=24)
    p.add_argument("--tam_lote_p2", type=int, default=20)
    p.add_argument("--alias", default="sonnet")
    p.add_argument("--agente", default="anotador_severidad")
    a = p.parse_args()
    if a.modo in ("sacar_tiempos", "poner_tiempos") and not a.fuera:
        raise SystemExit("falta --fuera (carpeta fuera del proyecto para tiempos.csv)")
    os.makedirs(R, exist_ok=True)
    {"lista": modo_lista, "prompt": modo_prompt, "tiras": modo_tiras, "preparar": modo_preparar, "sacar_tiempos": lambda a: mover_tiempos(a, True),
     "poner_tiempos": lambda a: mover_tiempos(a, False), "foto": modo_foto, "control": modo_control, "estado": modo_estado,
     "revisar": lambda a: ev2.revisar(espacio(a, tiras_para_revisar(a))), "precision": lambda a: ev2.precision(espacio(a)),
     "revisar_p2": lambda a: ev2.revisar_p2(espacio(a)), "juntar": lambda a: ev2.juntar(espacio(a)), "comparar": modo_comparar}[a.modo](a)


if __name__ == "__main__":
    main()
