import os
import csv
import sys
import argparse
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import numpy as np
import cv2
import hojas_casi_duplicados as hc

F2 = "datos_ampliacion/fase2"
PARES = os.path.join(F2, "particion_actual_ids_cercanos.csv")
HOJAS = os.path.join(F2, "particion_actual_ids_hojas")
SERIES = os.path.join(F2, "particion_actual_series.csv")
VEREDICTOS = os.path.join(F2, "revision_particion_actual.csv")
RESUMEN = os.path.join(F2, "revision_particion_actual.md")
CONFIRMADOS = {"misma_escena", "mismo_evento", "misma_sesion"}


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def escribir_csv(ruta, campos, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def series(pares):
    padre = {}

    def raiz(x):
        padre.setdefault(x, x)
        while padre[x] != x:
            x = padre[x]
        return x

    for p in pares:
        ra, rb = raiz(p["archivo_a"]), raiz(p["archivo_b"])
        if ra != rb:
            padre[ra] = rb
    comp = defaultdict(set)
    for v in list(padre):
        comp[raiz(v)].add(v)
    return sorted((sorted(c) for c in comp.values()), key=lambda c: c[0])


def modo_hojas(a):
    pares = leer_csv(PARES)
    part = {r["archivo"]: r for r in leer_csv(os.path.join("resultados", "particion", "particion.csv"))}
    duracion = {r["archivo"]: r["duracion_s"] for r in leer_csv("metadatos_videos.csv")}
    os.makedirs(HOJAS, exist_ok=True)
    filas = []
    for n, videos in enumerate(series(pares), 1):
        npares = sum(1 for p in pares if p["archivo_a"] in videos)
        cab = np.full((30, a.fotos * a.ancho, 3), 20, np.uint8)
        cv2.putText(cab, f"serie {n} | {len(videos)} videos | {npares} pares", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 1, cv2.LINE_AA)
        bloques = [cab]
        for v in videos:
            fotos = hc.fotos_video(v, a.tiras)
            etiqueta = f"[{part[v]['conjunto']}] {v}"
            bloques.append(hc.fila(etiqueta, duracion.get(v, ""), fotos, a.fotos, a.ancho, a.alto))
            filas.append({"serie": n, "archivo": v, "conjunto": part[v]["conjunto"], "grupo": part[v]["grupo"],
                          "duracion_s": duracion.get(v, ""), "fotos_tira": len(fotos)})
        img = np.vstack(bloques)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(os.path.join(HOJAS, f"serie_{n:02d}.jpg"))
    escribir_csv(SERIES, ["serie", "archivo", "conjunto", "grupo", "duracion_s", "fotos_tira"], filas)
    print(f"series {len({f['serie'] for f in filas})} | videos {len(filas)} | pares {len(pares)}")
    print(f"salida en {HOJAS} y {SERIES}")


def modo_resumen(a):
    ver = leer_csv(VEREDICTOS)
    pares = leer_csv(PARES)
    clave = lambda x, y: tuple(sorted((x, y)))
    faltan = {clave(p["archivo_a"], p["archivo_b"]) for p in pares} - {clave(v["archivo_a"], v["archivo_b"]) for v in ver}
    if faltan:
        raise SystemExit(f"faltan veredictos de {len(faltan)} pares")
    lineas = ["# revision a ojo de los pares de id cercano de la particion actual", "",
              "solo lectura: no se cambio la particion ni ningun resultado. fuente: `particion_actual_ids_cercanos.csv` (74 pares de 61 videos en 19 series); "
              "hojas en `particion_actual_ids_hojas/` (una fila por video con fotos de su tira).", "",
              "veredictos: `misma_escena` (misma toma o el mismo lugar desde el mismo punto), `mismo_evento` (el mismo incendio filmado desde otro punto o en otro momento), "
              "`misma_sesion` (mismo autor y lugar en la misma sesion, con otro fuego), `solo_id` (el id es parecido pero el contenido no tiene relacion), `dudoso`.", ""]
    grupos = [("entrenamiento / prueba", [v for v in ver if v["conjuntos"] == "entrenamiento / prueba"]),
              ("otros conjuntos", [v for v in ver if v["conjuntos"] != "entrenamiento / prueba"])]
    for titulo, filas in grupos:
        c = Counter(v["veredicto"] for v in filas)
        lineas += [f"## {titulo}: {len(filas)} pares", "", "| veredicto | pares |", "|---|---|"]
        lineas += [f"| {k} | {c[k]} |" for k in ("misma_escena", "mismo_evento", "misma_sesion", "dudoso", "solo_id") if c[k]]
        lineas.append("")
    conf = [v for v in ver if v["veredicto"] in CONFIRMADOS]
    lineas += [f"## pares confirmados: {len(conf)}", "", "| serie | video a | conjunto a | video b | conjunto b | veredicto | nota |", "|---|---|---|---|---|---|---|"]
    for v in sorted(conf, key=lambda v: (int(v["serie"]), v["archivo_a"], v["archivo_b"])):
        lineas.append(f"| {v['serie']} | {v['archivo_a']} | {v['conjunto_a']} | {v['archivo_b']} | {v['conjunto_b']} | {v['veredicto']} | {v['nota']} |")
    c_conj = Counter(v["conjuntos"] for v in conf)
    lineas += ["", "| conjuntos | pares confirmados |", "|---|---|"] + [f"| {k} | {n} |" for k, n in c_conj.most_common()]
    afectados = defaultdict(set)
    for v in conf:
        afectados[v["conjunto_a"]].add(v["archivo_a"])
        afectados[v["conjunto_b"]].add(v["archivo_b"])
    lineas += ["", "| conjunto | videos con al menos un par confirmado en otro conjunto |", "|---|---|"]
    lineas += [f"| {k} | {len(afectados[k])} |" for k in ("entrenamiento", "validacion", "calibracion", "prueba") if afectados[k]]
    dud = [v for v in ver if v["veredicto"] == "dudoso"]
    if dud:
        lineas += ["", "## dudosos", "", "| serie | video a | conjunto a | video b | conjunto b | nota |", "|---|---|---|---|---|---|"]
        lineas += [f"| {v['serie']} | {v['archivo_a']} | {v['conjunto_a']} | {v['archivo_b']} | {v['conjunto_b']} | {v['nota']} |" for v in dud]
    with open(RESUMEN, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    print(f"veredictos {len(ver)} | {dict(Counter(v['veredicto'] for v in ver))}")
    print(f"confirmados por conjuntos: {dict(c_conj)}")
    print(f"salida en {RESUMEN}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["hojas", "resumen"])
    p.add_argument("--tiras", nargs="+", default=["tiras_v2", "tiras"])
    p.add_argument("--fotos", type=int, default=8)
    p.add_argument("--ancho", type=int, default=240)
    p.add_argument("--alto", type=int, default=135)
    a = p.parse_args()
    {"hojas": modo_hojas, "resumen": modo_resumen}[a.modo](a)


if __name__ == "__main__":
    main()
