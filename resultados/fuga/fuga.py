import os
import sys
import csv
import json
import argparse
import unicodedata
from collections import defaultdict, Counter

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import numpy as np

AQUI = os.path.join("resultados", "fuga")
REVISION = os.path.join("datos_ampliacion", "fase2", "revision_particion_actual.csv")
CORREGIDA = os.path.join("datos_ampliacion", "fase2", "particion_corregida.csv")
FUGA = {"misma_escena", "mismo_evento", "misma_sesion", "dudoso"}
EVAL = ("validacion", "calibracion", "prueba")


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def escribir_csv(ruta, campos, filas):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def pares_fuga():
    return [r for r in leer_csv(REVISION) if r["veredicto"] in FUGA]


def grupos(pares, particion, con_origen):
    padre = {}

    def raiz(x):
        padre.setdefault(x, x)
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x

    def unir(x, y):
        rx, ry = raiz(x), raiz(y)
        if rx != ry:
            padre[rx] = ry

    for p in pares:
        unir(p["archivo_a"], p["archivo_b"])
    if con_origen:
        por_origen = defaultdict(list)
        for v, r in particion.items():
            por_origen[r["grupo"]].append(v)
        implicados = set(padre)
        for vs in por_origen.values():
            if implicados & set(vs):
                for v in vs[1:]:
                    unir(vs[0], v)
    comp = defaultdict(set)
    for v in list(padre):
        comp[raiz(v)].add(v)
    return sorted((sorted(c) for c in comp.values()), key=lambda c: c[0])


def excluidos_prueba(pares, particion):
    salida = defaultdict(list)
    for p in pares:
        for x, y in ((p["archivo_a"], p["archivo_b"]), (p["archivo_b"], p["archivo_a"])):
            if particion[x]["conjunto"] == "prueba" and particion[y]["conjunto"] in ("entrenamiento", "validacion"):
                salida[x].append(f"{p['veredicto']} con {y} ({particion[y]['conjunto']})")
    return dict(salida)


def modo_particion(a):
    particion = {r["archivo"]: r for r in leer_csv(a.particion)}
    pares = pares_fuga()
    gs = grupos(pares, particion, False)
    gs_origen = grupos(pares, particion, True)
    if [sorted(g) for g in gs] != [sorted(g) for g in gs_origen]:
        print("aviso: los grupos de origen de la particion agregan videos a los grupos de fuga")
    gs = gs_origen
    filas, salen, mixtos = [], [], []
    grupo_de = {}
    for n, g in enumerate(gs, 1):
        conjuntos = sorted({particion[v]["conjunto"] for v in g})
        for v in g:
            grupo_de[v] = (n, conjuntos)
        if "entrenamiento" in conjuntos and len(conjuntos) > 1:
            salen += [v for v in g if particion[v]["conjunto"] == "entrenamiento"]
        if "prueba" in conjuntos and {"validacion", "calibracion"} & set(conjuntos):
            mixtos.append((n, g))
    for v, r in particion.items():
        n, conjuntos = grupo_de.get(v, ("", []))
        sale = v in salen
        filas.append(dict(r, conjunto_corregido="excluido" if sale else r["conjunto"], grupo_fuga=n, conjuntos_del_grupo=" / ".join(conjuntos),
                          motivo_correccion="mismo grupo de fuga que " + " y ".join(c for c in conjuntos if c != "entrenamiento") if sale else ""))
    campos = list(next(iter(particion.values())).keys()) + ["conjunto_corregido", "grupo_fuga", "conjuntos_del_grupo", "motivo_correccion"]
    escribir_csv(CORREGIDA, campos, filas)
    lineas = ["# particion corregida por fuga (propuesta, no aplicada)", "",
              f"pares de fuga (confirmados y dudosos): {len(pares)} | grupos: {len(gs)} | videos en grupos: {sum(len(g) for g in gs)}", "",
              f"salen del entrenamiento: {len(salen)} videos (validacion, calibracion y prueba no cambian)", "",
              "| grupo | video que sale | conjuntos del grupo |", "|---|---|---|"]
    lineas += [f"| {grupo_de[v][0]} | {v} | {' / '.join(grupo_de[v][1])} |" for v in sorted(salen, key=lambda v: (grupo_de[v][0], v))]
    lineas += ["", "## grupos entre validacion o calibracion y prueba (no se mueven)", "", "| grupo | videos (conjunto) |", "|---|---|"]
    lineas += [f"| {n} | " + ", ".join(f"{v} ({particion[v]['conjunto']})" for v in g if particion[v]["conjunto"] in EVAL) + " |" for n, g in mixtos]
    antes = Counter((r["conjunto"], r["clase"]) for r in particion.values())
    despues = Counter((f["conjunto_corregido"], f["clase"]) for f in filas)
    lineas += ["", "| conjunto | clase | antes | despues |", "|---|---|---|---|"]
    for k in sorted(set(antes) | set(despues)):
        lineas.append(f"| {k[0]} | {k[1]} | {antes[k]} | {despues[k]} |")
    os.makedirs(AQUI, exist_ok=True)
    with open(os.path.join(AQUI, "particion_corregida.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    print(f"pares {len(pares)} | grupos {len(gs)} | salen del entrenamiento {len(salen)} | grupos entre validacion o calibracion y prueba {len(mixtos)}")
    print(f"salida en {CORREGIDA} y {os.path.join(AQUI, 'particion_corregida.md')}")


def recortar(refs, fuera):
    return {c: dict(r, nivel=[v for v in r["nivel"] if v not in fuera], completa=[v for v in r["completa"] if v not in fuera]) for c, r in refs.items()}


def media(xs):
    v = [x for x in xs if x is not None]
    return (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else None) if v else (None, None)


def modo_metricas(a):
    from evaluacion_cap5 import ORDEN, NOMBRE, TEMPORALES, Fuentes, corridas_disponibles, agregar_sin_tiempo, mayoritaria, decidir, medir, \
        pesos_bootstrap, muestras_modelo, ic, leer
    from analisis_prueba import referencias
    from salidas_congeladas import leer_config
    config = leer_config(a.config)
    dec = config["decision"]
    particion = {r["archivo"]: r for r in leer_csv(a.particion)}
    excl = excluidos_prueba(pares_fuga(), particion)
    refs, sin_fuego = referencias("prueba", particion, a.metas)
    lista, faltan = corridas_disponibles(a, config)
    if faltan:
        print(f"aviso: faltan {len(faltan)} corridas: {', '.join(faltan[:8])}")
    agregar_sin_tiempo(a, config, lista)
    lista = [c for c in lista if c["grupo"] == "base"]
    fuentes = Fuentes(a, config)
    base = fuentes.pred(lista[0], "prueba")
    lista.append({"nombre": "clase mayoritaria", "modelo": "clase mayoritaria", "grupo": "base", "semilla": None, "fuente": "memoria",
                  "pred": {"prueba": mayoritaria(a, refs, {v: x["t"] for v, x in base.items()})}, "umbral": None})
    variantes = {"completa": refs, "limpia": recortar(refs, set(excl)),
                 "excluidos": {c: dict(r, nivel=[v for v in r["nivel"] if v in excl], completa=[v for v in r["completa"] if v in excl])
                               for c, r in refs.items()}}
    res = {k: {} for k in variantes}
    for c in lista:
        pred = fuentes.pred(c, "prueba")
        final, t_alerta = decidir(pred, c["umbral"], dec)
        for k, rf in variantes.items():
            res[k][c["nombre"]] = medir(pred, final, t_alerta, rf, sin_fuego, None, False)
        print(f"medido: {c['nombre']}", flush=True)
    guardado = leer(a.metricas_prueba)["corridas"]
    peor = 0.0
    for n, g in guardado.items():
        if n in res["completa"]:
            for clave in refs:
                r = res["completa"][n][clave]
                peor = max(peor, abs(r["f1"] - g["referencias"][clave]["final"]["f1"]), abs(r["map"]["0.5"]["promedio"] - g["referencias"][clave]["map"]["0.5"]["promedio"]))
                ga = g["referencias"][clave]["alerta"].get("0.1")
                if ga:
                    peor = max(peor, abs(r["alerta"]["0.1"]["fpr_controlado"] - ga["fpr_controlado"]))
    print(f"control de la prueba completa contra metricas.json: diferencia maxima {peor:.2e}", flush=True)
    if peor > 1e-9:
        raise SystemExit("la prueba completa no reproduce las metricas guardadas")

    def grupo(m):
        return [c["nombre"] for c in lista if c["modelo"] == m]

    modelos = [m for m in ORDEN if grupo(m)]
    salida = {"excluidos": excl, "videos": {}, "modelos": {}}
    for k, rf in variantes.items():
        salida["videos"][k] = {c: {"nivel": len(r["nivel"]), "completa": len(r["completa"])} for c, r in rf.items()}
    for k, rf in variantes.items():
        pesos = pesos_bootstrap(rf, a.remuestreos, a.semilla)
        for m in modelos:
            for clave in rf:
                rs = [res[k][n][clave] for n in grupo(m)]
                b = muestras_modelo([r["conf_videos"] for r in rs], pesos[clave])
                al = [r["alerta"].get("0.1") for r in rs]
                al = [x for x in al if x]
                fila = {"f1": media([r["f1"] for r in rs]), "f1_ic": ic(b["f1"][1]), "kappa": media([r["kappa"] for r in rs]), "kappa_ic": ic(b["kappa"][1]),
                        "map_05": media([r["map"]["0.5"]["promedio"] for r in rs]), "semillas": len(rs)}
                if al:
                    fila.update({"fpr_sin_fuego": media([x["fpr_sin_fuego"] for x in al]), "fpr_controlado": media([x["fpr_controlado"] for x in al]),
                                 "n_controlado": al[0]["n_controlado"], "n_sin_fuego": al[0]["n_sin_fuego"],
                                 "ewt_mediana": media([x["ewt_mediana"] for x in al]), "n_cambio": al[0]["n_cambio"],
                                 "antes_del_cambio": media([x["antes_del_cambio"] for x in al]), "sin_alerta": media([x["sin_alerta"] for x in al])})
                salida["modelos"].setdefault(m, {}).setdefault(clave, {})[k] = fila
    os.makedirs(AQUI, exist_ok=True)
    with open(os.path.join(AQUI, "metricas_prueba_limpia.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=1)
    escribir_csv(os.path.join(AQUI, "prueba_excluidos.csv"), ["archivo", "motivo"],
                 [{"archivo": v, "motivo": " | ".join(m)} for v, m in sorted(excl.items())])
    informe(salida, {k: sin_tildes(v) for k, v in NOMBRE.items()}, modelos)


def f3(x, d=3, signo=False):
    if x is None:
        return "-"
    return f"{x:+.{d}f}" if signo else f"{x:.{d}f}"


def sin_tildes(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").lower()


def informe(s, NOMBRE, modelos):
    v = s["videos"]
    L = ["# impacto de la fuga en la prueba del cap. 5 (salidas congeladas, sin reentrenar)", "",
         "generado por `python resultados/fuga/fuga.py metricas`. prueba limpia: la prueba sin los videos de prueba con un par confirmado o dudoso en "
         "entrenamiento o validacion (`prueba_excluidos.csv`). misma decision (umbral 0.5, histeresis 2 s, alerta conformal alfa 0.1), mismos umbrales, "
         "mismas semillas y el mismo bootstrap de videos (1000 remuestreos, semilla 42) que `evaluacion_cap5.py`. la prueba completa reproduce "
         "`resultados/prueba/metricas.json` (control en la salida del script).", "",
         f"videos excluidos: {len(s['excluidos'])}.", "",
         "| referencia | videos de fuego (completa / limpia / excluidos) | con referencia completa de cambios (completa / limpia / excluidos) |", "|---|---|---|"]
    for c in ("ia", "humano"):
        L.append(f"| {c} | {v['completa'][c]['nivel']} / {v['limpia'][c]['nivel']} / {v['excluidos'][c]['nivel']} | "
                 f"{v['completa'][c]['completa']} / {v['limpia'][c]['completa']} / {v['excluidos'][c]['completa']} |")
    for c, titulo in (("ia", "referencia de la ia"), ("humano", "referencia humana")):
        L += ["", f"## nivel por segundo, {titulo}", "",
              "| modelo | f1 macro completa [ic 95 %] | f1 macro limpia [ic 95 %] | diferencia | f1 en los excluidos | kappa completa | kappa limpia | map 0.5 completa | map 0.5 limpia |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m in modelos:
            d = s["modelos"][m][c]
            co, li, ex = d["completa"], d["limpia"], d["excluidos"]
            L.append(f"| {NOMBRE[m]} | {f3(co['f1'][0])} [{f3(co['f1_ic'][0])}, {f3(co['f1_ic'][1])}] | {f3(li['f1'][0])} [{f3(li['f1_ic'][0])}, {f3(li['f1_ic'][1])}] | "
                     f"{f3(li['f1'][0] - co['f1'][0], signo=True)} | {f3(ex['f1'][0])} | {f3(co['kappa'][0])} | {f3(li['kappa'][0])} | "
                     f"{f3(co['map_05'][0])} | {f3(li['map_05'][0])} |")
    L += ["", "## alerta (alfa 0.1)", "",
          "| modelo | falsas alarmas sin fuego completa / limpia | controlados ia completa / limpia | controlados humana completa / limpia | "
          "ewt ia completa / limpia (s) | ewt humana completa / limpia (s) |", "|---|---|---|---|---|---|"]
    for m in modelos:
        d = s["modelos"][m]
        if "fpr_sin_fuego" not in d["ia"]["completa"]:
            continue
        g = lambda c, k, x: d[c][k][x][0]
        L.append(f"| {NOMBRE[m]} | {f3(g('ia', 'completa', 'fpr_sin_fuego'))} / {f3(g('ia', 'limpia', 'fpr_sin_fuego'))} | "
                 f"{f3(g('ia', 'completa', 'fpr_controlado'))} / {f3(g('ia', 'limpia', 'fpr_controlado'))} | "
                 f"{f3(g('humano', 'completa', 'fpr_controlado'))} / {f3(g('humano', 'limpia', 'fpr_controlado'))} | "
                 f"{f3(g('ia', 'completa', 'ewt_mediana'), 1, True)} / {f3(g('ia', 'limpia', 'ewt_mediana'), 1, True)} | "
                 f"{f3(g('humano', 'completa', 'ewt_mediana'), 1, True)} / {f3(g('humano', 'limpia', 'ewt_mediana'), 1, True)} |")
    d0 = s["modelos"][modelos[0]]
    L += ["", f"videos por grupo de la alerta: sin fuego {d0['ia']['completa']['n_sin_fuego']} / {d0['ia']['limpia']['n_sin_fuego']}; "
          f"controlados ia {d0['ia']['completa']['n_controlado']} / {d0['ia']['limpia']['n_controlado']}; "
          f"controlados humana {d0['humano']['completa']['n_controlado']} / {d0['humano']['limpia']['n_controlado']}; "
          f"con cambio a incontrolado ia {d0['ia']['completa']['n_cambio']} / {d0['ia']['limpia']['n_cambio']}; "
          f"humana {d0['humano']['completa']['n_cambio']} / {d0['humano']['limpia']['n_cambio']}."]
    with open(os.path.join(AQUI, "metricas_prueba_limpia.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["particion", "metricas"])
    p.add_argument("--config", default=os.path.join("resultados", "configuracion_final.json"))
    p.add_argument("--particion", default=os.path.join("resultados", "particion", "particion.csv"))
    p.add_argument("--metas", default=os.path.join("resultados", "particion", "metas.csv"))
    p.add_argument("--datos", default=os.path.join("runs_fuego", "escena_v2"))
    p.add_argument("--salidas", default=os.path.join("runs_fuego", "salidas_congeladas"))
    p.add_argument("--pesos", default=os.path.join("runs_fuego", "cap5"))
    p.add_argument("--entrenamientos", default=os.path.join("resultados", "cap5", "entrenamientos"))
    p.add_argument("--regla", default=os.path.join("runs_fuego", "cap5", "regla"))
    p.add_argument("--regla_json", default=os.path.join("resultados", "cap5", "regla.json"))
    p.add_argument("--metricas_prueba", default=os.path.join("resultados", "prueba", "metricas.json"))
    p.add_argument("--remuestreos", type=int, default=1000)
    p.add_argument("--semilla", type=int, default=42)
    a = p.parse_args()
    {"particion": modo_particion, "metricas": modo_metricas}[a.modo](a)


if __name__ == "__main__":
    main()
