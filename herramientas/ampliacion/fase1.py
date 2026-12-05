import os
import re
import csv
import sys
import json
import math
import random
import hashlib
import argparse
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SR = "sin registro"
CONJUNTOS_EVAL = {"validacion", "calibracion", "prueba"}
SERIES = [(("milpitas", "fire investigation"), "union: fire investigation milpitas"),
          (("klart auf", "klärt auf"), "union: klart auf"),
          (("dutch firefighters", "brandweer"), "union: canal dutch firefighters"),
          (("1564726580", "14035491"), "union: 14035491")]
GENERICOS = {"videoplayback"}
PRIORIDADES = {1: "posible controlado a incipiente", 2: "posible crecimiento hasta incontrolado", 3: "crecimiento debil",
               4: "crecimiento de humo", 5: "estable", 6: "tramo util corto", 7: "sin curva", 8: "sin fuego sostenido en la curva"}


def leer_csv(ruta):
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def escribir_csv(ruta, campos, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def normalizar(origen):
    return re.sub(r"\s+", " ", origen.strip().lower())


def clave_natural(nombre):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", nombre.lower())]


def es_copia(nombre):
    return bool(re.search(r" - copy|\(\d+\)\.\w+$|copia", nombre.lower())) and not nombre.lower().startswith("video (")


def familia(nombre):
    s = os.path.splitext(nombre)[0].lower()
    s = re.sub(r"\s*-\s*copy$|\s*copia$", "", s)
    s = re.sub(r"\s*\(\d+\)$", "", s)
    return re.sub(r"\s+", " ", s.strip())


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def buscar_rutas(carpetas):
    rutas = {}
    for carpeta in carpetas:
        for raiz, _, archivos in os.walk(carpeta):
            for n in archivos:
                rutas.setdefault(n, os.path.join(raiz, n))
    return rutas


def duplicados_exactos(rutas, nombres):
    por_tamano = defaultdict(list)
    for n in nombres:
        if n in rutas:
            por_tamano[os.path.getsize(rutas[n])].append(n)
    grupos = defaultdict(list)
    hasheados = 0
    for tamano, ns in por_tamano.items():
        if len(ns) > 1:
            for n in ns:
                grupos[(sha256(rutas[n]), tamano)].append(n)
                hasheados += 1
    return [sorted(ns, key=clave_natural) for ns in grupos.values() if len(ns) > 1], hasheados


def sostenido(t, x, dur):
    mejor, k = None, 0
    for i in range(len(t)):
        k = max(k, i)
        while k < len(t) and t[k] - t[i] < dur - 1e-6:
            k += 1
        if k >= len(t):
            break
        v = min(x[i:k + 1])
        mejor = v if mejor is None else max(mejor, v)
    return mejor


def primero_sostenido(t, cond, dur):
    i = 0
    while i < len(t):
        if cond[i]:
            j = i
            while j + 1 < len(t) and cond[j + 1]:
                j += 1
            if t[j] - t[i] >= dur - 1e-6:
                return t[i]
            i = j + 1
        else:
            i += 1
    return None


def medir_curva(ruta, p, a):
    filas = leer_csv(ruta)
    t = [float(r["t"]) for r in filas]
    fs = [float(r["fuego_suave"]) for r in filas]
    hs = [float(r["humo_suave"]) for r in filas]
    t0, t1 = float(p["t_inicio_util"]), float(p["t_fin_util"])
    idx = [i for i, x in enumerate(t) if t0 <= x <= t1]
    tu, fu, hu = [t[i] for i in idx], [fs[i] for i in idx], [hs[i] for i in idx]
    a0, h0 = float(p["a0"]), float(p["h0"])
    a_s, h_s = sostenido(tu, fu, a.sostener), sostenido(tu, hu, a.sostener)
    if a_s is None:
        return None
    umbral = max(a.factor_crec * a0, a0 + a.suma_crec)
    return {"a0": a0, "h0": h0, "a_sost": a_s, "h_sost": h_s, "incremento": a_s - a0, "umbral_crec": umbral,
            "t_crecimiento": primero_sostenido(tu, [v >= umbral for v in fu], a.sostener)}


def prioridad_de(p, m, a):
    if p is None:
        return 7
    if p["descartar"] == "1":
        return 8
    if m is None:
        return 6
    controlado = m["a0"] < a.area_incontrolado and m["h0"] < a.humo_incontrolado
    crece = m["a_sost"] >= max(a.factor_crec * m["a0"], m["a0"] + a.suma_crec)
    debil = m["a_sost"] >= max(a.factor_debil * m["a0"], m["a0"] + a.suma_debil)
    if controlado and crece and m["a_sost"] < a.area_incontrolado and m["h_sost"] < a.humo_incontrolado:
        return 1
    if controlado and crece:
        return 2
    if controlado and debil:
        return 3
    if m["h_sost"] - m["h0"] >= a.suma_humo:
        return 4
    return 5


def ritmo(ancho, alto, a):
    lado = min(ancho, alto)
    if lado <= 720:
        return a.ritmo_720
    if lado <= 1080:
        return a.ritmo_1080
    return a.ritmo_4k


def repartir_por_estrato(videos, estrato, n_prueba, aptos, rng):
    por = defaultdict(list)
    for v in videos:
        por[estrato[v]].append(v)
    total = len(videos)
    cuota = {e: n_prueba * len(vs) / total for e, vs in por.items()}
    base = {e: int(math.floor(c)) for e, c in cuota.items()}
    resto = n_prueba - sum(base.values())
    for e in sorted(cuota, key=lambda e: (-(cuota[e] - base[e]), e))[:resto]:
        base[e] += 1
    prueba = set()
    faltan = 0
    for e in sorted(por):
        candidatos = sorted(v for v in por[e] if v in aptos)
        rng.shuffle(candidatos)
        elegidos = candidatos[:base[e]]
        faltan += base[e] - len(elegidos)
        prueba.update(elegidos)
    if faltan:
        libres = sorted(v for v in videos if v in aptos and v not in prueba)
        rng.shuffle(libres)
        prueba.update(libres[:faltan])
    return prueba, base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadatos", default="metadatos_videos.csv")
    p.add_argument("--particion", default=os.path.join("resultados", "particion", "particion.csv"))
    p.add_argument("--uniones", default=os.path.join("resultados", "particion", "uniones.csv"))
    p.add_argument("--excluidos", default=os.path.join("resultados", "excluidos.csv"))
    p.add_argument("--propuestas", nargs="+", default=["propuestas.csv", "propuestas_extra.csv"])
    p.add_argument("--curvas", default="curvas")
    p.add_argument("--videos", nargs="+", default=[os.path.join("real_video", "real_video", "fire"),
                                                   os.path.join("real_video", "real_video", "non_fire")])
    p.add_argument("--n_fuego", type=int, default=400)
    p.add_argument("--n_sin_fuego", type=int, default=170)
    p.add_argument("--n_prueba_fuego", type=int, default=100)
    p.add_argument("--n_prueba_sin_fuego", type=int, default=40)
    p.add_argument("--dur_min", type=float, default=5.0)
    p.add_argument("--sostener", type=float, default=2.0)
    p.add_argument("--factor_crec", type=float, default=1.5)
    p.add_argument("--suma_crec", type=float, default=0.01)
    p.add_argument("--factor_debil", type=float, default=1.25)
    p.add_argument("--suma_debil", type=float, default=0.005)
    p.add_argument("--suma_humo", type=float, default=0.1)
    p.add_argument("--area_incontrolado", type=float, default=0.25)
    p.add_argument("--humo_incontrolado", type=float, default=0.4)
    p.add_argument("--ritmo_720", type=float, default=0.37)
    p.add_argument("--ritmo_1080", type=float, default=0.73)
    p.add_argument("--ritmo_4k", type=float, default=1.12)
    p.add_argument("--horas_corrida_v3", type=float, default=6.22)
    p.add_argument("--ritmo_preanotar", type=float, default=0.14)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--salida", default=os.path.join("datos_ampliacion", "fase1"))
    a = p.parse_args()
    os.chdir(RAIZ)
    os.makedirs(a.salida, exist_ok=True)
    rng = random.Random(a.semilla)

    meta = {r["archivo"]: r for r in leer_csv(a.metadatos)}
    part = {r["archivo"]: r for r in leer_csv(a.particion)}
    uniones = {r["archivo"]: r["grupo"] for r in leer_csv(a.uniones)}
    excluidos_reg = {r["archivo"]: r for r in leer_csv(a.excluidos)}
    prop = {}
    for ruta in a.propuestas:
        for r in leer_csv(ruta):
            prop[r["archivo"]] = r
    clase = {v: ("fuego" if r["clase"] == "fire" else "sin_fuego") for v, r in meta.items()}
    print(f"metadatos: {len(meta)} videos | fuego {sum(c == 'fuego' for c in clase.values())} | sin fuego "
          f"{sum(c == 'sin_fuego' for c in clase.values())} | en la particion {len(part)}")

    grupo, union_nombre = {}, {}
    for v in meta:
        grupo[v] = part[v]["grupo"] if v in part else (uniones.get(v) or f"{clase[v]}: {normalizar(meta[v]['origen'])}")
        if v not in part and v not in uniones:
            nombre = v.lower()
            for claves, g in SERIES:
                if any(k in nombre for k in claves):
                    grupo[v], union_nombre[v] = g, g
                    break
    conjuntos_grupo = defaultdict(set)
    for v, r in part.items():
        conjuntos_grupo[r["grupo"]].add(r["conjunto"])
    fam = {v: ("video (n)" if v.lower().startswith("video (") else familia(v)) for v in meta}
    conjuntos_fam = defaultdict(set)
    for v, r in part.items():
        conjuntos_fam[fam[v]].add(r["conjunto"])

    rutas = buscar_rutas(a.videos)
    sin_ruta = [v for v in meta if v not in rutas]
    grupos_dup, hasheados = duplicados_exactos(rutas, list(meta))
    copia_de = {}
    for ns in grupos_dup:
        orden = sorted(ns, key=lambda n: (n not in part, part.get(n, {}).get("conjunto") == "fuera", es_copia(n), clave_natural(n)))
        conservado = orden[0]
        for n in ns:
            if n != conservado:
                copia_de[n] = conservado
    coincide_reg = set(copia_de) == set(excluidos_reg)
    print(f"sha-256: {hasheados} archivos con tamano repetido | {len(grupos_dup)} grupos de copias exactas | "
          f"{len(copia_de)} copias | igual a resultados/excluidos.csv: {'si' if coincide_reg else 'no'}")

    no_etiq = [v for v in meta if v not in part]
    filas, metricas = [], {}
    for v in sorted(no_etiq, key=lambda v: (clase[v], clave_natural(v))):
        cg = conjuntos_grupo.get(grupo[v], set())
        cf = conjuntos_fam.get(fam[v], set()) if fam[v] not in GENERICOS else set()
        estado, motivo = "elegible", ""
        if v in copia_de:
            estado, motivo = "excluido", f"copia exacta (sha-256) de {copia_de[v]}"
        elif cg & CONJUNTOS_EVAL:
            estado = "excluido"
            motivo = ("misma serie o canal (union por nombre) que " if v in union_nombre else "mismo grupo de origen que ") + \
                     "/".join(sorted(cg & CONJUNTOS_EVAL))
        elif cf & CONJUNTOS_EVAL:
            estado, motivo = "excluido", "misma familia de nombre que " + "/".join(sorted(cf & CONJUNTOS_EVAL))
        elif "entrenamiento" in cg or "entrenamiento" in cf:
            estado, motivo = "solo_entrenamiento", "origen o familia ya en entrenamiento"
        elif "fuera" in cg:
            estado, motivo = "solo_entrenamiento", "grupo con videos fuera de la particion"
        fila = {"archivo": v, "clase": clase[v], "origen": meta[v]["origen"], "grupo": grupo[v], "union_por_nombre": union_nombre.get(v, ""),
                "familia": fam[v], "duracion_s": meta[v]["duracion_s"], "ancho": meta[v]["ancho"], "alto": meta[v]["alto"],
                "fps": meta[v]["fps"], "conjuntos_del_grupo": "/".join(sorted(cg)), "copia_de": copia_de.get(v, ""),
                "estado": estado, "motivo": motivo, "tiene_curva": "si" if v in prop else "no"}
        if clase[v] == "fuego":
            pr = prop.get(v)
            m = None
            if pr is not None and pr["descartar"] != "1":
                ruta_c = os.path.join(a.curvas, os.path.splitext(v)[0] + ".csv")
                m = medir_curva(ruta_c, pr, a) if os.path.exists(ruta_c) else None
            metricas[v] = m
            k = prioridad_de(pr, m, a)
            fila.update(prioridad=k, prioridad_texto=PRIORIDADES[k], nivel_reglas=pr["nivel_inicial"] if pr else "",
                        claridad=pr["claridad"] if pr else "", motivos_reglas=pr["motivos"] if pr else "")
            if m:
                fila.update(a0=round(m["a0"], 4), a_sost=round(m["a_sost"], 4), incremento=round(m["incremento"], 4),
                            h0=round(m["h0"], 4), h_sost=round(m["h_sost"], 4),
                            t_crecimiento="" if m["t_crecimiento"] is None else round(m["t_crecimiento"], 2))
        filas.append(fila)
    por_nombre = {f["archivo"]: f for f in filas}
    tam_fam = Counter(fam[v] for v in no_etiq if por_nombre[v]["estado"] != "excluido")

    def apto_prueba(v):
        f = por_nombre[v]
        return f["estado"] == "elegible" and fam[v] not in GENERICOS and tam_fam[fam[v]] == 1 and not conjuntos_fam.get(fam[v])

    fuego = [v for v in no_etiq if clase[v] == "fuego" and por_nombre[v]["estado"] != "excluido"]
    azar = {v: i for i, v in enumerate(rng.sample(sorted(fuego), len(fuego)))}

    def clave_fuego(v):
        f = por_nombre[v]
        corto = float(meta[v]["duracion_s"]) < a.dur_min
        dudosa = f.get("claridad") == "dudosa"
        m = metricas.get(v)
        if f["prioridad"] <= 4:
            return (corto, f["prioridad"], dudosa, -(m["incremento"] if m else 0.0), v)
        return (corto, f["prioridad"], azar[v], v)

    orden = sorted(fuego, key=clave_fuego)
    elegidos_f, usadas, usados_g = [], set(), set()
    for v in orden:
        if len(elegidos_f) < a.n_fuego and fam[v] not in usadas and grupo[v] not in usados_g:
            elegidos_f.append(v)
            usadas.add(fam[v])
            usados_g.add(grupo[v])
    for v in orden:
        if len(elegidos_f) >= a.n_fuego:
            break
        if v not in elegidos_f:
            elegidos_f.append(v)

    sin = [v for v in no_etiq if clase[v] == "sin_fuego" and por_nombre[v]["estado"] != "excluido"]
    elegidos_s = []
    for largos in (True, False):
        por_grupo_sf = defaultdict(list)
        for v in sorted(sin):
            if (float(meta[v]["duracion_s"]) >= a.dur_min) == largos:
                por_grupo_sf[grupo[v]].append(v)
        for g in sorted(por_grupo_sf):
            rng.shuffle(por_grupo_sf[g])
        grupos_sf = sorted(por_grupo_sf)
        rng.shuffle(grupos_sf)
        ronda = 0
        while len(elegidos_s) < a.n_sin_fuego and any(len(por_grupo_sf[g]) > ronda for g in grupos_sf):
            for g in grupos_sf:
                if len(por_grupo_sf[g]) > ronda and len(elegidos_s) < a.n_sin_fuego:
                    elegidos_s.append(por_grupo_sf[g][ronda])
            ronda += 1

    estrato = {v: PRIORIDADES[por_nombre[v]["prioridad"]] for v in elegidos_f}
    aptos_f = {v for v in elegidos_f if apto_prueba(v)}
    prueba_f, cuotas = repartir_por_estrato(elegidos_f, estrato, a.n_prueba_fuego, aptos_f, rng)
    aptos_s = {v for v in elegidos_s if apto_prueba(v)}
    prueba_s = set()
    if aptos_s:
        prueba_s, _ = repartir_por_estrato(sorted(aptos_s), {v: "sin_fuego" for v in aptos_s}, min(a.n_prueba_sin_fuego, len(aptos_s)),
                                           aptos_s, rng)
    n_entreno_s = a.n_sin_fuego - a.n_prueba_sin_fuego
    resto_s = [v for v in elegidos_s if v not in prueba_s]
    entreno_s = set(resto_s[:n_entreno_s])
    reserva_s = set(resto_s[n_entreno_s:])
    propuesta = {}
    for v in elegidos_f:
        propuesta[v] = "prueba_nueva" if v in prueba_f else "entrenamiento"
    for v in elegidos_s:
        propuesta[v] = "prueba_nueva" if v in prueba_s else ("entrenamiento" if v in entreno_s else "reserva")

    conj_nuevo = defaultdict(set)
    for v, c in propuesta.items():
        if c != "reserva":
            conj_nuevo[grupo[v]].add(c)
    cruzados = [g for g, cs in conj_nuevo.items() if len(cs) > 1]
    fuga_eval = [v for v, c in propuesta.items() if conjuntos_grupo.get(grupo[v], set()) & CONJUNTOS_EVAL]
    fuga_prueba = [v for v, c in propuesta.items() if c == "prueba_nueva" and conjuntos_grupo.get(grupo[v])]
    fam_nuevo = defaultdict(set)
    for v, c in propuesta.items():
        if c != "reserva" and fam[v] not in GENERICOS:
            fam_nuevo[fam[v]].add(c)
    fam_cruzadas = [f for f, cs in fam_nuevo.items() if len(cs) > 1]
    if cruzados or fuga_eval or fuga_prueba or fam_cruzadas:
        raise SystemExit(f"fallo de la comprobacion: grupos cruzados {len(cruzados)}, con validacion/calibracion/prueba {len(fuga_eval)}, "
                         f"prueba nueva con origen ya usado {len(fuga_prueba)}, familias cruzadas {len(fam_cruzadas)}")

    for f in filas:
        v = f["archivo"]
        f["elegido"] = "si" if v in propuesta else "no"
        f["conjunto_propuesto"] = propuesta.get(v, "")
        f["apto_prueba_nueva"] = "si" if apto_prueba(v) else "no"
    campos = ["archivo", "clase", "origen", "grupo", "union_por_nombre", "familia", "duracion_s", "ancho", "alto", "fps",
              "conjuntos_del_grupo", "copia_de", "estado", "motivo", "tiene_curva", "prioridad", "prioridad_texto", "nivel_reglas",
              "claridad", "motivos_reglas", "a0", "a_sost", "incremento", "h0", "h_sost", "t_crecimiento", "apto_prueba_nueva", "elegido",
              "conjunto_propuesto"]
    escribir_csv(os.path.join(a.salida, "no_etiquetados.csv"), campos, filas)
    escribir_csv(os.path.join(a.salida, "elegidos_fuego.csv"), campos, [por_nombre[v] for v in elegidos_f])
    escribir_csv(os.path.join(a.salida, "elegidos_sin_fuego.csv"), campos, [por_nombre[v] for v in elegidos_s])
    escribir_csv(os.path.join(a.salida, "reparto_propuesto.csv"), ["archivo", "clase", "grupo", "conjunto_propuesto", "prioridad_texto",
                                                                   "duracion_s"],
                 [por_nombre[v] for v in sorted(propuesta, key=lambda v: (propuesta[v], clase[v], clave_natural(v)))])
    alternativa = [v for v in no_etiq if clase[v] == "sin_fuego" and por_nombre[v]["estado"] == "excluido" and v not in copia_de
                   and conjuntos_grupo.get(grupo[v], set()) == {"prueba"}]
    escribir_csv(os.path.join(a.salida, "sin_fuego_de_origenes_de_prueba.csv"), campos, [por_nombre[v] for v in sorted(alternativa, key=clave_natural)])

    def horas(vs):
        return sum(float(meta[v]["duracion_s"]) for v in vs) / 3600.0

    def proceso(vs):
        return sum(float(meta[v]["duracion_s"]) * ritmo(int(meta[v]["ancho"]), int(meta[v]["alto"]), a) for v in vs) / 3600.0

    corrida = [v for v in part if v not in copia_de]
    ritmo_global = a.horas_corrida_v3 / horas(corrida)
    nuevos = elegidos_f + elegidos_s
    resumen = {
        "videos": {"fuego": sum(c == "fuego" for c in clase.values()), "sin_fuego": sum(c == "sin_fuego" for c in clase.values()),
                   "en_particion": len(part), "sin_ruta": len(sin_ruta)},
        "no_etiquetados": {c: dict(Counter(por_nombre[v]["estado"] for v in no_etiq if clase[v] == c)) for c in ("fuego", "sin_fuego")},
        "motivos_exclusion": dict(Counter((por_nombre[v]["motivo"].split(" de ")[0] if por_nombre[v]["motivo"].startswith("copia")
                                           else por_nombre[v]["motivo"]) + f" ({clase[v]})"
                                          for v in no_etiq if por_nombre[v]["estado"] == "excluido")),
        "union_por_nombre": {v: union_nombre[v] for v in no_etiq if v in union_nombre},
        "sha256": {"archivos_hasheados": hasheados, "grupos": len(grupos_dup), "copias": len(copia_de), "igual_a_excluidos_csv": coincide_reg},
        "prioridades_elegibles_fuego": {PRIORIDADES[k]: n for k, n in sorted(Counter(por_nombre[v]["prioridad"] for v in fuego).items())},
        "prioridades_elegidos_fuego": {PRIORIDADES[k]: n for k, n in sorted(Counter(por_nombre[v]["prioridad"] for v in elegidos_f).items())},
        "elegidos_fuego_menos_de_5s": sum(float(meta[v]["duracion_s"]) < a.dur_min for v in elegidos_f),
        "elegidos_fuego_familias_repetidas": sum(c - 1 for c in Counter(fam[v] for v in elegidos_f).values() if c > 1),
        "elegidos_fuego_grupos_distintos": len({grupo[v] for v in elegidos_f}),
        "nivel_reglas_elegidos_fuego": dict(Counter(por_nombre[v]["nivel_reglas"] for v in elegidos_f)),
        "sin_fuego_grupos_elegidos": len({grupo[v] for v in elegidos_s}),
        "sin_fuego_elegidos_menos_de_5s": sum(float(meta[v]["duracion_s"]) < a.dur_min for v in elegidos_s),
        "sin_fuego_aptos_prueba_nueva": len([v for v in sin if apto_prueba(v)]),
        "cuotas_prueba_fuego": cuotas,
        "reparto": {c: dict(Counter(clase[v] for v in propuesta if propuesta[v] == c)) for c in ("entrenamiento", "prueba_nueva", "reserva")},
        "reparto_prioridad_prueba": dict(Counter(estrato[v] for v in prueba_f)),
        "grupos": {c: len({grupo[v] for v in propuesta if propuesta[v] == c}) for c in ("entrenamiento", "prueba_nueva", "reserva")},
        "horas_video": {"fuego": round(horas(elegidos_f), 2), "sin_fuego": round(horas(elegidos_s), 2), "total": round(horas(nuevos), 2)},
        "resolucion_elegidos": dict(Counter("hasta 720p" if min(int(meta[v]["ancho"]), int(meta[v]["alto"])) <= 720 else
                                            "1080p" if min(int(meta[v]["ancho"]), int(meta[v]["alto"])) <= 1080 else "mas de 1080p"
                                            for v in nuevos)),
        "estimacion_etapas_1_a_4_h": {"por_resolucion": round(proceso(nuevos), 2), "ritmo_global_corrida_v3": round(ritmo_global * horas(nuevos), 2),
                                      "ritmo_global_s_por_s": round(ritmo_global, 3), "horas_video_corrida_v3": round(horas(corrida), 2)},
        "estimacion_tiras_cota_h": round(a.ritmo_preanotar * horas(elegidos_f), 2),
        "comprobaciones": {"grupos_en_dos_conjuntos": len(cruzados), "con_grupo_de_validacion_calibracion_prueba": len(fuga_eval),
                           "prueba_nueva_con_origen_ya_usado": len(fuga_prueba), "familias_en_dos_conjuntos": len(fam_cruzadas)},
        "parametros": vars(a)}
    with open(os.path.join(a.salida, "resumen_fase1.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=1, ensure_ascii=False)
    for k in ("no_etiquetados", "motivos_exclusion", "union_por_nombre", "prioridades_elegibles_fuego", "prioridades_elegidos_fuego",
              "nivel_reglas_elegidos_fuego", "reparto", "grupos", "reparto_prioridad_prueba", "horas_video", "resolucion_elegidos",
              "estimacion_etapas_1_a_4_h", "estimacion_tiras_cota_h", "comprobaciones"):
        print(f"{k}: {resumen[k]}")
    print(f"sin fuego: elegidos {len(elegidos_s)} de {len(sin)} en {resumen['sin_fuego_grupos_elegidos']} grupos | aptos para prueba nueva "
          f"{resumen['sin_fuego_aptos_prueba_nueva']} | de origenes de la prueba actual (alternativa) {len(alternativa)}")
    print(f"fuego elegidos de menos de 5 s: {resumen['elegidos_fuego_menos_de_5s']} | familias repetidas: "
          f"{resumen['elegidos_fuego_familias_repetidas']}")
    print(f"salida en {a.salida}")


if __name__ == "__main__":
    main()
