import os
import sys
import csv
import json
import argparse
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

from particion import CAMPOS_PARTICION, CAMPOS_METAS, tipo_de, nivel_max_de, fila_meta, normalizar, leer_csv

CONJUNTOS = ["entrenamiento", "validacion", "calibracion", "prueba", "prueba_nueva"]
FUERA = ("fuera", "excluido")
FUGA = {"misma_escena", "mismo_evento", "misma_sesion", "dudoso"}
CAMPOS_EXTRA = ["origen_datos", "prueba_limpia", "grupo_escena", "carpeta_descriptores"]
DESC_ACTUAL = os.path.join("runs_fuego", "descriptores_v3")
DESC_NUEVO = os.path.join("datos_ampliacion", "descriptores_v3")


def escribir_csv(ruta, campos, filas):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


class Uniones:
    def __init__(self):
        self.padre = {}

    def raiz(self, x):
        self.padre.setdefault(x, x)
        while self.padre[x] != x:
            self.padre[x] = self.padre[self.padre[x]]
            x = self.padre[x]
        return x

    def unir(self, x, y):
        rx, ry = self.raiz(x), self.raiz(y)
        if rx != ry:
            self.padre[rx] = ry


def familia(nombre):
    from herramientas.ampliacion.fase1 import familia as fam, GENERICOS
    f = "video (n)" if nombre.lower().startswith("video (") else fam(nombre)
    return None if f in GENERICOS else f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corregida", default=os.path.join("datos_ampliacion", "fase2", "particion_corregida.csv"))
    p.add_argument("--metas", default=os.path.join("resultados", "particion", "metas.csv"))
    p.add_argument("--reparto", default=os.path.join("datos_ampliacion", "fase2", "reparto.csv"))
    p.add_argument("--ia_ampliacion", default=os.path.join("datos_ampliacion", "etiquetas_ia_ampliacion.csv"))
    p.add_argument("--ia_reetiquetado", default=os.path.join("datos_ampliacion", "reetiquetado", "etiquetas_ia_reetiquetado.csv"))
    p.add_argument("--prueba_excluidos", default=os.path.join("resultados", "fuga", "prueba_excluidos.csv"))
    p.add_argument("--revisiones", nargs="+", default=[os.path.join("datos_ampliacion", "fase2", "revision_particion_actual.csv"),
                                                       os.path.join("datos_ampliacion", "fase2", "revision_visual.csv")])
    p.add_argument("--metadatos", default="metadatos_videos.csv")
    p.add_argument("--salida", default=os.path.join("resultados", "v2", "particion"))
    p.add_argument("--fuera_recalibracion", nargs="*", default=["1686569285.mp4"])
    p.add_argument("--se_queda", nargs="*", default=["700_F_303452063_DBcVYNLVswXUhWRri46wUIq1tKnt1lG5_ST.mp4",
                                                     "700_F_303452720_g6OKyDpIzVME6cABMY6Fk8YQMps4uhAQ_ST.mp4"])
    p.add_argument("--fecha_decision", default="2026-12-05")
    a = p.parse_args()

    meta = {r["archivo"]: r for r in leer_csv(a.metadatos)}
    corregida = {r["archivo"]: r for r in leer_csv(a.corregida)}
    reparto = {r["archivo"]: r for r in leer_csv(a.reparto)}
    amp = {r["archivo"]: r for r in leer_csv(a.ia_ampliacion)}
    reet = {r["archivo"]: r for r in leer_csv(a.ia_reetiquetado)}
    metas_v1 = leer_csv(a.metas)
    excl_prueba = {r["archivo"] for r in leer_csv(a.prueba_excluidos)}
    if set(corregida) & set(reparto):
        raise SystemExit("hay videos nuevos que ya estan en la particion actual")
    faltan = [v for v, r in reparto.items() if r["clase"] == "fuego" and v not in amp]
    if faltan:
        raise SystemExit(f"videos nuevos con fuego sin etiqueta: {len(faltan)}")

    filas = {}
    for v, r in corregida.items():
        f = {k: r[k] for k in CAMPOS_PARTICION}
        f["conjunto"] = r["conjunto_corregido"]
        if r["conjunto_corregido"] == "excluido":
            f["motivo"] = "fuga: " + r["motivo_correccion"]
        if v in reet and r["conjunto"] != "prueba":
            t = "descartado" if reet[v]["descartar"] == "1" else tipo_de(reet[v])
            f.update(tipo=t, nivel_max=nivel_max_de(t) if t != "descartado" else "descartado", version_ia="ia_v2_reetiquetado")
            if t == "descartado" and f["conjunto"] in CONJUNTOS:
                f["conjunto"], f["motivo"] = "fuera", "descartado por la ia (reetiquetado)"
        f["calibra_umbral"] = "si" if f["conjunto"] == "calibracion" and f["nivel_max"] in ("sin_fuego", "controlado") else "no"
        f["origen_datos"] = "actual"
        f["prueba_limpia"] = ("no" if v in excl_prueba else "si") if f["conjunto"] == "prueba" else ""
        f["carpeta_descriptores"] = DESC_ACTUAL.replace("\\", "/")
        filas[v] = f
    for v, r in reparto.items():
        clase = r["clase"]
        if clase == "fuego":
            t = "descartado" if amp[v]["descartar"] == "1" else tipo_de(amp[v])
        else:
            t = "sin_fuego"
        conjunto, motivo = r["conjunto"], "ampliacion: " + r["motivo"]
        if t == "descartado":
            conjunto, motivo = "fuera", "descartado por la ia (ampliacion)"
        filas[v] = {"archivo": v, "clase": clase, "grupo": r["grupo"], "conjunto": conjunto, "lista_prueba": "", "tipo": t,
                    "nivel_max": "descartado" if t == "descartado" else nivel_max_de(t), "version_ia": "ia_v2_ampliacion" if clase == "fuego" else "",
                    "calibra_umbral": "no", "duracion_s": meta[v]["duracion_s"], "motivo": motivo, "origen_datos": "ampliacion",
                    "prueba_limpia": "", "carpeta_descriptores": DESC_NUEVO.replace("\\", "/")}

    u = Uniones()
    for v, f in filas.items():
        u.raiz(v)
        u.unir(v, "grupo|" + f["grupo"])
        u.unir(v, "origen|" + f["clase"] + "|" + normalizar(meta[v]["origen"]))
    pares = []
    veredictos = defaultdict(set)
    for ruta in a.revisiones:
        for r in leer_csv(ruta):
            veredictos[frozenset((r["archivo_a"], r["archivo_b"]))].add(r["veredicto"])
            if r["veredicto"] in FUGA:
                u.unir(r["archivo_a"], r["archivo_b"])
                pares.append((r["archivo_a"], r["archivo_b"], r["veredicto"], os.path.basename(ruta)))
    comp = defaultdict(list)
    for v in filas:
        comp[u.raiz(v)].append(v)
    ids = {}
    for n, raiz in enumerate(sorted(comp, key=lambda r: min(comp[r])), 1):
        for v in comp[raiz]:
            ids[v] = n
            filas[v]["grupo_escena"] = n

    def etiqueta(v):
        f = filas[v]
        if f["conjunto"] == "prueba":
            return "prueba" if f["prueba_limpia"] == "si" else "prueba_no_limpia"
        return f["conjunto"]

    def conjuntos_de(vs, quitar=FUERA):
        return sorted({etiqueta(v) for v in vs if filas[v]["conjunto"] not in quitar})

    nuevos_fuga = []
    for vs in comp.values():
        cs = set(conjuntos_de(vs))
        if "entrenamiento" in cs and len(cs) > 1:
            nuevos_fuga += [v for v in vs if filas[v]["conjunto"] == "entrenamiento"]
    for v in nuevos_fuga:
        otros = [c for c in conjuntos_de(comp[u.raiz(v)]) if c != "entrenamiento"]
        filas[v]["conjunto"], filas[v]["motivo"] = "excluido", "fuga (paso 3): mismo grupo de escena que " + " y ".join(otros)

    cruces = Counter()
    detalle_cruces = defaultdict(list)
    for raiz, vs in comp.items():
        cs = conjuntos_de(vs)
        if len(cs) > 1:
            cruces[" / ".join(cs)] += 1
            detalle_cruces[" / ".join(cs)].append(ids[vs[0]])
    detalle, entre_pruebas = [], Counter()
    for raiz, vs in sorted(comp.items(), key=lambda x: ids[x[1][0]]):
        cs = conjuntos_de(vs)
        if len(cs) < 2:
            continue
        if cs == ["prueba", "prueba_nueva"]:
            entre_pruebas.update(f"{etiqueta(v)} {filas[v]['clase']}" for v in vs if filas[v]["conjunto"] not in FUERA)
            continue
        miembros = set(vs)
        enlaces = sorted({f"{x} - {y}: {ver}" + ("" if x in filas and y in filas else " (uno de los dos ya no esta en ningun conjunto)")
                          for x, y, ver, _ in pares if x in miembros or y in miembros})
        detalle.append({"grupo": ids[vs[0]], "conjuntos": " / ".join(cs),
                        "videos": [f"{v} ({etiqueta(v)})" for v in sorted(vs) if filas[v]["conjunto"] not in FUERA],
                        "enlaces": enlaces})
    cruces_fam = Counter()
    por_fam = defaultdict(set)
    for v, f in filas.items():
        fa = familia(v)
        if fa and f["conjunto"] not in FUERA:
            por_fam[fa].add(etiqueta(v))
    for fa, cs in por_fam.items():
        if len(cs) > 1:
            cruces_fam[" / ".join(sorted(cs))] += 1

    hechos = {}
    for carpeta in (DESC_ACTUAL, DESC_NUEVO):
        for r in leer_csv(os.path.join(carpeta, "procesados.csv")):
            hechos.setdefault(r["archivo"], carpeta)
    sin_desc = [v for v, f in filas.items() if f["conjunto"] in CONJUNTOS and hechos.get(v) != f["carpeta_descriptores"].replace("/", os.sep)]

    orden = sorted(filas, key=lambda v: (CONJUNTOS.index(filas[v]["conjunto"]) if filas[v]["conjunto"] in CONJUNTOS else 9,
                                         filas[v]["conjunto"], filas[v]["clase"], v))
    escribir_csv(os.path.join(a.salida, "particion.csv"), CAMPOS_PARTICION + CAMPOS_EXTRA, [filas[v] for v in orden])

    metas = []
    viejas = defaultdict(list)
    for m in metas_v1:
        viejas[m["archivo"]].append(m)
    for v in orden:
        f = filas[v]
        if f["conjunto"] not in CONJUNTOS:
            continue
        dur = float(meta[v]["duracion_s"])
        if f["origen_datos"] == "actual":
            for m in viejas[v]:
                if m["conjunto"] != f["conjunto"]:
                    raise SystemExit(f"conjunto distinto en metas para {v}")
                if m["fuente"] == "ia" and m["version"] == "ia_v1" and v in reet:
                    metas.append(fila_meta(v, f["conjunto"], f["clase"], "ia", "ia_v2_reetiquetado", "cambios", reet[v], dur))
                else:
                    metas.append({k: m[k] for k in CAMPOS_METAS})
            if not viejas[v]:
                raise SystemExit(f"sin metas previas: {v}")
        elif f["clase"] == "sin_fuego":
            vacio = {"nivel_inicial": "sin_fuego", "t_incipiente": "", "t_incontrolado": "", "t_inicio_util": "", "t_fin_util": "", "descartar": "0"}
            metas.append(fila_meta(v, f["conjunto"], f["clase"], "dataset", "detectiumfire", "clase", vacio, dur))
        else:
            metas.append(fila_meta(v, f["conjunto"], f["clase"], "ia", "ia_v2_ampliacion", "cambios", amp[v], dur))
    escribir_csv(os.path.join(a.salida, "metas.csv"), CAMPOS_METAS, metas)

    prueba_vieja = [m for m in metas_v1 if m["conjunto"] == "prueba"]
    prueba_nueva_metas = [m for m in metas if m["conjunto"] == "prueba"]
    prueba_igual = prueba_vieja == prueba_nueva_metas

    en = lambda c: [v for v in filas if filas[v]["conjunto"] == c]
    tabla = []
    for c in CONJUNTOS:
        vs = en(c)
        tabla.append({"conjunto": c, "videos": len(vs), "fuego": sum(filas[v]["clase"] == "fuego" for v in vs),
                      "sin_fuego": sum(filas[v]["clase"] == "sin_fuego" for v in vs),
                      "actuales": sum(filas[v]["origen_datos"] == "actual" for v in vs),
                      "nuevos": sum(filas[v]["origen_datos"] == "ampliacion" for v in vs),
                      "grupos": len({ids[v] for v in vs}), "horas": sum(float(meta[v]["duracion_s"]) for v in vs) / 3600,
                      "calibra_umbral": sum(filas[v]["calibra_umbral"] == "si" for v in vs),
                      "limpios": sum(filas[v]["prueba_limpia"] == "si" for v in vs) if c == "prueba" else None})
    tipos = ["sin_fuego", "controlado", "incipiente", "incontrolado", "controlado_a_incipiente", "controlado_a_incontrolado",
             "incipiente_a_incontrolado", "descartado"]
    por_tipo = {c: Counter(filas[v]["tipo"] for v in en(c)) for c in CONJUNTOS + ["excluido", "fuera"]}
    fuga_paso2 = [v for v, f in filas.items() if f["motivo"].startswith("fuga: ")]
    motivos_fuga = Counter(filas[v]["motivo"][len("fuga: "):] for v in fuga_paso2)
    cambios_reet = [(v, corregida[v]["tipo"], filas[v]["tipo"], filas[v]["conjunto"]) for v in reet if corregida[v]["tipo"] != filas[v]["tipo"]]

    recal = []
    for v in a.fuera_recalibracion:
        f = filas.get(v)
        if not f or f["conjunto"] != "calibracion" or f["calibra_umbral"] != "si":
            raise SystemExit(f"{v} no cuenta para el umbral en calibracion")
        otros = [w for w in sorted(comp[u.raiz(v)]) if w != v and filas[w]["conjunto"] not in FUERA]
        recal.append({"archivo": v, "grupo_escena": ids[v], "con": [f"{w} ({etiqueta(w)})" for w in otros],
                      "veredictos": sorted({x for w in otros for x in veredictos[frozenset((v, w))]})})
    umbral_actual = sum(f["conjunto"] == "calibracion" and f["calibra_umbral"] == "si" for f in filas.values())
    queda = None
    if a.se_queda:
        gs = {ids[v] for v in a.se_queda}
        if len(gs) != 1:
            raise SystemExit("los videos de --se_queda no forman un solo grupo de escena")
        miembros = set(a.se_queda)
        vecinos = defaultdict(set)
        for x, y, ver, _ in pares:
            for p1, p2 in ((x, y), (y, x)):
                if p2 in miembros and p1 not in filas:
                    vecinos[p1].add((p2, ver))
        puentes = sorted(f"{w} ({', '.join(sorted({ver for _, ver in s}))} con los {len(miembros)})" for w, s in vecinos.items()
                         if {m for m, _ in s} == miembros)
        directos = sorted({x for i, v in enumerate(a.se_queda) for w in a.se_queda[i + 1:] for x in veredictos[frozenset((v, w))]})
        queda = {"grupo_escena": gs.pop(), "videos": [f"{v} ({etiqueta(v)})" for v in a.se_queda],
                 "veredicto_directo": directos or ["sin veredicto directo"], "puentes": puentes}
    decisiones = {"fecha": a.fecha_decision, "fuera_de_recalibracion_paso5": recal, "videos_umbral_particion": umbral_actual,
                  "videos_umbral_paso5": umbral_actual - len(recal), "grupo_que_se_queda": queda}

    res = {"tabla": tabla, "por_tipo": {c: dict(x) for c, x in por_tipo.items()}, "salen_por_fuga_fase2": len(fuga_paso2),
           "salen_por_fuga_paso3": len(nuevos_fuga), "videos_paso3": sorted(nuevos_fuga), "motivos_fuga": dict(motivos_fuga),
           "grupos_escena": len(comp), "pares_de_fuga": len(pares), "cruces": dict(cruces),
           "cruces_grupos": {k: sorted(x) for k, x in detalle_cruces.items()}, "detalle_cruces": detalle,
           "entre_pruebas": dict(entre_pruebas), "cruces_familia": dict(cruces_fam),
           "sin_descriptores": sin_desc, "metas_prueba_igual": prueba_igual, "filas_metas": len(metas),
           "metas_por_fuente": dict(Counter(m["fuente"] + " " + m["version"] for m in metas)),
           "cambios_tipo_reetiquetado": cambios_reet, "decisiones": decisiones}
    with open(os.path.join(a.salida, "resumen.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    informe(a.salida, res, tipos, filas, comp, ids, conjuntos_de)
    print(f"particion v2: {sum(t['videos'] for t in tabla)} videos en conjuntos | salen por fuga: {len(fuga_paso2)} (fase 2) + {len(nuevos_fuga)} (paso 3)")
    print(f"grupos de escena: {len(comp)} | cruces: {dict(cruces) or 'ninguno'} | familias cruzadas: {dict(cruces_fam) or 'ninguna'}")
    print(f"sin descriptores: {len(sin_desc)} | metas de la prueba anterior iguales: {'si' if prueba_igual else 'no'} | filas de metas: {len(metas)}")
    print(f"umbral del paso 5: {decisiones['videos_umbral_paso5']} de {umbral_actual} (fuera: {', '.join(a.fuera_recalibracion) or 'ninguno'})")
    print(f"salida en {a.salida}")


def informe(salida, res, tipos, filas, comp, ids, conjuntos_de):
    L = ["# fase 3, paso 3: particion nueva", "",
         "generado por `python resultados/v2/particion_v2.py`. no se entreno nada; la prueba anterior y la prueba nueva no se usaron para decidir.", "",
         "## conjuntos", "",
         "| conjunto | videos | con fuego | sin fuego | de la particion actual | nuevos | grupos de escena | horas | cuentan para el umbral conformal |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t in res["tabla"]:
        L.append(f"| {t['conjunto']} | {t['videos']} | {t['fuego']} | {t['sin_fuego']} | {t['actuales']} | {t['nuevos']} | {t['grupos']} | "
                 f"{t['horas']:.2f} | {t['calibra_umbral'] if t['conjunto'] == 'calibracion' else '-'} |")
    pr = next(t for t in res["tabla"] if t["conjunto"] == "prueba")
    dec = res["decisiones"]
    L += ["", f"prueba anterior limpia (sin los {pr['videos'] - pr['limpios']} de `resultados/fuga/prueba_excluidos.csv`): {pr['limpios']} videos.", "",
          f"umbral conformal en el paso 5: {dec['videos_umbral_paso5']} videos de calibracion (los {dec['videos_umbral_particion']} de la tabla menos "
          f"{len(dec['fuera_de_recalibracion_paso5'])}; ver decisiones al final).", "",
          "## tipo de video por conjunto (segun la ia)", "",
          "| tipo | " + " | ".join(CONJUNTOS) + " | excluido | fuera |", "|---|" + "---|" * (len(CONJUNTOS) + 2)]
    for t in tipos:
        L.append(f"| {t} | " + " | ".join(str(res["por_tipo"][c].get(t, 0)) for c in CONJUNTOS + ["excluido", "fuera"]) + " |")
    L += ["", "## salida del entrenamiento por fuga", "",
          f"- por los grupos de fuga de la fase 2 (`particion_corregida.csv`): {res['salen_por_fuga_fase2']} videos.",
          f"- por grupos nuevos al juntar con los videos nuevos (paso 3): {res['salen_por_fuga_paso3']} videos.", "",
          "| motivo | videos |", "|---|---|"]
    L += [f"| {k} | {n} |" for k, n in sorted(res["motivos_fuga"].items(), key=lambda x: -x[1])]
    L += ["", "## comprobacion de grupos de escena o evento", "",
          f"- grupos de escena: {res['grupos_escena']}, armados con el grupo de origen de cada video, su origen en `metadatos_videos.csv` y los "
          f"{res['pares_de_fuga']} pares con veredicto misma_escena, mismo_evento, misma_sesion o dudoso de `revision_particion_actual.csv` y "
          "`revision_visual.csv` (union transitiva; los videos excluidos o fuera tambien unen grupos).",
          "- la prueba anterior se cuenta en dos partes: `prueba` (limpia) y `prueba_no_limpia` (los excluidos de la prueba limpia).", ""]
    if res["cruces"]:
        L += ["| conjuntos del grupo | grupos | ids de grupo |", "|---|---|---|"]
        L += [f"| {k} | {n} | {', '.join(map(str, res['cruces_grupos'][k]))} |" for k, n in sorted(res["cruces"].items())]
    else:
        L.append("ningun grupo queda en dos conjuntos.")
    if res["entre_pruebas"]:
        L += ["", "videos de los grupos entre la prueba anterior y la prueba nueva: " +
              ", ".join(f"{k} {n}" for k, n in sorted(res["entre_pruebas"].items())) + "."]
    for d in res["detalle_cruces"]:
        L += ["", f"grupo {d['grupo']} ({d['conjuntos']}):", ""] + [f"- {x}" for x in d["videos"]]
        L += [f"- enlace: {x}" for x in d["enlaces"]]
    L += ["", f"- familias de nombre en dos conjuntos: {res['cruces_familia'] or 'ninguna'}.",
          f"- videos en conjuntos sin descriptores: {len(res['sin_descriptores'])}.",
          f"- metas de la prueba anterior identicas a `resultados/particion/metas.csv`: {'si' if res['metas_prueba_igual'] else 'no'}.",
          f"- filas de metas: {res['filas_metas']} ({', '.join(f'{k}: {n}' for k, n in res['metas_por_fuente'].items())}).", ""]
    if res["cambios_tipo_reetiquetado"]:
        L += ["## cambios de tipo por el reetiquetado v2", "", "| video | tipo v1 | tipo v2 | conjunto |", "|---|---|---|---|"]
        L += [f"| {v} | {a} | {b} | {c} |" for v, a, b, c in res["cambios_tipo_reetiquetado"]]
        L.append("")
    L += [f"## decisiones del usuario ({dec['fecha']})", ""]
    for r in dec["fuera_de_recalibracion_paso5"]:
        L.append(f"- `{r['archivo']}` sigue en calibracion (`particion.csv` y `metas.csv` no cambian), pero **no se usa para recalibrar el umbral "
                 f"de alerta en el paso 5**: el paso 5 entrena con entrenamiento + validacion y este video comparte el grupo de escena "
                 f"{r['grupo_escena']} ({', '.join(r['veredictos'])}) con " + ", ".join(f"`{x}`" for x in r["con"]) + ".")
    L.append(f"- videos para el umbral conformal en el paso 5: {dec['videos_umbral_paso5']} (de {dec['videos_umbral_particion']}). "
             "en el paso 4 no cambia nada, porque ahi solo se usa validacion.")
    q = dec["grupo_que_se_queda"]
    if q:
        L.append(f"- el grupo {q['grupo_escena']} se deja como esta: " + " y ".join(f"`{x}`" for x in q["videos"]) +
                 f". veredicto directo entre los dos: {', '.join(q['veredicto_directo'])} (escenas distintas)" +
                 (f"; solo se unen a traves de {', '.join(f'`{x}`' for x in q['puentes'])}, que ya no esta en ningun conjunto." if q["puentes"] else "."))
    L.append("")
    with open(os.path.join(salida, "resumen.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
