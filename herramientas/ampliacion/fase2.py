import os
import re
import csv
import sys
import json
import glob
import random
import shutil
import difflib
import hashlib
import argparse
from types import SimpleNamespace
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import numpy as np
import cv2
import etiquetar_ia_v2 as ev2
import casi_duplicados as cd
import hojas_casi_duplicados as hc

DA = "datos_ampliacion"
F1 = DA + "/fase1"
F2 = DA + "/fase2"
TIRAS = DA + "/tiras_v2"
LOTES = DA + "/lotes_v2"
CRUDO = DA + "/ia_crudo_v2"
PROMPTS = DA + "/prompts"
REPARTO = os.path.join(F2, "reparto.csv")
CAMBIOS = os.path.join(F2, "cambios.csv")
VIDEOS_FUEGO = os.path.join("real_video", "real_video", "fire")
CAMPOS_REPARTO = ["archivo", "clase", "grupo", "familia", "conjunto", "prioridad", "prioridad_texto", "duracion_s", "motivo"]
CAMPOS_CAMBIOS = ["sale", "entra", "conjunto", "prioridad_sale", "prioridad_entra", "tipo", "motivo"]
SR = "sin registro"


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


def particion():
    return {r["archivo"]: r for r in leer_csv(os.path.join("resultados", "particion", "particion.csv"))}


def comprobar(reparto):
    part = particion()
    grupos_viejos = defaultdict(set)
    for r in part.values():
        grupos_viejos[r["grupo"]].add(r["conjunto"])
    nuevos = defaultdict(set)
    familias = defaultdict(set)
    for r in reparto:
        nuevos[r["grupo"]].add(r["conjunto"])
        if r["familia"] != "videoplayback":
            familias[r["familia"]].add(r["conjunto"])
    errores = []
    errores += [f"grupo en dos conjuntos nuevos: {g}" for g, c in nuevos.items() if len(c) > 1]
    errores += [f"familia en dos conjuntos nuevos: {f}" for f, c in familias.items() if len(c) > 1]
    for r in reparto:
        viejos = grupos_viejos.get(r["grupo"], set())
        if r["conjunto"] == "entrenamiento" and viejos & {"validacion", "calibracion", "prueba"}:
            errores.append(f"entrenamiento con grupo de evaluacion: {r['archivo']}")
        if r["conjunto"] == "prueba_nueva" and r["clase"] == "fuego" and viejos:
            errores.append(f"prueba nueva de fuego con grupo ya usado: {r['archivo']}")
        if r["conjunto"] == "prueba_nueva" and r["clase"] == "sin_fuego" and viejos != {"prueba"}:
            errores.append(f"prueba nueva sin fuego fuera de los origenes de la prueba actual: {r['archivo']}")
    return errores


def modo_reparto(a):
    if os.path.exists(REPARTO) and not a.forzar:
        raise SystemExit(f"ya existe {REPARTO}; usa --forzar para rehacerlo (se pierden los cambios por casi duplicados)")
    rng = random.Random(a.semilla)
    fuego = leer_csv(os.path.join(F1, "elegidos_fuego.csv"))
    sin = leer_csv(os.path.join(F1, "elegidos_sin_fuego.csv"))
    alternativa = leer_csv(os.path.join(F1, "sin_fuego_de_origenes_de_prueba.csv"))
    reparto = []
    for r in fuego:
        reparto.append(dict(r, conjunto=r["conjunto_propuesto"], motivo="fase 1"))
    for r in sin:
        reparto.append(dict(r, conjunto="entrenamiento", motivo="decision a + c: los 170 sin fuego a entrenamiento"))
    elegidos = []
    for largos in (True, False):
        por_grupo = defaultdict(list)
        for r in sorted(alternativa, key=lambda r: r["archivo"]):
            if (float(r["duracion_s"]) >= a.dur_min) == largos:
                por_grupo[r["grupo"]].append(r)
        for g in sorted(por_grupo):
            rng.shuffle(por_grupo[g])
        grupos = sorted(por_grupo)
        rng.shuffle(grupos)
        ronda = 0
        while len(elegidos) < a.n_prueba_sin_fuego and any(len(por_grupo[g]) > ronda for g in grupos):
            for g in grupos:
                if len(por_grupo[g]) > ronda and len(elegidos) < a.n_prueba_sin_fuego:
                    elegidos.append(por_grupo[g][ronda])
            ronda += 1
    for r in elegidos:
        reparto.append(dict(r, conjunto="prueba_nueva", motivo="decision a: origen de la prueba actual"))
    errores = comprobar(reparto)
    if errores:
        raise SystemExit("fallo de la comprobacion: " + " | ".join(errores[:5]))
    escribir_csv(REPARTO, CAMPOS_REPARTO, reparto)
    c = Counter((r["conjunto"], r["clase"]) for r in reparto)
    print(f"reparto: {dict(c)} | grupos sin fuego de la prueba nueva: {len({r['grupo'] for r in elegidos})} | "
          f"de al menos {a.dur_min:g} s: {sum(float(r['duracion_s']) >= a.dur_min for r in elegidos)}")
    print(f"salida en {REPARTO}")


def fuego_reparto():
    return [r for r in leer_csv(REPARTO) if r["clase"] == "fuego"]


def modo_tiras(a):
    ruta_t = os.path.join(TIRAS, "tiempos.csv")
    lista = [r["archivo"] for r in fuego_reparto()] + list(a.archivos)
    os.makedirs(TIRAS, exist_ok=True)
    if not os.path.exists(ruta_t) and any(os.path.exists(os.path.join(TIRAS, os.path.splitext(v)[0] + "_a.jpg")) for v in lista):
        raise SystemExit("hay tiras pero no esta tiempos.csv (quizas esta fuera del proyecto); vuelve a ponerlo antes de seguir")
    rutas = ev2.buscar_rutas(VIDEOS_FUEGO)
    hechos = set(ev2.leer_archivos(ruta_t)) if os.path.exists(ruta_t) else set()
    nuevo = not os.path.exists(ruta_t)
    faltan = [v for v in dict.fromkeys(lista) if v not in hechos]
    print(f"videos {len(set(lista))} | ya con tira {len(set(lista) & hechos)} | por hacer {len(faltan)}", flush=True)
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
            if i % 20 == 0:
                print(f"tiras: {i} de {len(faltan)}", flush=True)
    print(f"tiras en {TIRAS}")


def modo_casi(a):
    part = particion()
    usados = sorted(v for v, r in part.items() if r["clase"] == "fuego")
    reparto = fuego_reparto()
    conj_nuevo = {r["archivo"]: r["conjunto"] for r in reparto}
    nuevos = sorted(conj_nuevo)
    duracion = {r["archivo"]: r["duracion_s"] for r in leer_csv("metadatos_videos.csv")}
    h_usados = {v: cd.huellas_video(v, ["tiras", "tiras_v2"], a.desv_min) for v in usados}
    h_nuevos = {v: cd.huellas_video(v, [TIRAS], a.desv_min) for v in nuevos}
    sin_n = [v for v in nuevos if len(h_nuevos[v]) == 0]
    sin_u = [v for v in usados if len(h_usados[v]) == 0]
    pares = []

    def comparar(va, ha, vb, hb, conj_b, origen_b):
        d = (ha[:, None, :] != hb[None, :, :]).sum(2)
        na, nb = int((d.min(1) <= a.distancia).sum()), int((d.min(0) <= a.distancia).sum())
        if min(na, nb) >= a.min_iguales:
            ca = conj_nuevo[va]
            importa = ca == "prueba_nueva" or conj_b in ("validacion", "calibracion", "prueba", "fuera", "prueba_nueva")
            pares.append({"archivo_a": va, "conjunto_a": ca, "archivo_b": vb, "conjunto_b": conj_b, "origen_b": origen_b,
                          "fotos_iguales_a": na, "fotos_iguales_b": nb, "fotos_a": len(ha), "fotos_b": len(hb), "distancia_min": int(d.min()),
                          "duracion_a_s": duracion.get(va, ""), "duracion_b_s": duracion.get(vb, ""), "importa": "si" if importa else "no"})

    for i, va in enumerate(nuevos):
        ha = h_nuevos[va]
        if not len(ha):
            continue
        for vb in usados:
            if len(h_usados[vb]):
                comparar(va, ha, vb, h_usados[vb], part[vb]["conjunto"], "particion actual")
        for vb in nuevos[i + 1:]:
            if len(h_nuevos[vb]):
                if conj_nuevo[va] != "prueba_nueva" and conj_nuevo[vb] == "prueba_nueva":
                    comparar(vb, h_nuevos[vb], va, ha, conj_nuevo[va], "ampliacion")
                else:
                    comparar(va, ha, vb, h_nuevos[vb], conj_nuevo[vb], "ampliacion")
    pares.sort(key=lambda r: (r["importa"] != "si", -min(r["fotos_iguales_a"] / r["fotos_a"], r["fotos_iguales_b"] / r["fotos_b"])))
    campos = ["archivo_a", "conjunto_a", "archivo_b", "conjunto_b", "origen_b", "fotos_iguales_a", "fotos_iguales_b", "fotos_a", "fotos_b",
              "distancia_min", "duracion_a_s", "duracion_b_s", "importa"]
    salida = os.path.join(F2, a.nombre_casi + ".csv")
    escribir_csv(salida, campos, pares)
    carpeta = os.path.join(F2, a.nombre_casi + "_hojas")
    os.makedirs(carpeta, exist_ok=True)
    indice = []
    for n, r in enumerate(pares, 1):
        if r["importa"] != "si" and not a.todas_las_hojas:
            continue
        fa = hc.fotos_video(r["archivo_a"], [TIRAS])
        fb = hc.fotos_video(r["archivo_b"], [TIRAS] if r["origen_b"] == "ampliacion" else ["tiras", "tiras_v2"])
        cab = np.full((30, a.hoja_fotos * a.hoja_ancho, 3), 20, np.uint8)
        texto = (f"par {n} | {r['conjunto_a']} / {r['conjunto_b']} ({r['origen_b']}) | parecidas {r['fotos_iguales_a']} de {r['fotos_a']} y "
                 f"{r['fotos_iguales_b']} de {r['fotos_b']} | distancia {r['distancia_min']}")
        cv2.putText(cab, texto, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        img = np.vstack([cab, hc.fila(r["archivo_a"], r["duracion_a_s"], fa, a.hoja_fotos, a.hoja_ancho, a.hoja_alto),
                         hc.fila(r["archivo_b"], r["duracion_b_s"], fb, a.hoja_fotos, a.hoja_ancho, a.hoja_alto)])
        nombre = f"{n:03d}.jpg"
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(carpeta, nombre))
        indice.append({"n": n, "hoja": nombre, "archivo_a": r["archivo_a"], "archivo_b": r["archivo_b"], "importa": r["importa"]})
    escribir_csv(os.path.join(carpeta, "indice.csv"), ["n", "hoja", "archivo_a", "archivo_b", "importa"], indice)
    print(f"nuevos con huellas {len(nuevos) - len(sin_n)} de {len(nuevos)} | usados con huellas {len(usados) - len(sin_u)} de {len(usados)}")
    print(f"pares candidatos {len(pares)} | que importan {sum(r['importa'] == 'si' for r in pares)} | "
          f"por tipo: {dict(Counter((r['conjunto_a'], r['conjunto_b']) for r in pares))}")
    print(f"salida en {salida} y {carpeta}")


def clave_fase1(r, azar):
    if int(r["prioridad"]) <= 4:
        return (r["claridad"] == "dudosa", -float(r["incremento"] or 0), r["archivo"])
    return (azar.get(r["archivo"], 0), r["archivo"])


UMBRAL_ID = {"adobe": 100000, "pexels": 1000, "num10": 100000}
EVALUACION = {"validacion", "calibracion", "prueba", "fuera", "prueba_nueva"}


def clave_id(nombre):
    m = re.match(r"^(?:\d+_F_)(\d{6,})_", nombre)
    if m:
        return ("adobe", int(m.group(1)))
    m = re.match(r"^(\d{7,9})[-_]", nombre)
    if m:
        return ("pexels", int(m.group(1)))
    m = re.match(r"^(\d{9,10})\.mp4$", nombre)
    if m:
        return ("num10", int(m.group(1)))
    return None


def vecinos_id(nombre, usados):
    k = clave_id(nombre)
    if not k:
        return []
    salida = []
    for v, c in usados:
        kk = clave_id(v)
        if v != nombre and kk and kk[0] == k[0] and abs(kk[1] - k[1]) <= UMBRAL_ID[k[0]]:
            salida.append((abs(kk[1] - k[1]), v, c))
    return sorted(salida)


def usados_fuego(reparto):
    return [(v, r["conjunto"]) for v, r in particion().items() if r["clase"] == "fuego"] + \
           [(r["archivo"], r["conjunto"]) for r in reparto if r["clase"] == "fuego"]


def prohibido_por_id(nombre, conjunto, usados):
    malos = EVALUACION - {"prueba_nueva"} | {"entrenamiento"} if conjunto == "prueba_nueva" else EVALUACION
    return [x for x in vecinos_id(nombre, usados) if x[2] in malos]


def modo_ids(a):
    reparto = leer_csv(REPARTO)
    usados = usados_fuego(reparto)
    duracion = {r["archivo"]: r["duracion_s"] for r in leer_csv("metadatos_videos.csv")}
    pares = []
    for r in reparto:
        if r["clase"] != "fuego":
            continue
        for d, v, c in prohibido_por_id(r["archivo"], r["conjunto"], usados)[:a.vecinos]:
            origen = "ampliacion" if any(x["archivo"] == v for x in reparto) else "particion actual"
            pares.append({"tipo_id": clave_id(v)[0], "dif_id": d, "archivo_a": r["archivo"], "conjunto_a": r["conjunto"], "archivo_b": v,
                          "conjunto_b": c, "origen_b": origen})
    pares.sort(key=lambda p: (p["conjunto_a"] != "prueba_nueva", p["archivo_a"], p["dif_id"]))
    for i, p in enumerate(pares, 1):
        p["n"] = i
    salida = os.path.join(F2, a.nombre_ids + ".csv")
    escribir_csv(salida, ["n", "tipo_id", "dif_id", "archivo_a", "conjunto_a", "archivo_b", "conjunto_b", "origen_b"], pares)
    carpeta = os.path.join(F2, a.nombre_ids + "_hojas")
    os.makedirs(carpeta, exist_ok=True)
    for p in pares:
        fa = hc.fotos_video(p["archivo_a"], [TIRAS])
        fb = hc.fotos_video(p["archivo_b"], [TIRAS] if p["origen_b"] == "ampliacion" else ["tiras", "tiras_v2"])
        cab = np.full((30, a.hoja_fotos * a.hoja_ancho, 3), 20, np.uint8)
        texto = f"id {p['n']} | {p['conjunto_a']} / {p['conjunto_b']} ({p['origen_b']}) | {p['tipo_id']} dif {p['dif_id']}"
        cv2.putText(cab, texto, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        img = np.vstack([cab, hc.fila(p["archivo_a"], duracion.get(p["archivo_a"], ""), fa, a.hoja_fotos, a.hoja_ancho, a.hoja_alto),
                         hc.fila(p["archivo_b"], duracion.get(p["archivo_b"], ""), fb, a.hoja_fotos, a.hoja_ancho, a.hoja_alto)])
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(carpeta, f"{p['n']:03d}.jpg"))
    print(f"pares por id cercano {len(pares)} | videos nuevos implicados {len({p['archivo_a'] for p in pares})} | "
          f"por conjunto: {dict(Counter(p['conjunto_a'] for p in pares))}")
    print(f"salida en {salida} y {carpeta}")


def modo_cambiar(a):
    reparto = leer_csv(REPARTO)
    confirmados = leer_csv(a.confirmados)
    cambios = leer_csv(CAMBIOS) if os.path.exists(CAMBIOS) else []
    revision = leer_csv(os.path.join(F2, "revision_visual.csv")) if os.path.exists(os.path.join(F2, "revision_visual.csv")) else []
    dudosos = {r["archivo_a"] for r in revision if r["veredicto"] == "dudoso"}
    en_pares_huellas = set()
    for ruta in glob.glob(os.path.join(F2, "casi_duplicados*.csv")):
        for r in leer_csv(ruta):
            en_pares_huellas |= {r["archivo_a"], r["archivo_b"]}
    rechazados = {c["sale"] for c in cambios} | {r["archivo"] for r in confirmados}
    filas1 = {r["archivo"]: r for r in leer_csv(os.path.join(F1, "no_etiquetados.csv"))}
    for r in reparto:
        for k in ("apto_prueba_nueva", "claridad", "incremento"):
            r.setdefault(k, filas1.get(r["archivo"], {}).get(k, ""))
    rng = random.Random(a.semilla)
    pool = sorted(v for v, r in filas1.items() if r["clase"] == "fuego" and r["estado"] != "excluido")
    azar = {v: i for i, v in enumerate(rng.sample(pool, len(pool)))}
    salen = [c for c in confirmados if c["archivo"] in {r["archivo"] for r in reparto}]
    for c in confirmados:
        if c not in salen:
            print(f"no esta en el reparto: {c['archivo']}")
    por_nombre = {r["archivo"]: r for r in reparto}
    huecos = [(por_nombre[c["archivo"]]["conjunto"], por_nombre[c["archivo"]]["prioridad"], c["archivo"], c.get("motivo", "")) for c in salen]
    reparto = [r for r in reparto if r["archivo"] not in {c["archivo"] for c in salen}]

    def libres(prio, conj):
        usados = usados_fuego(reparto)
        grupos = {r["grupo"] for r in reparto}
        familias = {r["familia"] for r in reparto}
        nombres = {r["archivo"] for r in reparto}
        c = [f for v, f in filas1.items() if v in pool and f["prioridad"] == prio and v not in nombres and v not in rechazados
             and float(f["duracion_s"]) >= a.dur_min and f["grupo"] not in grupos and f["familia"] not in familias
             and (conj != "prueba_nueva" or f["apto_prueba_nueva"] == "si") and not prohibido_por_id(v, conj, usados)]
        return sorted(c, key=lambda f: clave_fase1(f, azar))

    def movibles(prio):
        usados = usados_fuego(reparto)
        c = [r for r in reparto if r["conjunto"] == "entrenamiento" and r["clase"] == "fuego" and r["prioridad"] == prio
             and r["apto_prueba_nueva"] == "si" and r["archivo"] not in dudosos and r["archivo"] not in en_pares_huellas
             and not prohibido_por_id(r["archivo"], "prueba_nueva", usados) and r["motivo"] == "fase 1"]
        c.sort(key=lambda r: r["archivo"])
        rng_m.shuffle(c)
        return c

    rng_m = random.Random(a.semilla)
    nuevos_cambios = []
    huecos_ent = []
    for conj, prio, sale, motivo in sorted(huecos, key=lambda h: (h[0] != "prueba_nueva", h[1], h[2])):
        if conj != "prueba_nueva":
            huecos_ent.append((prio, sale, motivo, "reemplazo"))
            continue
        c = libres(prio, conj)
        if c:
            e = c[0]
            reparto.append(dict(e, conjunto=conj, motivo=f"reemplaza a {sale}"))
            nuevos_cambios.append({"sale": sale, "entra": e["archivo"], "conjunto": conj, "prioridad_sale": prio, "prioridad_entra": prio,
                                   "tipo": "reemplazo con un video libre", "motivo": motivo})
            continue
        m = movibles(prio)
        if not m:
            print(f"sin reemplazo para la prueba nueva: prioridad {prio}, {sale}")
            continue
        e = m[0]
        e["conjunto"], e["motivo"] = conj, f"pasa de entrenamiento a la prueba nueva por {sale}"
        nuevos_cambios.append({"sale": sale, "entra": e["archivo"], "conjunto": conj, "prioridad_sale": prio, "prioridad_entra": prio,
                               "tipo": "pasa de entrenamiento a la prueba nueva", "motivo": motivo})
        huecos_ent.append((prio, e["archivo"], "pasa a la prueba nueva", "hueco por paso a la prueba"))
    for prio, sale, motivo, origen in huecos_ent:
        elegido = None
        for p in [str(x) for x in range(int(prio), 6)]:
            c = libres(p, "entrenamiento")
            if c:
                elegido = (p, c[0])
                break
        if not elegido:
            print(f"sin reemplazo para entrenamiento: prioridad {prio}, {sale}")
            continue
        p, e = elegido
        reparto.append(dict(e, conjunto="entrenamiento", motivo=f"reemplaza a {sale}"))
        tipo = "reemplazo con un video libre" if p == prio else "reemplazo con otra prioridad (no quedan de la misma)"
        nuevos_cambios.append({"sale": sale, "entra": e["archivo"], "conjunto": "entrenamiento", "prioridad_sale": prio, "prioridad_entra": p,
                               "tipo": tipo, "motivo": motivo})
    for x in nuevos_cambios:
        print(f"{x['conjunto']} | prioridad {x['prioridad_sale']} -> {x['prioridad_entra']} | {x['tipo']} | sale {x['sale'][:40]} | entra {x['entra'][:40]}")
    errores = comprobar(reparto)
    if errores:
        raise SystemExit("fallo de la comprobacion: " + " | ".join(errores[:5]))
    escribir_csv(REPARTO, CAMPOS_REPARTO + ["apto_prueba_nueva", "claridad", "incremento"], reparto)
    escribir_csv(CAMBIOS, CAMPOS_CAMBIOS, cambios + nuevos_cambios)
    print(f"reparto: {dict(Counter((r['conjunto'], r['clase']) for r in reparto))} | cambios nuevos {len(nuevos_cambios)} | "
          f"prueba nueva por prioridad: {dict(sorted(Counter(r['prioridad'] for r in reparto if r['conjunto'] == 'prueba_nueva' and r['clase'] == 'fuego').items()))}")


def modo_prompt(a):
    with open(os.path.join("prompts", "prompt_severidad_v2.txt"), encoding="utf-8") as f:
        original = f.read()
    copia = original
    reemplazos = [("resultados/ia_crudo_v2/", "datos_ampliacion/ia_crudo_v2/"),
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
    with open(os.path.join(PROMPTS, "diferencias.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(diff) + "\n")
    mensaje = ("La carpeta del proyecto es: {ruta}. Lee el archivo datos_ampliacion\\prompts\\prompt_severidad_v2.txt de esa carpeta y sigue "
               "exactamente sus instrucciones. Sigue la PASADA {pasada}. Tu lote es datos_ampliacion\\lotes_v2\\{lote}.")
    with open(os.path.join(PROMPTS, "mensaje_subagente.txt"), "w", encoding="utf-8") as f:
        f.write(mensaje + "\n")
    print("\n".join(diff))
    print(f"niveles, reglas, entradas y tarea identicos: {'si' if iguales else 'no'} | lineas cambiadas: {sum(l.startswith('+') for l in diff) - 1}")
    print(f"copia en {destino} | mensaje a cada subagente: {mensaje}")


def modo_preparar(a):
    lotes_hechos = [n for n in os.listdir(LOTES) if n.startswith("p1_lote_")] if os.path.isdir(LOTES) else []
    if lotes_hechos and not a.forzar:
        raise SystemExit(f"ya hay {len(lotes_hechos)} lotes en {LOTES}; usa --forzar para rehacerlos")
    fotos = Counter(r["archivo"] for r in leer_csv(os.path.join(TIRAS, "tiempos.csv")))
    lista = sorted(r["archivo"] for r in fuego_reparto())
    faltan = [v for v in lista if v not in fotos]
    if faltan:
        raise SystemExit(f"faltan tiras de {len(faltan)} videos")
    duracion = {r["archivo"]: r["duracion_s"] for r in leer_csv("metadatos_videos.csv")}
    random.Random(a.semilla).shuffle(lista)
    os.makedirs(LOTES, exist_ok=True)
    n = 0
    for i in range(0, len(lista), a.tam_lote):
        n += 1
        with open(os.path.join(LOTES, f"p1_lote_{n:02d}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["archivo", "tira_a", "tira_b", "fotos", "duracion_s"])
            for v in lista[i:i + a.tam_lote]:
                base = os.path.splitext(v)[0]
                w.writerow([v, f"{DA}/tiras_v2/{base}_a.jpg", f"{DA}/tiras_v2/{base}_b.jpg", fotos[v], duracion[v]])
    print(f"videos {len(lista)} | lotes de {a.tam_lote}: {n} | en {LOTES}")


def modo_relotear(a):
    reparto = {r["archivo"] for r in fuego_reparto()}
    estado = json.load(open(os.path.join(F2, "estado_pasada1.json"), encoding="utf-8"))["lotes"]
    completos = {k for k, v in estado.items() if v.split(" de ")[0] == v.split(" de ")[1]}
    rutas = ev2.lotes_p1(espacio(a))
    lotes = {os.path.basename(p): ev2.leer_lote(p) for p in rutas}
    en_lotes = {r["archivo"] for filas in lotes.values() for r in filas}
    salen = [(n, r["archivo"]) for n, filas in sorted(lotes.items()) for r in filas if r["archivo"] not in reparto]
    entran = sorted(reparto - en_lotes)
    random.Random(a.semilla).shuffle(entran)
    fotos = Counter(r["archivo"] for r in leer_csv(os.path.join(TIRAS, "tiempos.csv")))
    duracion = {r["archivo"]: r["duracion_s"] for r in leer_csv("metadatos_videos.csv")}
    faltan = [v for v in entran if v not in fotos]
    if faltan:
        raise SystemExit(f"faltan tiras de {len(faltan)} videos")

    def fila(v):
        base = os.path.splitext(v)[0]
        return {"archivo": v, "tira_a": f"{DA}/tiras_v2/{base}_a.jpg", "tira_b": f"{DA}/tiras_v2/{base}_b.jpg", "fotos": fotos[v],
                "duracion_s": duracion[v]}

    registro, extra, tocados = [], [], set()
    for n, v in salen:
        if not entran:
            registro.append({"lote": n, "sale": v, "entra": "", "nota": "sin video que entre"})
            continue
        e = entran.pop(0)
        if n in completos:
            extra.append(e)
            registro.append({"lote": "", "sale": v, "entra": e, "nota": f"{n} ya estaba etiquetado: la respuesta del que sale se conserva y no se usa"})
            continue
        lotes[n] = [fila(e) if r["archivo"] == v else r for r in lotes[n]]
        tocados.add(n)
        registro.append({"lote": n, "sale": v, "entra": e, "nota": "reemplazo en el mismo lugar del lote pendiente"})
    for e in entran:
        extra.append(e)
        registro.append({"lote": "", "sale": "", "entra": e, "nota": "video nuevo sin uno que salga"})
    campos = ["archivo", "tira_a", "tira_b", "fotos", "duracion_s"]
    for n in sorted(tocados):
        escribir_csv(os.path.join(LOTES, n), campos, lotes[n])
    if extra:
        nuevo = f"p1_lote_{len(lotes) + 1:02d}.csv"
        escribir_csv(os.path.join(LOTES, nuevo), campos, [fila(e) for e in extra])
        for r in registro:
            if not r["lote"] and r["entra"] in extra:
                r["lote"] = nuevo
    previo = leer_csv(os.path.join(F2, "relotes.csv")) if os.path.exists(os.path.join(F2, "relotes.csv")) else []
    escribir_csv(os.path.join(F2, "relotes.csv"), ["lote", "sale", "entra", "nota"], previo + registro)
    for r in registro:
        print(f"{r['lote']} | sale {r['sale'][:40]} | entra {r['entra'][:40]} | {r['nota']}")
    print(f"lotes cambiados {len(tocados)} | videos en lote nuevo {len(extra)} | registro en {os.path.join(F2, 'relotes.csv')}")


def mover_tiempos(a, sacar):
    pares = [(os.path.join(TIRAS, "tiempos.csv"), os.path.join(a.fuera, "tiempos.csv")),
             (os.path.join(TIRAS, "precision", "tiempos.csv"), os.path.join(a.fuera, "precision_tiempos.csv"))]
    registro = os.path.join(F2, "tiempos_sha256.json")
    hashes = json.load(open(registro, encoding="utf-8")) if os.path.exists(registro) else {}
    for dentro, fuera in pares:
        origen, destino = (dentro, fuera) if sacar else (fuera, dentro)
        if not os.path.exists(origen):
            continue
        if os.path.exists(destino):
            raise SystemExit(f"ya existe {destino}; revisa antes de mover")
        h = sha256(origen)
        if not sacar and hashes.get(os.path.basename(dentro) + "|" + dentro) not in (None, h):
            raise SystemExit(f"el sha-256 de {origen} no coincide con el registrado")
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        shutil.move(origen, destino)
        hashes[os.path.basename(dentro) + "|" + dentro] = h
        print(f"{'fuera' if sacar else 'dentro'}: {destino} | sha-256 {h[:16]}")
    with open(registro, "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=1)


def espacio(a, tiras=TIRAS):
    return SimpleNamespace(tiras=tiras, lotes=LOTES, crudo=CRUDO, videos=VIDEOS_FUEGO, modelo=a.modelo, tolerancia=a.tolerancia,
                           repetir=a.repetir, archivos_lote=a.archivos_lote, sep_min=a.sep_min, paso=a.paso, max_fotos=a.max_fotos,
                           ancho_foto=a.ancho_foto, tam_lote_p2=a.tam_lote_p2, semilla=a.semilla, alias=a.alias, agente=a.agente,
                           salida_v2=os.path.join(DA, "etiquetas_ia_ampliacion.csv"))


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
    for ruta in ev2.lotes_p1(ns) + sorted(os.path.join(LOTES, n) for n in os.listdir(LOTES) if n.startswith("p1_repetir_")):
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
    salida = {"lotes": estado, "completos": len(completos), "pendientes": pendientes}
    with open(os.path.join(F2, "estado_pasada1.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=1)
    print(f"lotes completos {len(completos)} de {len([k for k in estado if k.startswith('p1_lote_')])} | pendientes: {', '.join(pendientes)}")


def modo_revisar(a):
    ev2.revisar(espacio(a, tiras_para_revisar(a)))


def modo_precision(a):
    ev2.precision(espacio(a))


def modo_revisar_p2(a):
    ev2.revisar_p2(espacio(a))


def modo_juntar(a):
    ev2.juntar(espacio(a))


def tipo(r):
    if r["descartar"] == "1":
        return "descartado"
    ini = r["nivel_inicial"]
    if r["t_incontrolado"] and ini != "incontrolado":
        return f"{ini}_a_incontrolado"
    if r["t_incipiente"] and ini == "controlado":
        return "controlado_a_incipiente"
    return ini


def modo_resumen(a):
    etiquetas = {r["archivo"]: r for r in leer_csv(os.path.join(DA, "etiquetas_ia_ampliacion.csv"))}
    reparto = {r["archivo"]: r for r in fuego_reparto()}
    faltan = [v for v in reparto if v not in etiquetas]
    lineas = ["# etiquetado de la ampliacion (fase 2)", ""]
    lineas.append(f"videos de fuego en el reparto: {len(reparto)} | con etiqueta: {len(reparto) - len(faltan)} | sin etiqueta: {len(faltan)}")
    lineas.append("")
    for titulo, f in (("nivel inicial", lambda r: "descartado" if r["descartar"] == "1" else r["nivel_inicial"]), ("tipo", tipo)):
        conteo = {c: Counter(f(etiquetas[v]) for v, r in reparto.items() if v in etiquetas and r["conjunto"] == c)
                  for c in ("entrenamiento", "prueba_nueva")}
        claves = sorted(set(conteo["entrenamiento"]) | set(conteo["prueba_nueva"]))
        lineas += [f"| {titulo} | entrenamiento | prueba nueva | total |", "|---|---|---|---|"]
        for k in claves:
            e, p = conteo["entrenamiento"][k], conteo["prueba_nueva"][k]
            lineas.append(f"| {k} | {e} | {p} | {e + p} |")
        lineas.append(f"| total | {sum(conteo['entrenamiento'].values())} | {sum(conteo['prueba_nueva'].values())} | "
                      f"{sum(sum(c.values()) for c in conteo.values())} |")
        lineas.append("")
    con_cambio = [v for v in reparto if v in etiquetas and tipo(etiquetas[v]) in ("controlado_a_incipiente", "controlado_a_incontrolado",
                                                                                   "incipiente_a_incontrolado")]
    lineas.append(f"videos con algun cambio: {len(con_cambio)} de {sum(etiquetas[v]['descartar'] != '1' for v in reparto if v in etiquetas)} "
                  "no descartados")
    prio = Counter((reparto[v]["prioridad_texto"], tipo(etiquetas[v]) in ("controlado_a_incipiente", "controlado_a_incontrolado",
                                                                         "incipiente_a_incontrolado")) for v in reparto if v in etiquetas
                   and etiquetas[v]["descartar"] != "1")
    lineas += ["", "| prioridad de la fase 1 | con cambio | sin cambio |", "|---|---|---|"]
    for p in sorted({k for k, _ in prio}):
        lineas.append(f"| {p} | {prio[(p, True)]} | {prio[(p, False)]} |")
    lineas.append("")
    origen = Counter(x for v in reparto if v in etiquetas for x in (etiquetas[v]["origen_t_incipiente"], etiquetas[v]["origen_t_incontrolado"]) if x)
    lineas.append(f"origen de los instantes: {dict(origen)}")
    with open(os.path.join(F2, "resumen_etiquetado.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    print("\n".join(lineas))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["reparto", "tiras", "casi", "ids", "cambiar", "prompt", "preparar", "relotear", "sacar_tiempos", "poner_tiempos",
                                    "estado", "revisar", "precision", "revisar_p2", "juntar", "resumen"])
    p.add_argument("--forzar", action="store_true")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--dur_min", type=float, default=5.0)
    p.add_argument("--n_prueba_sin_fuego", type=int, default=40)
    p.add_argument("--archivos", nargs="*", default=[])
    p.add_argument("--fotos", type=int, default=48)
    p.add_argument("--ancho_foto", type=int, default=320)
    p.add_argument("--desv_min", type=float, default=20.0)
    p.add_argument("--distancia", type=int, default=4)
    p.add_argument("--min_iguales", type=int, default=4)
    p.add_argument("--nombre_casi", default="casi_duplicados")
    p.add_argument("--nombre_ids", default="ids_cercanos_final")
    p.add_argument("--vecinos", type=int, default=2)
    p.add_argument("--todas_las_hojas", action="store_true")
    p.add_argument("--hoja_fotos", type=int, default=6)
    p.add_argument("--hoja_ancho", type=int, default=320)
    p.add_argument("--hoja_alto", type=int, default=180)
    p.add_argument("--confirmados", default=os.path.join(F2, "casi_confirmados.csv"))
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
    os.makedirs(F2, exist_ok=True)
    {"reparto": modo_reparto, "tiras": modo_tiras, "casi": modo_casi, "ids": modo_ids, "cambiar": modo_cambiar, "prompt": modo_prompt,
     "preparar": modo_preparar, "relotear": modo_relotear, "sacar_tiempos": lambda a: mover_tiempos(a, True), "poner_tiempos": lambda a: mover_tiempos(a, False),
     "estado": modo_estado, "revisar": modo_revisar, "precision": modo_precision, "revisar_p2": modo_revisar_p2, "juntar": modo_juntar,
     "resumen": modo_resumen}[a.modo](a)


if __name__ == "__main__":
    main()
