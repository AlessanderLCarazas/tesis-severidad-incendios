import os
import csv
import sys
import json
import hashlib
import argparse

import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELOS = ["gru", "lstm", "cfc", "mamba"]
SEMILLAS = [42, 43, 44, 45, 46]
CONJUNTOS_USADOS = ["entrenamiento", "validacion", "calibracion", "prueba", "prueba_nueva"]
TOL = 1e-9
DECIMALES = 3
MAX_NOTAS = 2
METRICAS_TABLA_2 = [("f1", "f1"), ("kappa", "kappa"), ("f1_binario", "f1 binario"), ("f1_propagacion", "f1 propagacion")]


def ruta(r):
    return r if os.path.isabs(r) else os.path.join(RAIZ, r)


def leer_json(r):
    with open(ruta(r), encoding="utf-8") as f:
        return json.load(f)


def leer_csv(r):
    with open(ruta(r), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def escribir(r, texto):
    with open(ruta(r), "w", encoding="utf-8", newline="\n") as f:
        f.write(texto)


def fallar(texto_error):
    print("error: " + texto_error)
    sys.exit(1)


def revisar(condicion, texto_error):
    if not condicion:
        fallar(texto_error)


def igual(a, b, que):
    revisar(abs(a - b) <= TOL, f"{que}: {a} distinto de {b}")


def porcentaje(v):
    return float(f"{100 * v:.1f}")


def imprimir_tabla(titulo, encabezados, columnas, notas):
    enc = [h.split("\n") for h in encabezados]
    alto = max(len(h) for h in enc)
    enc = [h + [""] * (alto - len(h)) for h in enc]
    anchos = [max([len(x) for x in h] + [len(x) for x in c]) for h, c in zip(enc, columnas)]

    def fila(celdas):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(celdas, anchos)) + " |"

    print()
    print(titulo)
    print("=" * len(titulo))
    print()
    for i in range(alto):
        print(fila([h[i] for h in enc]))
    print("|" + "|".join("-" * (w + 2) for w in anchos) + "|")
    for i in range(len(columnas[0])):
        print(fila([c[i] for c in columnas]))
    print()
    for n in notas:
        print(n)
    print()


def tabla(titulo, df, md, notas, detalle):
    revisar(len(notas) <= MAX_NOTAS, f"{titulo}: mas de {MAX_NOTAS} notas cortas")
    revisar(list(md) == [df.index.name] + list(df.columns), f"{titulo}: los encabezados del markdown no coinciden con las columnas")
    return {"titulo": titulo, "df": df, "md": md, "notas": notas, "detalle": detalle}


def imprimir_df(t):
    print()
    print(t["titulo"])
    print()
    print(t["df"].round(DECIMALES).to_string(na_rep=""))
    print()
    for n in t["notas"]:
        print("* " + n)
    print()


def celda(v, tipo):
    if tipo == "texto":
        return str(v)
    if pd.isna(v):
        return ""
    if tipo == "entero":
        return str(int(v))
    if tipo == "porcentaje":
        return f"{v:.1f} %"
    return f"{v:.{DECIMALES}f}"


def en_texto(t):
    df = t["df"].reset_index()
    columnas = list(df.columns)
    encabezados = [t["md"][c][0] for c in columnas]
    filas = [[celda(fila[c], t["md"][c][1]) for c in columnas] for _, fila in df.iterrows()]
    return columnas, encabezados, filas


def a_markdown(t):
    columnas, encabezados, filas = en_texto(t)
    alineacion = [":---" if t["md"][c][1] == "texto" else "---:" for c in columnas]
    lineas = [f"# {t['titulo']}", "", "| " + " | ".join(encabezados) + " |", "| " + " | ".join(alineacion) + " |"]
    lineas += ["| " + " | ".join(f) + " |" for f in filas]
    lineas.append("")
    lineas += [f"* {n}" for n in t["notas"]]
    return "\n".join(lineas) + "\n"


def escribir_csv(r, t):
    _, encabezados, filas = en_texto(t)
    with open(ruta(r), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(encabezados)
        w.writerows(filas)


def notas_markdown(tablas, controles, fuentes):
    lineas = ["# notas de las tablas antes y despues", "",
              "generado por `python resultados/v2/tablas_antes_despues.py`. solo lee archivos de resultados que ya existen: "
              + ", ".join(f"`{f}`" for f in fuentes) + ".", ""]
    for t in tablas:
        lineas += [f"## {t['titulo']}", ""]
        lineas += [f"* {n}" for n in t["detalle"]]
        lineas.append("")
    lineas += ["## controles", "", f"* {controles}", ""]
    return "\n".join(lineas)


def por_modelo(datos):
    return pd.DataFrame(datos, index=pd.Index(MODELOS, name="modelo"))


def tabla_datos(p3, p5, limpia, m, fuego_dataset):
    fila3 = {r["archivo"]: r for r in p3}
    revisar(all(r["archivo"] in fila3 for r in p5), "hay videos del cap. 5 sin fila en la particion de la fase 3")

    def videos(p, conjuntos, clase=None):
        return {r["archivo"] for r in p if r["conjunto"] in conjuntos and (clase is None or r["clase"] == clase)}

    def con_fuego(archivos):
        return sum(fila3[a]["clase"] == "fuego" for a in archivos)

    def etiquetados(p):
        filas = [r for r in p if r["clase"] == "fuego" and r["version_ia"]]
        cuenta = {"usados": sum(r["conjunto"] in CONJUNTOS_USADOS for r in filas), "excluidos": sum(r["conjunto"] == "excluido" for r in filas),
                  "fuera": sum(r["conjunto"] == "fuera" for r in filas), "descartados": sum(r["conjunto"] == "fuera" and r["tipo"] == "descartado" for r in filas)}
        revisar(cuenta["usados"] + cuenta["excluidos"] + cuenta["fuera"] == len(filas), "hay videos etiquetados en conjuntos desconocidos")
        return len(filas), cuenta

    for p, nombre in [(p5, "cap. 5"), (p3, "fase 3")]:
        revisar(all(r["archivo"] in fuego_dataset for r in p if r["clase"] == "fuego"), f"hay videos con fuego de la particion del {nombre} fuera de metadatos_videos.csv")
    total = len(fuego_dataset)
    ent5 = videos(p5, ["entrenamiento"], "fuego")
    val5 = videos(p5, ["validacion"], "fuego")
    ent3 = videos(p3, ["entrenamiento"], "fuego")
    val3 = videos(p3, ["validacion"], "fuego")
    prueba5 = videos(p5, ["prueba"])
    fuego5 = len(videos(p5, ["prueba"], "fuego"))
    anterior3 = {r["archivo"] for r in p3 if r["conjunto"] == "prueba" and r["prueba_limpia"] == "si"}
    nueva3 = videos(p3, ["prueba_nueva"])
    grupos5 = {fila3[a]["grupo_escena"] for a in videos(p5, ["entrenamiento", "validacion"])}
    grupos3 = {fila3[a]["grupo_escena"] for a in videos(p3, ["entrenamiento", "validacion"])}
    fuga5 = {a for a in prueba5 if fila3[a]["grupo_escena"] in grupos5}
    fuga3 = {a for a in anterior3 | nueva3 if fila3[a]["grupo_escena"] in grupos3}
    revisar(fuga5 == set(limpia["excluidos"]), "la fuga del cap. 5 calculada con la particion no coincide con metricas_prueba_limpia.json")
    revisar(anterior3 == prueba5 - fuga5, "la prueba anterior sin fuga no es la prueba del cap. 5 menos los videos con fuga")
    pruebas = m["pruebas"]
    fa, fn = con_fuego(anterior3), con_fuego(nueva3)
    sa, sn = len(anterior3) - fa, len(nueva3) - fn
    revisar(fa == pruebas["anterior_limpia"]["refs"]["ia"]["videos_fuego"] and sa == pruebas["anterior_limpia"]["sin_fuego"], "los videos de la prueba anterior sin fuga no coinciden con metricas.json")
    revisar(fn == pruebas["nueva"]["refs"]["ia"]["videos_fuego"] and sn == pruebas["nueva"]["sin_fuego"], "los videos de la prueba nueva no coinciden con metricas.json")
    etiq5, c5 = etiquetados(p5)
    etiq3, c3 = etiquetados(p3)
    salen = ent5 - ent3
    por_fuga = sum(fila3[a]["conjunto"] == "excluido" and fila3[a]["motivo"].startswith("fuga") for a in salen)
    texto_salen = f"{len(salen)} del cap. 5 salieron por fuga" if por_fuga == len(salen) else f"{len(salen)} del cap. 5 salieron ({por_fuga} por fuga)"
    filas = [
        ("videos con fuego en entrenamiento", len(ent5), len(ent3), True),
        ("videos con fuego en entrenamiento + validacion", len(ent5) + len(val5), len(ent3) + len(val3), True),
        ("videos con fuego etiquetados", etiq5, etiq3, True),
        ("videos de prueba con fuego", fuego5, fa + fn, True),
        ("videos de prueba con fuga", len(fuga5), len(fuga3), False),
        ("videos de prueba", len(prueba5), len(anterior3) + len(nueva3), False),
    ]
    df = pd.DataFrame({
        "antes": [f[1] for f in filas],
        "despues": [f[2] for f in filas],
        "pct_antes": [porcentaje(f[1] / total) if f[3] else None for f in filas],
        "pct_despues": [porcentaje(f[2] / total) if f[3] else None for f in filas],
    }, index=pd.Index([f[0] for f in filas], name="dato"))
    md = {"dato": ("dato", "texto"), "antes": ("antes", "entero"), "despues": ("despues", "entero"),
          "pct_antes": ("% antes", "porcentaje"), "pct_despues": ("% despues", "porcentaje")}

    def texto_etiquetados(n, c):
        partes = [f"{c['usados']} usados"] + ([f"{c['excluidos']} excluidos por fuga"] if c["excluidos"] else []) + [f"{c['fuera']} fuera ({c['descartados']} descartados por la ia)"]
        return f"{n} = " + " + ".join(partes)

    notas = [
        f"antes = cap. 5, despues = fase 3; % sobre los {total} videos con fuego de detectiumfire",
        f"el modelo final de la fase 3 se entrena con entrenamiento + validacion ({len(ent3) + len(val3)})",
    ]
    detalle = [
        "antes = cap. 5, despues = fase 3",
        f"% = porcentaje de los {total} videos con fuego de detectiumfire (metadatos_videos.csv), con 1 decimal; solo en las filas de videos con fuego",
        f"para entrenar, cap. 5: entrenamiento ({len(ent5)})",
        f"para entrenar, fase 3: entrenamiento ({len(ent3)}) + validacion ({len(val3)}), porque el modelo final usa los dos",
        f"entrenamiento de la fase 3: {len(ent5 & ent3)} del cap. 5 + {len(ent3 - ent5)} nuevos; {texto_salen}",
        f"etiquetados: videos con fuego de la particion con etiqueta de la ia; antes {texto_etiquetados(etiq5, c5)}; despues {texto_etiquetados(etiq3, c3)}",
        f"prueba con fuego, fase 3: anterior sin fuga ({fa}) + nueva ({fn})",
        "con fuga: el video de prueba comparte grupo de escena o evento con entrenamiento o validacion",
        f"prueba, cap. 5: prueba anterior completa ({fuego5} con fuego + {len(prueba5) - fuego5} sin fuego)",
        f"prueba, fase 3: anterior sin fuga ({fa} con fuego + {sa} sin fuego) + nueva ({fn} con fuego + {sn} sin fuego)",
    ]
    control = f"fuga del cap. 5 = los {len(fuga5)} excluidos de metricas_prueba_limpia.json; videos de las dos pruebas iguales a metricas.json"
    return tabla("tabla 1. datos (antes = cap. 5, despues = fase 3)", df, md, notas, detalle), control


def tabla_f1_kappa(m, limpia, holm):
    datos = {}
    md = {"modelo": ("modelo", "texto")}
    valores = {}
    for clave, nombre in METRICAS_TABLA_2:
        antes, despues = [], []
        for mod in MODELOS:
            c5 = m["cap5"]["ia"][mod]
            f3 = m["fase3"]["anterior_limpia"]["ia"][mod]
            revisar(c5["corridas"] == len(SEMILLAS) and f3["corridas"] == len(SEMILLAS), f"{mod} no tiene {len(SEMILLAS)} semillas")
            a = c5[clave][0]
            if clave in ("f1", "kappa"):
                l5 = limpia["modelos"][mod]["ia"]["limpia"]
                revisar(l5["semillas"] == len(SEMILLAS), f"el cap. 5 de {mod} no tiene {len(SEMILLAS)} semillas en metricas_prueba_limpia.json")
                igual(l5[clave][0], a, f"cap. 5 {mod} {clave} en los dos json")
                a = l5[clave][0]
            antes.append(a)
            despues.append(f3[clave][0])
            valores[(mod, clave)] = (antes[-1], despues[-1])
        for x, v in [("antes", antes), ("despues", despues)]:
            datos[f"{clave}_{x}"] = v
            md[f"{clave}_{x}"] = (f"{nombre} {x}", "decimal")
    comp = [c for c in m["comparacion"] if c["referencia"] == "ia" and c["metrica"] in dict(METRICAS_TABLA_2)]
    revisar(len(comp) == len(valores), "faltan comparaciones pareadas de la ia en metricas.json")
    for c in comp:
        clave = (c["modelo"], c["metrica"])
        revisar(clave in valores, f"comparacion desconocida en metricas.json: {clave}")
        igual(c["cap5"], valores[clave][0], f"comparacion {clave}, cap. 5")
        igual(c["fase3"], valores[clave][1], f"comparacion {clave}, fase 3")
    pruebas = {(x["modelo"], x["metrica"]): x for x in holm["pruebas"]}
    revisar(set(pruebas) == set(valores), "holm_ia.json no tiene las mismas comparaciones que la tabla 2")
    for clave, x in pruebas.items():
        igual(x["cap5"], valores[clave][0], f"holm_ia.json {clave}, cap. 5")
        igual(x["fase3"], valores[clave][1], f"holm_ia.json {clave}, fase 3")
    significativas = sum(bool(x["significativa_holm"]) for x in pruebas.values())
    n_ia = m["pruebas"]["anterior_limpia"]["refs"]["ia"]["videos_fuego"]
    revisar(n_ia == limpia["videos"]["limpia"]["ia"]["nivel"], "los videos con fuego de la prueba anterior sin fuga no coinciden entre los dos json")
    notas = [
        f"antes = cap. 5, despues = fase 3; media de {len(SEMILLAS)} semillas; diferencias significativas (holm, familia de la ia): {significativas} de {len(pruebas)}",
        "f1 = f1 macro de 3 niveles; f1 binario = controlado contra propagacion; f1 propagacion = f1 de esa clase",
    ]
    detalle = [
        "f1 = f1 macro de 3 niveles; antes = cap. 5, despues = fase 3",
        "f1 binario = f1 macro de 2 clases, controlado contra propagacion (incipiente + incontrolado); f1 propagacion = f1 de la clase propagacion en esa matriz",
        f"por segundo, en {n_ia} videos con fuego con etiquetas de la ia",
        f"media de {len(SEMILLAS)} semillas",
        "antes de f1 y kappa: metricas_prueba_limpia.json (igual al cap. 5 de metricas.json); antes de f1 binario y f1 propagacion: cap. 5 de metricas.json "
        "(salidas congeladas del cap. 5 en la prueba sin fuga)",
        f"diferencias significativas con holm sobre la familia de la ia ({holm['comparaciones']} comparaciones, resultados/v2/tesis/holm_ia.json): "
        f"{significativas} de {len(pruebas)} en esta tabla",
    ]
    return tabla("tabla 2. prueba anterior sin fuga, etiquetas de la ia: f1 y kappa", por_modelo(datos), md, notas, detalle)


def tabla_alerta(m, limpia, alfa):
    columnas = [("falsas_sin_fuego", "falsas sin fuego", "porcentaje"), ("falsas_controlados", "falsas en controlados", "porcentaje"),
                ("ece", "ece", "decimal"), ("error_tau", "error tau (s)", "decimal")]
    datos = {f"{c}_{x}": [] for c, _, _ in columnas for x in ("antes", "despues")}
    md = {"modelo": ("modelo", "texto")}
    for c, nombre, tipo in columnas:
        for x in ("antes", "despues"):
            md[f"{c}_{x}"] = (f"{nombre} {x}", tipo)
    ns = set()
    for mod in MODELOS:
        c5 = m["cap5"]["ia"][mod]
        f3 = m["fase3"]["anterior_limpia"]["ia"][mod]
        revisar(c5["corridas"] == len(SEMILLAS) and f3["corridas"] == len(SEMILLAS), f"{mod} no tiene {len(SEMILLAS)} semillas")
        a5 = c5["alerta"][alfa]
        a3 = f3["alerta"][alfa]
        antes_sin = a5["fpr_sin_fuego"][0]
        antes_ctrl = a5["fpr_controlado"][0]
        if alfa == "0.1":
            l5 = limpia["modelos"][mod]["ia"]["limpia"]
            igual(antes_sin, l5["fpr_sin_fuego"][0], f"cap. 5 {mod} falsas alarmas sin fuego en los dos json")
            igual(antes_ctrl, l5["fpr_controlado"][0], f"cap. 5 {mod} falsas alarmas en controlados en los dos json")
            revisar(l5["n_sin_fuego"] == a5["n_sin_fuego"] and l5["n_controlado"] == a5["n_controlado"], f"cap. 5 {mod}: videos de la alerta distintos en los dos json")
            antes_sin, antes_ctrl = l5["fpr_sin_fuego"][0], l5["fpr_controlado"][0]
        pares = {
            "falsas_sin_fuego": (porcentaje(antes_sin), porcentaje(a3["fpr_sin_fuego"][0])),
            "falsas_controlados": (porcentaje(antes_ctrl), porcentaje(a3["fpr_controlado"][0])),
            "ece": (c5["ece"][0], f3["ece"][0]),
            "error_tau": (c5["tau"]["mediana_s"][0], f3["tau"]["mediana_s"][0]),
        }
        for c, (a, b) in pares.items():
            datos[f"{c}_antes"].append(a)
            datos[f"{c}_despues"].append(b)
        ns.add((a5["n_sin_fuego"], a5["n_controlado"], c5["tau"]["videos"]))
        ns.add((a3["n_sin_fuego"], a3["n_controlado"], f3["tau"]["videos"]))
    revisar(len(ns) == 1, "los videos de la alerta o del tiempo al peligro cambian entre modelos o capitulos")
    n_sin, n_ctrl, n_tau = ns.pop()
    notas = [
        f"antes = cap. 5, despues = fase 3; media de {len(SEMILLAS)} semillas; alerta con alfa {alfa}",
        "falsas = falsas alarmas; menos es mejor en todas las columnas",
    ]
    detalle = [
        "antes = cap. 5, despues = fase 3",
        f"falsas alarmas sin fuego: porcentaje de los {n_sin} videos sin fuego con alguna alerta, con 1 decimal",
        f"falsas alarmas en controlados: porcentaje de los {n_ctrl} videos controlados con alguna alerta, con 1 decimal",
        f"error tau: mediana del error absoluto del tiempo al peligro, en segundos ({n_tau} videos)",
        f"alerta con alfa {alfa}",
        f"media de {len(SEMILLAS)} semillas",
        "en esta tabla, menos es mejor",
    ]
    return tabla("tabla 3. prueba anterior sin fuga, etiquetas de la ia", por_modelo(datos), md, notas, detalle)


def tabla_nueva(m, alfa):
    datos = {clave: [] for clave, _ in METRICAS_TABLA_2}
    datos["falsas_sin_fuego"] = []
    md = {"modelo": ("modelo", "texto")}
    md.update({clave: (nombre, "decimal") for clave, nombre in METRICAS_TABLA_2})
    md["falsas_sin_fuego"] = ("falsas alarmas sin fuego", "porcentaje")
    ns = set()
    extra = []
    for mod in MODELOS:
        f3 = m["fase3"]["nueva"]["ia"][mod]
        revisar(f3["corridas"] == len(SEMILLAS), f"la fase 3 de {mod} no tiene {len(SEMILLAS)} semillas")
        a = f3["alerta"][alfa]
        for clave, _ in METRICAS_TABLA_2:
            datos[clave].append(f3[clave][0])
        datos["falsas_sin_fuego"].append(porcentaje(a["fpr_sin_fuego"][0]))
        ns.add(a["n_sin_fuego"])
        if porcentaje(a["fpr_sin_fuego"][0]) != 0:
            por_semilla = [m["corridas"]["nueva"][f"{mod}_s{s}"]["ia"]["alerta"][alfa]["alarmas_sin_fuego"] for s in SEMILLAS]
            extra.append(f"{mod}: falsas alarmas sin fuego por semilla: {', '.join(f'{x:g}' for x in por_semilla)} de {a['n_sin_fuego']}")
    revisar(len(ns) == 1, "los videos sin fuego de la prueba nueva cambian entre modelos")
    n_sin = ns.pop()
    n_fuego = m["pruebas"]["nueva"]["refs"]["ia"]["videos_fuego"]
    revisar(n_sin == m["pruebas"]["nueva"]["sin_fuego"], "los videos sin fuego de la prueba nueva no coinciden en metricas.json")
    notas = [
        f"solo fase 3 (el cap. 5 no se evaluo en esta prueba); {n_fuego} videos con fuego y {n_sin} sin fuego; media de {len(SEMILLAS)} semillas; alfa {alfa}",
        "f1 = f1 macro de 3 niveles; f1 binario = controlado contra propagacion; f1 propagacion = f1 de esa clase",
    ]
    detalle = [
        "f1 = f1 macro de 3 niveles; f1 binario = f1 macro de 2 clases, controlado contra propagacion (incipiente + incontrolado); f1 propagacion = f1 de la "
        "clase propagacion en esa matriz",
        f"falsas alarmas sin fuego: porcentaje de los {n_sin} videos sin fuego con alguna alerta, con 1 decimal",
        f"{n_fuego + n_sin} videos: {n_fuego} con fuego (etiquetas de la ia) y {n_sin} sin fuego",
        f"alerta con alfa {alfa}",
        f"media de {len(SEMILLAS)} semillas",
    ] + extra + ["solo despues: el cap. 5 no se evaluo en la prueba nueva"]
    return tabla("tabla 4. prueba nueva, etiquetas de la ia (fase 3)", por_modelo(datos), md, notas, detalle)


def main():
    ap = argparse.ArgumentParser(description="imprime en consola las tablas de antes (cap. 5) y despues (fase 3) y las guarda en markdown; solo lee archivos de resultados")
    ap.add_argument("--metricas", default=os.path.join("resultados", "v2", "prueba", "metricas.json"))
    ap.add_argument("--limpia", default=os.path.join("resultados", "fuga", "metricas_prueba_limpia.json"))
    ap.add_argument("--particion", default=os.path.join("resultados", "v2", "particion", "particion.csv"))
    ap.add_argument("--particion_cap5", default=os.path.join("resultados", "particion", "particion.csv"))
    ap.add_argument("--metadatos", default="metadatos_videos.csv", help="metadatos de los videos de detectiumfire; da el total de videos con fuego")
    ap.add_argument("--holm", default=os.path.join("resultados", "v2", "tesis", "holm_ia.json"), help="holm con la familia de comparaciones de la ia")
    ap.add_argument("--salida", default=os.path.join("resultados", "v2", "tablas"), help="carpeta de tabla_1 a tabla_4 (.md y .csv) y notas.md")
    ap.add_argument("--tabla", type=int, default=0, choices=[0, 1, 2, 3, 4], help="0 = las cuatro; 1 a 4 = solo esa tabla en consola")
    ap.add_argument("--alfa", default="0.1", choices=["0.1", "0.05"], help="nivel de la alerta conformal")
    args = ap.parse_args()

    fuentes = [args.metricas, args.limpia, args.particion, args.particion_cap5, args.metadatos, args.holm]
    for r in fuentes:
        revisar(os.path.isfile(ruta(r)), f"no existe {r}")
    m = leer_json(args.metricas)
    limpia = leer_json(args.limpia)
    p3 = leer_csv(args.particion)
    p5 = leer_csv(args.particion_cap5)
    fuego_dataset = {r["archivo"] for r in leer_csv(args.metadatos) if r["clase"] == "fire"}
    holm = leer_json(args.holm)
    with open(ruta(args.metricas), "rb") as f:
        revisar(hashlib.sha256(f.read()).hexdigest() == holm["sha256_fuente"], "holm_ia.json no se calculo con este metricas.json")

    datos, control = tabla_datos(p3, p5, limpia, m, fuego_dataset)
    tablas = [datos, tabla_f1_kappa(m, limpia, holm), tabla_alerta(m, limpia, args.alfa), tabla_nueva(m, args.alfa)]
    controles = ("controles ok: " + control + "; cap. 5 igual en metricas.json y metricas_prueba_limpia.json; holm_ia.json calculado con este metricas.json "
                 "y con los mismos valores de la tabla 2")

    os.makedirs(ruta(args.salida), exist_ok=True)
    for i, t in enumerate(tablas, 1):
        escribir(os.path.join(args.salida, f"tabla_{i}.md"), a_markdown(t))
        escribir_csv(os.path.join(args.salida, f"tabla_{i}.csv"), t)
    escribir(os.path.join(args.salida, "notas.md"), notas_markdown(tablas, controles, [f.replace(os.sep, "/") for f in fuentes]))

    for i in (range(1, 5) if args.tabla == 0 else [args.tabla]):
        imprimir_df(tablas[i - 1])
    if args.tabla == 0:
        print(controles)
        print(f"archivos en {args.salida}: tabla_1 a tabla_4 en .md y .csv, y notas.md")


if __name__ == "__main__":
    main()
