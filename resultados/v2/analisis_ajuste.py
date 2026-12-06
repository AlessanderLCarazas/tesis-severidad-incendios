import os
import sys
import csv
import glob
import json
import time
import argparse

sys.dont_write_bytecode = True
RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

import numpy as np

from entrenar_temporal import f1_macro, verdad_escena
from secuencias import leer_csv

SALIDA = os.path.join("resultados", "v2", "ajuste")
PESOS = os.path.join("datos_ampliacion", "v2", "ajuste", "corridas")
METAS_V2 = os.path.join("resultados", "v2", "particion", "metas.csv")
METAS_V1 = os.path.join("resultados", "particion", "metas.csv")
PARTICION = os.path.join("resultados", "v2", "particion", "particion.csv")
DATOS_VAL = os.path.join("datos_ampliacion", "escena_v2", "validacion.npz")
DATOS_ENT = os.path.join("datos_ampliacion", "escena_v2", "entrenamiento.npz")
MODELOS = ["cfc", "gru", "lstm", "mamba"]
SEMILLAS = [42, 43, 44, 45, 46]
PERMANENCIA = 2.0
CAP5_REGISTRADO = {"cfc": 0.539, "gru": 0.614, "lstm": 0.545, "mamba": 0.563}


def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def escribir_json(ruta, d):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


def verdad_de(metas_csv):
    metas = {m["archivo"]: m for m in leer_csv(metas_csv) if m["fuente"] == "ia" and m["conjunto"] == "validacion"}
    return verdad_escena(metas, sorted(metas))


class Evaluador:
    def __init__(self, t, archivo, verdad, permanencia=PERMANENCIA):
        self.videos = list(verdad)
        self.n = len(t)
        self.partes = []
        for v in self.videos:
            seg = verdad[v]
            segundos = np.array(sorted(seg), np.int64)
            real = np.array([seg[s] for s in segundos], np.int64)
            sel = np.flatnonzero(archivo == v)
            if len(sel) == 0:
                self.partes.append({"sel": sel, "real": real, "vacio": True})
                continue
            sel = sel[np.argsort(t[sel], kind="stable")]
            ts = t[sel].astype(np.float64)
            inicio = np.searchsorted(ts, ts - permanencia - 1e-6, side="left")
            activo = ts - ts[0] >= permanencia - 1e-6
            seg_f = np.floor(ts).astype(np.int64)
            unicos, inv = np.unique(seg_f, return_inverse=True)
            pos = np.searchsorted(unicos, segundos)
            pos_c = np.minimum(pos, len(unicos) - 1)
            hay = (pos < len(unicos)) & (unicos[pos_c] == segundos)
            self.partes.append({"sel": sel, "real": real, "vacio": False, "inicio": inicio, "activo": activo.tolist(),
                                "inv": inv, "n_seg": len(unicos), "pos": pos_c, "hay": hay})

    def confusiones(self, p1, p2, u1, u2):
        arriba = p1 > u1
        crudo_total = arriba.astype(np.int64) + (arriba & (p2 > u2)).astype(np.int64)
        salida = np.zeros((len(self.videos), 3, 3), np.int64)
        for i, d in enumerate(self.partes):
            if d["vacio"]:
                np.add.at(salida[i], (d["real"], np.zeros_like(d["real"])), 1)
                continue
            crudo = crudo_total[d["sel"]]
            nivel = histeresis_rapida(crudo, d["inicio"], d["activo"])
            votos = np.bincount(d["inv"] * 3 + nivel, minlength=d["n_seg"] * 3).reshape(d["n_seg"], 3)
            est_seg = 2 - np.argmax(votos[:, ::-1] == votos.max(1, keepdims=True), axis=1)
            est = np.where(d["hay"], est_seg[d["pos"]], 0)
            np.add.at(salida[i], (d["real"], est), 1)
        return salida


def histeresis_rapida(crudo, inicio, activo):
    c = np.zeros((len(crudo) + 1, 3), np.int64)
    c[1:, 0] = np.cumsum(crudo == 0)
    c[1:, 1] = np.cumsum(crudo == 1)
    c[1:, 2] = np.cumsum(crudo == 2)
    fin = np.arange(1, len(crudo) + 1)
    n = c[fin] - c[inicio]
    wmin = np.where(n[:, 0] > 0, 0, np.where(n[:, 1] > 0, 1, 2)).tolist()
    wmax = np.where(n[:, 2] > 0, 2, np.where(n[:, 1] > 0, 1, 0)).tolist()
    salida = [0] * len(crudo)
    actual = int(crudo[0])
    for i in range(len(crudo)):
        if activo[i]:
            if wmin[i] > actual:
                actual = wmin[i]
            elif wmax[i] < actual:
                actual = wmax[i]
        salida[i] = actual
    return np.array(salida, np.int64)


def f1_de(conf):
    return f1_macro(conf)[0]


def f1_lote(conf):
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    den = conf.sum(-1) + conf.sum(-2)
    f = np.where(den > 0, 2.0 * tp / np.maximum(den, 1), 0.0)
    return f.mean(-1)


def f1_original(t, archivo, p1, p2, verdad, u1, u2):
    from fase_e import histeresis, por_segundo
    niveles, tiempos = {}, {}
    for v in np.unique(archivo):
        sel = np.flatnonzero(archivo == v)
        sel = sel[np.argsort(t[sel], kind="stable")]
        arriba = p1[sel] > u1
        crudo = arriba.astype(np.int64) + (arriba & (p2[sel] > u2)).astype(np.int64)
        tiempos[str(v)] = t[sel].astype(np.float64)
        niveles[str(v)] = histeresis(crudo, tiempos[str(v)], PERMANENCIA)
    return por_segundo(niveles, tiempos, verdad)


def cargar_salidas(ruta):
    z = np.load(ruta)
    return {k: z[k] for k in z.files}


def salidas_cap5():
    congeladas = np.load(os.path.join("runs_fuego", "salidas_congeladas", "validacion.npz"))
    base = {"t": congeladas["t"], "archivo": congeladas["archivo"]}
    salida = {}
    for m in ["cfc", "gru", "lstm"]:
        for s in SEMILLAS:
            if s <= 44:
                salida[(m, s)] = dict(base, p1=congeladas[f"{m}_s{s}__p1"], p2=congeladas[f"{m}_s{s}__p2"], tau=congeladas[f"{m}_s{s}__tau"])
            else:
                salida[(m, s)] = cargar_salidas(os.path.join("runs_fuego", "cap5", "semillas", f"{m}_s{s}", "salidas_validacion.npz"))
    for s in SEMILLAS:
        salida[("mamba", s)] = cargar_salidas(os.path.join("runs_fuego", "cap5", "mamba_busqueda", "B_lr0.003", f"mamba_s{s}", "salidas_validacion.npz"))
    return salida


def f1_cap5_registrado():
    cf = leer_json(os.path.join("resultados", "configuracion_final.json"))["corridas"]
    reg, epocas = {}, {}
    for m in ["cfc", "gru", "lstm"]:
        for s in SEMILLAS:
            if s <= 44:
                reg[(m, s)] = cf[f"{m}_s{s}"]["f1_final_validacion"]
                epocas[(m, s)] = cf[f"{m}_s{s}"]["mejor_epoca"]
            else:
                reg[(m, s)] = leer_json(os.path.join("runs_fuego", "cap5", "semillas", f"{m}_s{s}", "umbral.json"))["validacion_final"]["f1"]
                r = os.path.join("resultados", "cap5", "entrenamientos", "semillas", f"{m}_s{s}", "metricas.json")
                epocas[(m, s)] = leer_json(r).get("mejor_epoca") if os.path.exists(r) else None
    for s in SEMILLAS:
        reg[("mamba", s)] = leer_json(os.path.join("runs_fuego", "cap5", "mamba_busqueda", "B_lr0.003", f"mamba_s{s}", "umbral.json"))["validacion_final"]["f1"]
        r = os.path.join("resultados", "cap5", "entrenamientos", "mamba_busqueda", "B_lr0.003", f"mamba_s{s}", "metricas.json")
        epocas[("mamba", s)] = leer_json(r).get("mejor_epoca") if os.path.exists(r) else None
    return reg, epocas


def ensamble(lista):
    t, archivo = lista[0]["t"], lista[0]["archivo"]
    for d in lista[1:]:
        if not (np.array_equal(d["t"], t) and np.array_equal(d["archivo"], archivo)):
            raise SystemExit("las salidas de las semillas no estan alineadas")
    return {"t": t, "archivo": archivo, "p1": np.mean([d["p1"] for d in lista], 0), "p2": np.mean([d["p2"] for d in lista], 0),
            "tau": np.expm1(np.mean([np.log1p(d["tau"]) for d in lista], 0))}


def mae_tau(d, tau_real, tau_mascara):
    tv = (tau_mascara == 1) & (tau_real > 0)
    return float(np.abs(d["tau"][tv] - tau_real[tv]).mean())


def mejor_par(f1s, pares):
    d = np.abs(pares[:, 0] - 0.5) + np.abs(pares[:, 1] - 0.5)
    orden = np.lexsort((pares[:, 1], pares[:, 0], d, -np.round(f1s, 12)))
    return int(orden[0])


def pliegues_por_grupo(videos, particion, segundos, k, semilla, por_video=False):
    grupo = {r["archivo"]: (r["archivo"] if por_video else r["grupo_escena"]) for r in leer_csv(particion)}
    grupos = sorted({grupo[v] for v in videos})
    rng = np.random.default_rng(semilla)
    rng.shuffle(grupos)
    peso = {g: sum(segundos[i] for i, v in enumerate(videos) if grupo[v] == g) for g in grupos}
    carga, asignado = np.zeros(k), {}
    for g in sorted(grupos, key=lambda g: -peso[g]):
        f = int(np.argmin(carga))
        asignado[g] = f
        carga[f] += peso[g]
    return np.array([asignado[grupo[v]] for v in videos]), np.array([grupo[v] for v in videos]), carga.tolist()


def cv_umbrales(C, pliegue, pares, k):
    n_run = C.shape[0]
    fuera = np.zeros((n_run, C.shape[2], 3, 3), np.int64)
    elegidos = []
    for f in range(k):
        dentro = pliegue != f
        f1s = f1_lote(C[:, :, dentro].sum(2)).mean(0)
        j = mejor_par(f1s, pares)
        elegidos.append(pares[j].tolist())
        fuera[:, ~dentro] = C[:, j, ~dentro]
    return fuera, elegidos


def bootstrap_dif(conf_a, conf_b, grupos, n_boot, semilla):
    unicos, inv = np.unique(grupos, return_inverse=True)
    ga = np.zeros((conf_a.shape[0], len(unicos), 3, 3))
    gb = np.zeros((conf_b.shape[0], len(unicos), 3, 3))
    for i in range(len(grupos)):
        ga[:, inv[i]] += conf_a[:, i]
        gb[:, inv[i]] += conf_b[:, i]
    rng = np.random.default_rng(semilla)
    w = rng.multinomial(len(unicos), np.full(len(unicos), 1.0 / len(unicos)), size=n_boot).astype(float)
    fa = f1_lote(np.einsum("bg,rgij->brij", w, ga)).mean(1)
    fb = f1_lote(np.einsum("bg,rgij->brij", w, gb)).mean(1)
    d = fa - fb
    return {"media": float(d.mean()), "ic95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "prob_mayor_0": float((d > 0).mean())}


def suavizar(f1s):
    return [float(np.mean(f1s[max(0, e - 1):e + 2])) for e in range(len(f1s))]


def leer_historial(nombre):
    with open(os.path.join(SALIDA, "corridas", nombre, "historial.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tabla_configuraciones():
    filas = []
    for r in sorted(glob.glob(os.path.join(SALIDA, "corridas", "*", "metricas.json"))):
        m = leer_json(r)
        h = leer_historial(os.path.basename(os.path.dirname(r)))
        pe = np.array([float(x["perdida_ent"]) for x in h])
        filas.append({"corrida": os.path.basename(os.path.dirname(r)), "config": m["config"], "modelo": m["modelo"], "semilla": m["semilla"],
                      "lote": m["lote"], "tasa": m["tasa"], "unidades": m["unidades"], "factor_incipiente": m["factor_incipiente"],
                      "parametros": m["parametros"], "epocas_corridas": m["epocas_corridas"], "mejor_epoca": m["mejor_epoca"], "parada": m["parada"],
                      "f1_escena": m["f1_escena"], "f1_suavizado": m["f1_suavizado"], "f1_final": m["f1_final"],
                      "f1_controlado": m["f1_final_clase"][0], "f1_incipiente": m["f1_final_clase"][1], "f1_incontrolado": m["f1_final_clase"][2],
                      "kappa_final": m["kappa_final"], "mae_tau_s_mejor": float(h[m["mejor_epoca"] - 1]["mae_tau_s"]),
                      "epocas_perdida_ent_negativa": int((pe < 0).sum()), "s_total": m["s_total"]})
    return filas


def kendall():
    import torch
    filas = []
    for r in sorted(glob.glob(os.path.join(PESOS, "*", "mejor.pt"))):
        n = os.path.basename(os.path.dirname(r))
        ck = torch.load(r, map_location="cpu", weights_only=False)
        s = ck["modelo"]["log_var"].numpy().astype(float)
        h = leer_historial(n)[ck["epoca"] - 1]
        L = np.array([float(h["nivel_ent"]), float(h["riesgo_ent"]), float(h["tau_ent"])])
        term = np.exp(-s) * L + s
        filas.append({"corrida": n, "mejor_epoca": ck["epoca"], "s_nivel": s[0], "s_riesgo": s[1], "s_tau": s[2],
                      "perdida_nivel": L[0], "perdida_riesgo": L[1], "perdida_tau": L[2],
                      "termino_nivel": term[0], "termino_riesgo": term[1], "termino_tau": term[2],
                      "minimo_nivel": 1 + np.log(L[0]), "minimo_riesgo": 1 + np.log(L[1]), "minimo_tau": 1 + np.log(L[2]),
                      "perdida_ent_registrada": float(h["perdida_ent"])})
    return filas


def cap5_kendall():
    salida = []
    for r in sorted(glob.glob(os.path.join("resultados", "cap5", "entrenamientos", "**", "historial.csv"), recursive=True)):
        with open(r, encoding="utf-8") as f:
            pe = np.array([float(x["perdida_ent"]) for x in csv.DictReader(f)])
        salida.append({"corrida": os.path.relpath(os.path.dirname(r), os.path.join("resultados", "cap5", "entrenamientos")).replace("\\", "/"),
                       "epocas": len(pe), "epocas_negativas": int((pe < 0).sum()), "minimo": float(pe.min())})
    return salida


def tiempos(filas):
    s_total = sum(f["s_total"] for f in filas)
    m0 = os.path.join(SALIDA, "corridas", "gru_l32_t0.003_u64_f2_s42", "metricas.json")
    inicio = os.path.getmtime(m0) - leer_json(m0)["s_total"]
    fin = max(os.path.getmtime(r) for r in glob.glob(os.path.join(SALIDA, "corridas", "*", "metricas.json")))
    fallos = []
    if os.path.exists(os.path.join(SALIDA, "fallos.jsonl")):
        with open(os.path.join(SALIDA, "fallos.jsonl"), encoding="utf-8") as f:
            fallos = [json.loads(x) for x in f if x.strip()]
    return {"corridas": len(filas), "s_computo_suma": s_total, "h_computo_suma": s_total / 3600,
            "inicio": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(inicio)), "fin": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(fin)),
            "h_reloj": (fin - inicio) / 3600, "fallos": fallos}


def fmt(x, n=4):
    return "-" if x is None else f"{x:.{n}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--u_min", type=float, default=0.10)
    p.add_argument("--u_max", type=float, default=0.90)
    p.add_argument("--u_paso", type=float, default=0.05)
    p.add_argument("--pliegues", type=int, default=5)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--controles", type=int, default=6)
    p.add_argument("--salida", default=os.path.join(SALIDA, "analisis"))
    a = p.parse_args()
    t0 = time.time()
    os.makedirs(a.salida, exist_ok=True)

    eleccion = leer_json(os.path.join(SALIDA, "eleccion.json"))
    verdad = verdad_de(METAS_V2)
    verdad_v1 = verdad_de(METAS_V1)
    val = np.load(DATOS_VAL)
    tau_real, tau_mascara = val["tau"], val["tau_mascara"]
    n_ventanas = {"entrenamiento": int(len(np.load(DATOS_ENT)["ventanas"])), "validacion": int(len(val["ventanas"]))}

    salidas = {m: [cargar_salidas(os.path.join(PESOS, f"{eleccion[m]['config']}_s{s}", "salidas_validacion.npz")) for s in SEMILLAS] for m in MODELOS}
    base = salidas["gru"][0]
    ev = Evaluador(base["t"], base["archivo"], verdad)
    segundos = [len(verdad[v]) for v in ev.videos]
    print(f"validacion: {len(ev.videos)} videos con fuego, {sum(segundos)} segundos evaluados", flush=True)

    rng = np.random.default_rng(a.semilla)
    control = []
    pruebas = [(0.5, 0.5)] + [tuple(np.round(rng.uniform(0.1, 0.9, 2), 3)) for _ in range(a.controles - 1)]
    for m in MODELOS:
        for s, d in zip(SEMILLAS, salidas[m]):
            for u1, u2 in (pruebas if s == 42 else pruebas[:1]):
                r = f1_original(d["t"], d["archivo"], d["p1"], d["p2"], verdad, u1, u2)
                c = ev.confusiones(d["p1"], d["p2"], u1, u2).sum(0)
                control.append({"corrida": f"{eleccion[m]['config']}_s{s}", "u1": float(u1), "u2": float(u2), "igual": bool(np.array_equal(c, np.array(r["conf"]))),
                                "f1_original": r["f1"], "f1_rapido": f1_de(c)})
    if not all(c["igual"] for c in control):
        escribir_json(os.path.join(a.salida, "control_evaluador.json"), control)
        raise SystemExit("el evaluador rapido no coincide con fase_e; ver control_evaluador.json")
    for m in MODELOS:
        for s in SEMILLAS:
            mt = leer_json(os.path.join(SALIDA, "corridas", f"{eleccion[m]['config']}_s{s}", "metricas.json"))
            c = [x for x in control if x["corrida"] == f"{eleccion[m]['config']}_s{s}" and x["u1"] == 0.5 and x["u2"] == 0.5][0]
            if abs(c["f1_rapido"] - mt["f1_final"]) > 1e-12:
                raise SystemExit(f"f1 distinto al de metricas.json en {c['corrida']}")
    escribir_json(os.path.join(a.salida, "control_evaluador.json"), control)
    print(f"control: el evaluador rapido da la misma matriz que fase_e en {len(control)} casos y el mismo f1 que metricas.json", flush=True)

    U = np.round(np.arange(a.u_min, a.u_max + 1e-9, a.u_paso), 4)
    pares = np.array([(u1, u2) for u1 in U for u2 in U])
    j05 = int(np.flatnonzero((pares[:, 0] == 0.5) & (pares[:, 1] == 0.5))[0])
    ens = {m: ensamble(salidas[m]) for m in MODELOS}
    C, Ce = {}, {}
    for m in MODELOS:
        C[m] = np.stack([np.stack([ev.confusiones(d["p1"], d["p2"], u1, u2) for u1, u2 in pares]) for d in salidas[m]])
        Ce[m] = np.stack([ev.confusiones(ens[m]["p1"], ens[m]["p2"], u1, u2) for u1, u2 in pares])[None]
        print(f"rejilla de umbrales lista para {m} ({len(pares)} pares)", flush=True)

    pliegue, grupos, carga = pliegues_por_grupo(ev.videos, PARTICION, segundos, a.pliegues, a.semilla)
    pliegue_v, _, carga_v = pliegues_por_grupo(ev.videos, PARTICION, segundos, a.pliegues, a.semilla, por_video=True)
    seg_grupo = {}
    for g, s in zip(grupos, segundos):
        seg_grupo[g] = seg_grupo.get(g, 0) + s
    g_max = max(seg_grupo, key=seg_grupo.get)
    grupo_mayor = {"grupo_escena": g_max, "segundos": int(seg_grupo[g_max]), "fraccion": seg_grupo[g_max] / sum(segundos),
                   "videos": int(sum(1 for g in grupos if g == g_max))}
    resultados = {}
    for m in MODELOS:
        f1s = f1_lote(C[m].sum(2))
        f1e = f1_lote(Ce[m].sum(2))[0]
        por_semilla = []
        for i, s in enumerate(SEMILLAS):
            j = mejor_par(f1s[i], pares)
            por_semilla.append({"semilla": s, "f1_05": float(f1s[i, j05]), "u1": float(pares[j, 0]), "u2": float(pares[j, 1]), "f1_ajustado": float(f1s[i, j])})
        jc = mejor_par(f1s.mean(0), pares)
        je = mejor_par(f1e, pares)
        fuera_s, el_s = cv_umbrales(C[m], pliegue, pares, a.pliegues)
        fuera_e, el_e = cv_umbrales(Ce[m], pliegue, pares, a.pliegues)
        fuera_sv, el_sv = cv_umbrales(C[m], pliegue_v, pares, a.pliegues)
        fuera_ev, el_ev = cv_umbrales(Ce[m], pliegue_v, pares, a.pliegues)
        c05 = C[m][:, j05]
        e05 = Ce[m][:, j05]
        cv_sem = f1_lote(fuera_s.sum(1))
        cv_ens = float(f1_lote(fuera_e.sum(1))[0])
        conf_e05 = e05.sum(1)[0]
        resultados[m] = {
            "config": eleccion[m]["config"],
            "semillas_05": {"f1": f1s[:, j05].tolist(), "media": float(f1s[:, j05].mean()), "desv": float(f1s[:, j05].std()),
                            "f1_clase_media": np.mean([f1_macro(x)[1] for x in c05.sum(1)], 0).tolist()},
            "umbral_por_semilla": por_semilla,
            "umbral_comun": {"u1": float(pares[jc, 0]), "u2": float(pares[jc, 1]), "f1": f1s[:, jc].tolist(), "media": float(f1s[:, jc].mean()),
                             "desv": float(f1s[:, jc].std()), "f1_clase_media": np.mean([f1_macro(x)[1] for x in C[m][:, jc].sum(1)], 0).tolist()},
            "umbral_comun_cv": {"f1": cv_sem.tolist(), "media": float(cv_sem.mean()), "pares_por_pliegue": el_s,
                                "dif_contra_05": bootstrap_dif(fuera_s, c05, grupos, a.boot, a.semilla)},
            "ensamble_05": {"f1": float(f1e[j05]), "f1_clase": f1_macro(conf_e05)[1], "conf": conf_e05.tolist(),
                            "dif_contra_media_semillas": bootstrap_dif(e05, c05, grupos, a.boot, a.semilla)},
            "ensamble_ajustado": {"u1": float(pares[je, 0]), "u2": float(pares[je, 1]), "f1": float(f1e[je]),
                                  "f1_clase": f1_macro(Ce[m][0, je].sum(0))[1]},
            "ensamble_ajustado_cv": {"f1": cv_ens, "pares_por_pliegue": el_e, "dif_contra_media_semillas_05": bootstrap_dif(fuera_e, c05, grupos, a.boot, a.semilla)},
            "umbral_comun_cv_video": {"f1": f1_lote(fuera_sv.sum(1)).tolist(), "media": float(f1_lote(fuera_sv.sum(1)).mean()), "pares_por_pliegue": el_sv,
                                      "dif_contra_05": bootstrap_dif(fuera_sv, c05, grupos, a.boot, a.semilla)},
            "ensamble_ajustado_cv_video": {"f1": float(f1_lote(fuera_ev.sum(1))[0]), "pares_por_pliegue": el_ev,
                                           "dif_contra_media_semillas_05": bootstrap_dif(fuera_ev, c05, grupos, a.boot, a.semilla)},
            "mae_tau_s": {"semillas": [mae_tau(d, tau_real, tau_mascara) for d in salidas[m]], "ensamble": mae_tau(ens[m], tau_real, tau_mascara)},
        }
        r = resultados[m]
        print(f"{m}: semillas 0.5 {r['semillas_05']['media']:.4f} | umbral comun ({r['umbral_comun']['u1']:.2f}, {r['umbral_comun']['u2']:.2f}) "
              f"{r['umbral_comun']['media']:.4f} (cv grupo {r['umbral_comun_cv']['media']:.4f}, cv video {r['umbral_comun_cv_video']['media']:.4f}) | "
              f"ensamble 0.5 {r['ensamble_05']['f1']:.4f} | ensamble ajustado {r['ensamble_ajustado']['f1']:.4f} "
              f"(cv grupo {cv_ens:.4f}, cv video {r['ensamble_ajustado_cv_video']['f1']:.4f})", flush=True)

    registrado, epocas_cap5 = f1_cap5_registrado()
    c5 = salidas_cap5()
    ev_v1 = Evaluador(c5[("gru", 42)]["t"], c5[("gru", 42)]["archivo"], verdad_v1)
    control_cap5 = []
    cap5 = {}
    for m in MODELOS:
        f_v1, f_v2 = [], []
        for s in SEMILLAS:
            d = c5[(m, s)]
            e_v1 = ev_v1 if np.array_equal(d["archivo"], c5[("gru", 42)]["archivo"]) and np.array_equal(d["t"], c5[("gru", 42)]["t"]) else Evaluador(d["t"], d["archivo"], verdad_v1)
            e_v2 = ev if np.array_equal(d["archivo"], base["archivo"]) and np.array_equal(d["t"], base["t"]) else Evaluador(d["t"], d["archivo"], verdad)
            f_v1.append(f1_de(e_v1.confusiones(d["p1"], d["p2"], 0.5, 0.5).sum(0)))
            f_v2.append(f1_de(e_v2.confusiones(d["p1"], d["p2"], 0.5, 0.5).sum(0)))
            control_cap5.append({"corrida": f"{m}_s{s}", "registrado": registrado[(m, s)], "recalculado_metas_v1": f_v1[-1], "igual": abs(f_v1[-1] - registrado[(m, s)]) < 1e-9})
        e5 = ensamble([c5[(m, s)] for s in SEMILLAS])
        e_v2 = ev if np.array_equal(e5["archivo"], base["archivo"]) and np.array_equal(e5["t"], base["t"]) else Evaluador(e5["t"], e5["archivo"], verdad)
        cap5[m] = {"registrado": [registrado[(m, s)] for s in SEMILLAS], "registrado_media": float(np.mean([registrado[(m, s)] for s in SEMILLAS])),
                   "metas_v2": f_v2, "metas_v2_media": float(np.mean(f_v2)), "metas_v2_desv": float(np.std(f_v2)),
                   "ensamble_metas_v2": f1_de(e_v2.confusiones(e5["p1"], e5["p2"], 0.5, 0.5).sum(0)),
                   "mejor_epoca": [epocas_cap5[(m, s)] for s in SEMILLAS], "valor_dado_por_el_usuario": CAP5_REGISTRADO[m]}
    if not all(c["igual"] for c in control_cap5):
        escribir_json(os.path.join(a.salida, "control_cap5.json"), control_cap5)
        raise SystemExit("no se reproduce el f1 registrado del cap. 5; ver control_cap5.json")
    escribir_json(os.path.join(a.salida, "control_cap5.json"), control_cap5)
    print("control: el f1 registrado del cap. 5 se reproduce en las 20 corridas con las metas anteriores", flush=True)

    filas = tabla_configuraciones()
    with open(os.path.join(a.salida, "configuraciones.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        for x in filas:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()})

    epocas = {}
    for m in MODELOS:
        cfg = eleccion[m]["config"]
        ms = [leer_json(os.path.join(SALIDA, "corridas", f"{cfg}_s{s}", "metricas.json")) for s in SEMILLAS]
        mejores = [x["mejor_epoca"] for x in ms]
        curvas = [suavizar([float(h["f1_escena"]) for h in leer_historial(f"{cfg}_s{s}")]) for s in SEMILLAS]
        comun = min(len(c) for c in curvas)
        media = np.mean([c[:comun] for c in curvas], 0)
        lote = ms[0]["lote"]
        pasos_ent = ms[0]["pasos_por_epoca"]
        pasos_ev = int(np.ceil((n_ventanas["entrenamiento"] + n_ventanas["validacion"]) / lote))
        elegida = int(np.round(np.median(mejores)))
        epocas[m] = {"config": cfg, "mejor_epoca_por_semilla": dict(zip([str(s) for s in SEMILLAS], mejores)),
                     "epocas_corridas_por_semilla": dict(zip([str(s) for s in SEMILLAS], [x["epocas_corridas"] for x in ms])),
                     "mediana": float(np.median(mejores)), "media": float(np.mean(mejores)), "min": int(min(mejores)), "max": int(max(mejores)),
                     "epocas_elegidas": elegida, "regla": "mediana de la mejor epoca de las 5 semillas (f1 de escena suavizado con 3 epocas)",
                     "control_curva_media": {"epocas_comunes": comun, "argmax": int(np.argmax(media)) + 1, "f1_suavizado_medio_max": float(media.max()),
                                             "f1_suavizado_medio_en_elegida": float(media[elegida - 1]) if elegida <= comun else None},
                     "lote": lote, "pasos_por_epoca_entrenamiento": pasos_ent, "pasos_por_epoca_entrenamiento_validacion": pasos_ev,
                     "pasos_totales": elegida * pasos_ent, "epocas_mismos_pasos_entrenamiento_validacion": float(elegida * pasos_ent / pasos_ev),
                     "plan_tasa": "coseno con t_max = 120 epocas (como en el ajuste)"}
    escribir_json(os.path.join(SALIDA, "epocas_elegidas.json"), {"fecha": time.strftime("%Y-%m-%d"), "ventanas": n_ventanas, "modelos": epocas})

    kd = kendall()
    with open(os.path.join(a.salida, "perdida_kendall.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kd[0]))
        w.writeheader()
        for x in kd:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()})
    kc5 = cap5_kendall()
    tt = tiempos(filas)

    dif_metas = sorted(v for v in verdad if verdad_v1.get(v) != verdad[v])
    resumen = {"fecha": time.strftime("%Y-%m-%d"), "validacion": {"videos_con_fuego": len(ev.videos), "segundos": int(sum(segundos)),
               "grupos_escena": int(len(set(grupos))), "pliegues": a.pliegues, "segundos_por_pliegue": carga, "segundos_por_pliegue_video": carga_v,
               "grupo_mayor": grupo_mayor,
               "mismos_videos_que_cap5": sorted(verdad) == sorted(verdad_v1), "videos_con_metas_distintas_v1_v2": dif_metas},
               "rejilla_umbrales": {"u": U.tolist(), "pares": int(len(pares)), "desempate": "mas cerca de (0.5, 0.5)"},
               "eleccion": eleccion, "modelos": resultados, "cap5": cap5, "epocas": epocas, "tiempos": tt,
               "kendall_cap5": {"corridas": len(kc5), "con_epocas_negativas": sum(1 for x in kc5 if x["epocas_negativas"] > 0)}}
    escribir_json(os.path.join(a.salida, "resumen.json"), resumen)
    informe(resumen, filas, kd, kc5, os.path.join(SALIDA, "punto_control_3.md"))
    print(f"listo en {time.time() - t0:.0f} s: {os.path.join(SALIDA, 'punto_control_3.md')}", flush=True)


def informe(r, filas, kd, kc5, ruta):
    L = []
    L.append("# fase 3, paso 4: punto de control 3 (ajuste solo con validacion)")
    L.append("")
    L.append(f"fecha: {r['fecha']}. todo se mide en validacion (videos con fuego, f1 macro por segundo con histeresis de 2 s y referencia de la ia, metas v2). "
             "ninguna de las dos pruebas se uso ni se proceso. generado con `python resultados/v2/analisis_ajuste.py`.")
    L.append("")
    v = r["validacion"]
    L.append(f"validacion: {v['videos_con_fuego']} videos con fuego, {v['segundos']} segundos, {v['grupos_escena']} grupos de escena. "
             f"el grupo de escena {v['grupo_mayor']['grupo_escena']} ({v['grupo_mayor']['videos']} videos) tiene {v['grupo_mayor']['segundos']} segundos, "
             f"el {100 * v['grupo_mayor']['fraccion']:.0f} % de la validacion: el f1 de validacion depende mucho de ese grupo.")
    L.append("")
    L.append("## 1. f1 macro en validacion de cada configuracion (semilla 42, umbrales 0.5)")
    L.append("")
    L.append("| modelo | lote | tasa | unidades | factor inc. | parametros | mejor epoca / corridas | parada | f1 escena suav. | f1 final | f1 ctrl / inc / incontr. | min |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    elegidas = {r["eleccion"][m]["config"] for m in MODELOS}
    for m in MODELOS:
        sel = sorted([f for f in filas if f["modelo"] == m and f["semilla"] == 42], key=lambda f: -f["f1_final"])
        for f in sel:
            marca = (" **elegida**" if f["config"] in elegidas else "") + (" (cap. 5)" if es_cap5(f["config"]) else "")
            L.append(f"| {m}{marca} | {f['lote']} | {f['tasa']:g} | {f['unidades']} | {f['factor_incipiente']:g} | {f['parametros']} | "
                     f"{f['mejor_epoca']} / {f['epocas_corridas']} | {f['parada']} | {f['f1_suavizado']:.4f} | {f['f1_final']:.4f} | "
                     f"{f['f1_controlado']:.3f} / {f['f1_incipiente']:.3f} / {f['f1_incontrolado']:.3f} | {f['s_total'] / 60:.1f} |")
    L.append("")
    L.append("regla de eleccion: mayor f1 final con la semilla 42 (desempate: f1 suavizado y luego menos parametros).")
    L.append("")
    L.append("## 2. configuracion elegida, 5 semillas, umbrales y ensamble")
    L.append("")
    L.append("| modelo | configuracion | 5 semillas, 0.5 | umbral comun (u1, u2) | 5 semillas, umbral comun | umbral comun, cv grupo / cv video | ensamble, 0.5 | ensamble ajustado (u1, u2) | ensamble ajustado, cv grupo / cv video |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in MODELOS:
        x = r["modelos"][m]
        L.append(f"| {m} | `{x['config']}` | {x['semillas_05']['media']:.4f} +- {x['semillas_05']['desv']:.4f} | ({x['umbral_comun']['u1']:.2f}, {x['umbral_comun']['u2']:.2f}) | "
                 f"{x['umbral_comun']['media']:.4f} +- {x['umbral_comun']['desv']:.4f} | {x['umbral_comun_cv']['media']:.4f} / {x['umbral_comun_cv_video']['media']:.4f} | "
                 f"{x['ensamble_05']['f1']:.4f} | ({x['ensamble_ajustado']['u1']:.2f}, {x['ensamble_ajustado']['u2']:.2f}) {x['ensamble_ajustado']['f1']:.4f} | "
                 f"{x['ensamble_ajustado_cv']['f1']:.4f} / {x['ensamble_ajustado_cv_video']['f1']:.4f} |")
    L.append("")
    L.append("- 0.5: umbrales de corte de coral 0.5 y 0.5 (los del cap. 5). media +- desviacion de las 5 semillas.")
    L.append(f"- umbral comun: un par (u1, u2) por modelo que maximiza la media del f1 de las 5 semillas, rejilla de {r['rejilla_umbrales']['u'][0]:.2f} a "
             f"{r['rejilla_umbrales']['u'][-1]:.2f} con paso {r['rejilla_umbrales']['u'][1] - r['rejilla_umbrales']['u'][0]:.2f} ({r['rejilla_umbrales']['pares']} pares). "
             "es optimista porque se ajusta y se mide en los mismos videos.")
    L.append(f"- cv grupo: el mismo ajuste con validacion cruzada por grupos de escena ({v['pliegues']} pliegues): el par se elige con 4 pliegues y se aplica al que queda fuera; "
             "es la estimacion honesta de lo que aporta ajustar los umbrales. segundos por pliegue: "
             f"{', '.join(f'{x:.0f}' for x in v['segundos_por_pliegue'])} (el grupo mayor queda solo en un pliegue).")
    L.append(f"- cv video: lo mismo con pliegues por video, balanceados por segundos ({', '.join(f'{x:.0f}' for x in v['segundos_por_pliegue_video'])}); "
             "es menos estricta (videos del mismo grupo pueden quedar a los dos lados) y sirve de control.")
    L.append("- ensamble: promedio de p1 y p2 de las 5 semillas por fotograma.")
    L.append("")
    L.append("### diferencias con intervalo (bootstrap por grupos de escena, 2000 remuestreos)")
    L.append("")
    L.append("| modelo | umbral comun (cv grupo) - 0.5 | umbral comun (cv video) - 0.5 | ensamble 0.5 - media de semillas 0.5 | ensamble ajustado (cv grupo) - media de semillas 0.5 | ensamble ajustado (cv video) - media de semillas 0.5 |")
    L.append("|---|---|---|---|---|---|")
    for m in MODELOS:
        x = r["modelos"][m]
        cel = []
        for d in (x["umbral_comun_cv"]["dif_contra_05"], x["umbral_comun_cv_video"]["dif_contra_05"], x["ensamble_05"]["dif_contra_media_semillas"],
                  x["ensamble_ajustado_cv"]["dif_contra_media_semillas_05"], x["ensamble_ajustado_cv_video"]["dif_contra_media_semillas_05"]):
            cel.append(f"{d['media']:+.4f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}], p(>0) {d['prob_mayor_0']:.2f}")
        L.append(f"| {m} | " + " | ".join(cel) + " |")
    L.append("")
    L.append("### f1 por clase (media de las 5 semillas)")
    L.append("")
    L.append("| modelo | 0.5: ctrl / inc / incontr. | umbral comun: ctrl / inc / incontr. | ensamble 0.5: ctrl / inc / incontr. |")
    L.append("|---|---|---|---|")
    for m in MODELOS:
        x = r["modelos"][m]
        a, b, c = x["semillas_05"]["f1_clase_media"], x["umbral_comun"]["f1_clase_media"], x["ensamble_05"]["f1_clase"]
        L.append(f"| {m} | {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f} | {b[0]:.3f} / {b[1]:.3f} / {b[2]:.3f} | {c[0]:.3f} / {c[1]:.3f} / {c[2]:.3f} |")
    L.append("")
    L.append("### umbral elegido por semilla (ajuste dentro de validacion)")
    L.append("")
    L.append("| modelo | " + " | ".join(f"s{s}" for s in SEMILLAS) + " |")
    L.append("|---|" + "---|" * len(SEMILLAS))
    for m in MODELOS:
        x = r["modelos"][m]
        L.append(f"| {m} | " + " | ".join(f"({u['u1']:.2f}, {u['u2']:.2f}) {u['f1_05']:.3f} -> {u['f1_ajustado']:.3f}" for u in x["umbral_por_semilla"]) + " |")
    L.append("")
    L.append("## 3. epocas elegidas (para el paso 5)")
    L.append("")
    L.append("| modelo | mejor epoca por semilla (42..46) | mediana | elegida | control: argmax de la curva media | pasos por epoca (ent. / ent.+val.) | epocas con los mismos pasos | cap. 5: mejor epoca (60 fijas) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in MODELOS:
        e = r["epocas"][m]
        L.append(f"| {m} | {', '.join(str(x) for x in e['mejor_epoca_por_semilla'].values())} | {e['mediana']:g} | {e['epocas_elegidas']} | "
                 f"{e['control_curva_media']['argmax']} (de {e['control_curva_media']['epocas_comunes']} comunes) | {e['pasos_por_epoca_entrenamiento']} / "
                 f"{e['pasos_por_epoca_entrenamiento_validacion']} | {e['epocas_mismos_pasos_entrenamiento_validacion']:.1f} | "
                 f"{', '.join(str(x) for x in r['cap5'][m]['mejor_epoca'])} |")
    L.append("")
    L.append("guardado en `resultados/v2/ajuste/epocas_elegidas.json`. regla: mediana de la mejor epoca de las 5 semillas. "
             "la curva media solo se puede comparar hasta la epoca en que paro la semilla mas corta (parada temprana).")
    L.append("")
    L.append("## 4. comparacion con el cap. 5 (validacion, umbrales 0.5)")
    L.append("")
    L.append("| modelo | cap. 5 registrado (media 5 semillas) | cap. 5 con metas v2 | cap. 5 ensamble, metas v2 | v2 elegida, 5 semillas | v2 ensamble 0.5 | v2 umbral comun (cv grupo) | v2 - cap. 5 (metas v2) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in MODELOS:
        c, x = r["cap5"][m], r["modelos"][m]
        L.append(f"| {m} | {c['registrado_media']:.4f} | {c['metas_v2_media']:.4f} +- {c['metas_v2_desv']:.4f} | {c['ensamble_metas_v2']:.4f} | "
                 f"{x['semillas_05']['media']:.4f} +- {x['semillas_05']['desv']:.4f} | {x['ensamble_05']['f1']:.4f} | {x['umbral_comun_cv']['media']:.4f} | "
                 f"{x['semillas_05']['media'] - c['metas_v2_media']:+.4f} |")
    L.append("")
    L.append("- cap. 5 registrado: el valor de `configuracion_final.json` y de `umbral.json` (mamba: `mamba_busqueda/B_lr0.003`); se reproduce exacto en las 20 corridas con las metas anteriores (`analisis/control_cap5.json`).")
    L.append(f"- cap. 5 con metas v2: las mismas salidas congeladas del cap. 5 medidas con las metas de validacion v2 ({len(v['videos_con_metas_distintas_v1_v2'])} videos "
             f"tienen segundos de referencia distintos entre v1 y v2: {', '.join(v['videos_con_metas_distintas_v1_v2'])}). es la comparacion justa.")
    L.append(f"- mismos videos de validacion con fuego que en el cap. 5: {'si' if v['mismos_videos_que_cap5'] else 'no'}; cambia el conjunto de entrenamiento (particion v2).")
    L.append("")
    L.append("## 5. error del tiempo al peligro (mae en s, validacion, fotogramas con tau valido)")
    L.append("")
    L.append("| modelo | semillas 42..46 | ensamble (media en log(1 + tau)) |")
    L.append("|---|---|---|")
    for m in MODELOS:
        x = r["modelos"][m]["mae_tau_s"]
        L.append(f"| {m} | {', '.join(f'{y:.1f}' for y in x['semillas'])} | {x['ensamble']:.1f} |")
    L.append("")
    L.append("## 6. perdida de entrenamiento negativa (ponderacion de kendall)")
    L.append("")
    L.append("la perdida total es `sum_i exp(-s_i) L_i + s_i` con `s_i = log_var` aprendido (nivel, riesgo, tau). para cada tarea el minimo en `s_i` es `1 + ln L_i` "
             "(con `s_i = ln L_i`), que es negativo cuando `L_i < 1/e = 0.368`. no es un error: el termino `s_i` no tiene cota inferior.")
    L.append("")
    por_m = ", ".join(f"{m} {sum(1 for f in filas if f['modelo'] == m and f['epocas_perdida_ent_negativa'] > 0)} de {sum(1 for f in filas if f['modelo'] == m)}" for m in MODELOS)
    def modelo_c5(c):
        return os.path.basename(c).split("_")[0]
    por_c5 = ", ".join(f"{m} {sum(1 for x in kc5 if modelo_c5(x['corrida']) == m and x['epocas_negativas'] > 0)} de {sum(1 for x in kc5 if modelo_c5(x['corrida']) == m)}"
                       for m in MODELOS)
    L.append(f"- corridas del ajuste con al menos una epoca de perdida de entrenamiento negativa: {por_m}. "
             f"historiales del cap. 5 con epocas negativas: {por_c5}.")
    neg_kd = [x for x in kd if x["perdida_ent_registrada"] < 0]
    min_term = {k: sum(1 for x in kd if min(("nivel", "riesgo", "tau"), key=lambda n: x[f"termino_{n}"]) == k) for k in ("nivel", "riesgo", "tau")}
    rr = [x["perdida_riesgo"] for x in kd if not x["corrida"].startswith("cfc")]
    L.append(f"- en la mejor epoca de las {len(kd)} corridas, el termino mas bajo es el de riesgo en {min_term['riesgo']}, el de nivel en {min_term['nivel']} y el de tau en {min_term['tau']}. "
             f"la perdida de riesgo de entrenamiento en esa epoca va de {min(rr):.3f} a {max(rr):.3f} en gru, lstm y mamba (cfc: "
             f"{min(x['perdida_riesgo'] for x in kd if x['corrida'].startswith('cfc')):.3f} a {max(x['perdida_riesgo'] for x in kd if x['corrida'].startswith('cfc')):.3f}). "
             f"corridas con la perdida total negativa en la mejor epoca: {len(neg_kd)}. detalle en `analisis/perdida_kendall.csv`.")
    L.append("- no cambia ninguna decision: la epoca se elige con el f1 de escena de validacion y la configuracion con el f1 final de validacion; el valor de la perdida no se usa.")
    L.append("")
    t = r["tiempos"]
    L.append("## 7. tiempo total")
    L.append("")
    L.append(f"- {t['corridas']} corridas (27 de la rejilla con la semilla 42 y 16 de las semillas 43 a 46): {t['h_computo_suma']:.2f} h de computo (suma de `s_total`).")
    L.append(f"- reloj: de {t['inicio']} a {t['fin']} = {t['h_reloj']:.2f} h, incluida la pausa del primer fallo y el relanzamiento.")
    L.append(f"- fallos: {len(t['fallos'])} (" + "; ".join(f"{x['corrida']} intento {x['intento']} codigo {x['codigo']}" for x in t["fallos"]) + "); en los dos la corrida se repitio desde la epoca 1 y termino bien.")
    L.append("")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def es_cap5(nombre):
    cap5 = {"cfc_l32_t0.001_u64_f1", "gru_l32_t0.003_u64_f2", "lstm_l32_t0.001_u64_f1", "mamba_l32_t0.003_u64_f2"}
    return nombre in cap5


if __name__ == "__main__":
    main()
