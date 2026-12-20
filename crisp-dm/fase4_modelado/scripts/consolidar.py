"""Consolida las salidas de la fase 4 (A, B, C × 5 rondas + referencia publicada).
Escribe resultados/tabla_rondas.csv, resultados/resumen_configuraciones.csv y resultados/RESULTADOS-FASE-4.md."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef

AQUI = Path(__file__).resolve().parent
SAL, RES = AQUI / "salidas", AQUI / "resultados"
RES.mkdir(exist_ok=True)
CLASES = ["roya", "minador", "phoma", "cercospora"]

filas = []
for f in sorted(SAL.glob("*/salida/resumen_*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    fila = dict(config=r["config"], particion=r["particion"], epocas=r["epocas"], minutos=round(r["min_entrenamiento"], 1),
                n_prueba=r["n"]["prueba"], mAP50=r["por_lesion"]["mAP50"], mAP50_95=r["por_lesion"]["mAP50_95"])
    for u, nom in [("umbral_025", "025"), ("umbral_validacion", "val")]:
        h = r["por_hoja"][u]
        fila[f"mcc_prom_{nom}"] = h["mcc_promedio"]
        for c in CLASES:
            for m in ["mcc", "recall", "precision"]:
                fila[f"{c}_{m}_{nom}"] = h["por_clase"][c][m]
            if nom == "val": fila[f"{c}_umbral_val"] = h["por_clase"][c]["umbral"]
    filas.append(fila)
T = pd.DataFrame(filas).sort_values(["particion", "config"])
T.to_csv(RES / "tabla_rondas.csv", index=False)

cv = T[T.particion.str.startswith("ronda")]
cols = ["mcc_prom_025", "mcc_prom_val", "mAP50", "mAP50_95", "minutos", "epocas"] + \
       [f"{c}_mcc_025" for c in CLASES] + [f"{c}_mcc_val" for c in CLASES] + ["roya_recall_025", "roya_precision_025"]
agg = cv.groupby("config")[cols].agg(["mean", "std", "count"])
agg.to_csv(RES / "resumen_configuraciones.csv")

# MCC agrupado: cada hoja está en prueba exactamente una vez a lo largo de las 5 rondas → se juntan las 5 pruebas
def agrupado(cfg):
    partes = []
    for k in range(5):
        p = SAL / f"{cfg.lower()}-ronda{k}" / "salida" / f"puntajes_prueba_{cfg}_ronda{k}.csv"
        if p.exists(): partes.append(pd.read_csv(p))
    if not partes: return None, 0
    D = pd.concat(partes)
    out = {c: matthews_corrcoef(D[c].astype(int), (D[f"s_{c}"] >= 0.25).astype(int)) for c in CLASES}
    out["promedio"] = float(np.mean([out[c] for c in CLASES]))
    return out, len(partes)

L = ["# Fase 4 — resultados consolidados", "",
     f"Generado por `consolidar.py`. Corridas disponibles: {len(T)} ({', '.join(T.config + ':' + T.particion)}).", ""]
L += ["## Por configuración (5 rondas de nuestra partición, media ± desv. estándar)", "",
      "| Config. | Rondas | MCC prom. hoja (0,25) | MCC prom. hoja (umbral val.) | Roya | Minador | Phoma | Cercospora | mAP50 lesión | Min. entren. |",
      "|---|---|---|---|---|---|---|---|---|---|"]
fmt = lambda s: f"{s['mean']:.3f} ± {s['std']:.3f}" if s["count"] > 1 else f"{s['mean']:.3f}"
for cfg in sorted(cv.config.unique()):
    a = agg.loc[cfg]
    L.append(f"| {cfg} | {int(a[('mcc_prom_025', 'count')])} | {fmt(a['mcc_prom_025'])} | {fmt(a['mcc_prom_val'])} | " +
             " | ".join(fmt(a[f'{c}_mcc_025']) for c in CLASES) + f" | {fmt(a['mAP50'])} | {a[('minutos', 'mean')]:.0f} |")
L += ["", "## MCC agrupado (todas las hojas de prueba de las rondas disponibles, umbral 0,25)", "",
      "| Config. | Rondas | Roya | Minador | Phoma | Cercospora | Promedio |", "|---|---|---|---|---|---|---|"]
for cfg in sorted(cv.config.unique()):
    g, n = agrupado(cfg)
    if g: L.append(f"| {cfg} | {n} | " + " | ".join(f"{g[c]:.3f}" for c in CLASES) + f" | {g['promedio']:.3f} |")
L += ["", "## Por ronda", "", "| Config. | Partición | MCC prom. (0,25) | MCC prom. (val.) | Roya | Minador | Phoma | Cercospora | mAP50 | Épocas | Min. |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in T.iterrows():
    L.append(f"| {r.config} | {r.particion} | {r.mcc_prom_025:.3f} | {r.mcc_prom_val:.3f} | " +
             " | ".join(f"{r[f'{c}_mcc_025']:.3f}" for c in CLASES) + f" | {r.mAP50:.3f} | {r.epocas} | {r.minutos:.0f} |")
L += ["", "Criterios de éxito (propuesta §3.5): MCC promedio ≥ 0,60; ≥ 0,50 por clase; roya MCC ≥ 0,70, recall ≥ 0,90, precisión ≥ 0,80."]
(RES / "RESULTADOS-FASE-4.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
