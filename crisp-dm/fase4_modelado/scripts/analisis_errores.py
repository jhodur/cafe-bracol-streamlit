"""Análisis de errores por hoja de cercospora y phoma (fase 4). Junta las 5 pruebas de cada configuración (1.744 hojas)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score, average_precision_score

AQUI = Path(__file__).resolve().parent
DS = AQUI.parents[2] / "datos" / "bracol-preparado-v2"
C = ["roya", "minador", "phoma", "cercospora"]
U = 0.25

def prueba(cfg):
    return pd.concat(pd.read_csv(AQUI / f"salidas/{cfg.lower()}-ronda{k}/salida/puntajes_prueba_{cfg}_ronda{k}.csv") for k in range(5))

# Cajas por hoja: número y tamaño (px en la imagen original 2048×1024)
filas = []
for f in (DS / "labels").glob("*.txt"):
    for l in f.read_text().split("\n"):
        if l.strip():
            c, x, y, w, h = map(float, l.split()[:5])
            filas.append((f.stem + ".jpg", C[int(c)], w * 2048, h * 1024))
K = pd.DataFrame(filas, columns=["archivo", "clase", "w", "h"]); K["lado"] = np.sqrt(K.w * K.h)

D = {cfg: prueba(cfg) for cfg in "ABCD"}
out = []
p = lambda *a: out.append(" ".join(str(x) for x in a))

p("## 1. ¿Problema de umbral o de separación? (B, 1.744 hojas)")
B = D["B"]
for c in C:
    y, s = B[c], B[f"s_{c}"]
    mejores = max((matthews_corrcoef(y, s >= t), t) for t in np.arange(0.02, 0.9, 0.01))
    p(f"{c:11s} n+={y.sum():4d}  AUC={roc_auc_score(y, s):.3f}  AP={average_precision_score(y, s):.3f}  "
      f"MCC@0,25={matthews_corrcoef(y, s >= U):.3f}  MCC óptimo (oráculo)={mejores[0]:.3f} en {mejores[1]:.2f}")

for obj in ["cercospora", "phoma"]:
    p(f"\n## 2. {obj.upper()} — de dónde vienen los errores (B)")
    y, yh = B[obj] == 1, B[f"s_{obj}"] >= U
    otras = [c for c in C if c != obj]
    pos = B[y]
    p(f"Hojas con {obj}: {len(pos)}; detectadas {int(yh[y].sum())}; perdidas (FN) {int((y & ~yh).sum())}")
    sola = pos[otras].sum(axis=1) == 0
    p(f"  {obj} sola: {sola.sum()} hojas, recall {yh[y][sola.values].mean():.2f} · acompañada: {(~sola).sum()} hojas, recall {yh[y][~sola.values].mean():.2f}")
    for o in otras:
        m = pos[o] == 1
        if m.sum(): p(f"    con {o}: {m.sum()} hojas, recall {yh[y][m.values].mean():.2f}")
    fn = B[y & ~yh]
    p(f"  En las FN, qué predice el modelo con confianza ≥ 0,25: " +
      ", ".join(f"{o} {(fn[f's_{o}'] >= U).mean():.0%} (real {fn[o].mean():.0%})" for o in otras) +
      f"; nada {((fn[[f's_{o}' for o in C]] >= U).sum(axis=1) == 0).mean():.0%}")
    p(f"  Confianza de {obj} en las FN: mediana {fn[f's_{obj}'].median():.2f}; 0 (ni una caja ≥ 0,01) en {(fn[f's_{obj}'] == 0).mean():.0%}")
    fp = B[~y & yh]
    p(f"  Falsos positivos: {len(fp)} hojas; sus etiquetas reales: " +
      ", ".join(f"{o} {fp[o].mean():.0%}" for o in otras) + f"; sana {(fp[C].sum(axis=1) == 0).mean():.0%}")
    # tamaño y número de lesiones: detectadas vs perdidas
    k = K[K.clase == obj].groupby("archivo").agg(n=("lado", "size"), lado_med=("lado", "median"))
    t = pos.set_index("archivo").join(k); t["det"] = yh[y].values
    for nom, g in t.groupby("det"):
        p(f"  {'detectadas' if nom else 'perdidas  '}: lesiones/hoja mediana {g.n.median():.0f} (1 sola lesión en {(g.n == 1).mean():.0%}), lado mediano {g.lado_med.median():.0f} px")

p("\n## 3. ¿Fallan las mismas hojas en A, B y C? (hojas difíciles)")
for obj in ["cercospora", "phoma"]:
    M = pd.DataFrame({cfg: D[cfg].set_index("id_hoja")[f"s_{obj}"] >= U for cfg in "ABCD"})
    y = D["A"].set_index("id_hoja")[obj] == 1
    fnn = (~M[y]).sum(axis=1); fpp = M[~y].sum(axis=1)
    p(f"{obj}: FN en las 3 config. {int((fnn == 3).sum())}, en 1-2 {int(((fnn > 0) & (fnn < 3)).sum())}, en ninguna {int((fnn == 0).sum())} · "
      f"FP en las 3 {int((fpp == 3).sum())}, en 1-2 {int(((fpp > 0) & (fpp < 3)).sum())}")
    pd.Series(fnn[fnn == 3].index).to_csv(AQUI / f"resultados/fn_persistentes_{obj}.csv", index=False, header=["id_hoja"])
    pd.Series(fpp[fpp == 3].index).to_csv(AQUI / f"resultados/fp_persistentes_{obj}.csv", index=False, header=["id_hoja"])

p("\n## 4. Datos de entrenamiento por clase (lesiones y tamaño)")
g = K.groupby("clase").agg(lesiones=("lado", "size"), hojas=("archivo", "nunique"), lado_med=("lado", "median"))
g["lesiones_por_hoja"] = g.lesiones / g.hojas
p(g.round(1).to_string())
texto = "\n".join(out)
(AQUI / "resultados/analisis_errores.txt").write_text(texto, encoding="utf-8")
print(texto)
