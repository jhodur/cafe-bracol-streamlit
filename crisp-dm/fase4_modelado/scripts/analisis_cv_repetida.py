"""Validación cruzada repetida 10×5 (fase 4): junta todas las corridas disponibles y aplica Friedman + Nemenyi.

Fuentes (cada trabajo = configuración × repetición × pliegue):
  salidas/<c>-ronda<k>/salida/resumen_*.json     repetición 0 (semilla 42), Kaggle cuenta 1
  salidas/<c>-r<r>k<k>/salida/resumen_*.json     repeticiones 1..9, Kaggle cuenta 1
  externos/*.jsonl                               líneas RESUMEN_JSON copiadas de los registros de Colab y de Kaggle cuenta 2
Unidad de análisis: MCC promedio por hoja (umbral 0,25) de cada configuración, promediado sobre los 5 pliegues de una
repetición. Bloques del Friedman = repeticiones completas (las 5 particiones presentes para todas las configuraciones comparadas).
Escribe resultados/cv_repetida_trabajos.csv, cv_repetida_por_repeticion.csv, CV-REPETIDA.md y nemenyi_cd.png."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).resolve().parent
SAL, EXT, RES = AQUI / "salidas", AQUI / "externos", AQUI / "resultados"
RES.mkdir(exist_ok=True)
CLASES = ["roya", "minador", "phoma", "cercospora"]
CONFIGS = sys.argv[1] if len(sys.argv) > 1 else "ABC"


def fila(tag, ph, origen, epocas=None, gpu=None):
    cfg, part = tag.split("_", 1)
    m = re.fullmatch(r"ronda(\d)", part) or re.fullmatch(r"r(\d)k(\d)", part)
    if not m: return None
    rep, k = (0, int(m.group(1))) if part.startswith("ronda") else (int(m.group(1)), int(m.group(2)))
    f = dict(config=cfg, rep=rep, k=k, origen=origen, epocas=epocas, gpu=gpu,
             mcc=ph["umbral_025"]["mcc_promedio"], mcc_val=ph["umbral_validacion"]["mcc_promedio"])
    for c in CLASES: f[f"mcc_{c}"] = ph["umbral_025"]["por_clase"][c]["mcc"]
    return f


filas = []
for p in sorted(SAL.glob("*/salida/resumen_*.json")):
    r = json.loads(p.read_text(encoding="utf-8"))
    f = fila(r["tag"], r["por_hoja"], "kaggle1", r["epocas"], r.get("gpu"))
    if f: filas.append(f)
for p in sorted(EXT.glob("*.jsonl")):
    for l in p.read_text(encoding="utf-8").splitlines():
        l = l.strip()
        if not l: continue
        r = json.loads(l[l.index("{"):])
        f = fila(r["tag"], r["por_hoja"], p.stem, r.get("epocas"), r.get("gpu"))
        if f: filas.append(f)
T = pd.DataFrame(filas)
# Duplicados (mismo trabajo en dos plataformas): se conserva el primero y se informa la diferencia
dup = T[T.duplicated(["config", "rep", "k"], keep=False)].sort_values(["config", "rep", "k"])
T = T.drop_duplicates(["config", "rep", "k"], keep="first").sort_values(["rep", "k", "config"])
T.to_csv(RES / "cv_repetida_trabajos.csv", index=False)

# Por repetición: solo repeticiones con los 5 pliegues de la configuración
g = T.groupby(["rep", "config"]).agg(n=("k", "nunique"), mcc=("mcc", "mean"), mcc_val=("mcc_val", "mean"),
                                     **{f"mcc_{c}": (f"mcc_{c}", "mean") for c in CLASES}).reset_index()
g.to_csv(RES / "cv_repetida_por_repeticion.csv", index=False)
comp = g[g.n == 5]
M = comp.pivot(index="rep", columns="config", values="mcc")
cols = [c for c in CONFIGS if c in M.columns]
B = M[cols].dropna()          # bloques: repeticiones completas para TODAS las configuraciones comparadas
N, K = B.shape

L = ["# Validación cruzada repetida 10×5 — Friedman + Nemenyi", "",
     f"Generado por `analisis_cv_repetida.py {CONFIGS}`. Trabajos leídos: {len(T)} "
     f"({', '.join(f'{c}: {int((T.config == c).sum())}' for c in sorted(T.config.unique()))}).", "",
     "## MCC promedio por hoja (umbral 0,25), media de los 5 pliegues de cada repetición", "",
     "| Repetición | Semilla | " + " | ".join(sorted(M.columns)) + " |", "|---|---|" + "---|" * len(M.columns)]
for rep, r in M.iterrows():
    L.append(f"| {rep} | {42 + 100 * rep} | " + " | ".join("—" if pd.isna(r[c]) else f"{r[c]:.3f}" for c in sorted(M.columns)) + " |")
parc = g[g.n < 5]
if len(parc):
    L += ["", "Repeticiones incompletas (no entran al Friedman): " +
          ", ".join(f"{r.config} r{r.rep} ({r.n}/5)" for r in parc.itertuples()) + "."]

res = {}
if N >= 2 and K >= 3:
    chi, p = stats.friedmanchisquare(*[B[c].values for c in cols])
    R = B.rank(axis=1, ascending=False)          # rango 1 = mejor MCC
    Rm = R.mean()
    # Iman-Davenport (corrección menos conservadora, Demšar 2006)
    FF = (N - 1) * chi / (N * (K - 1) - chi) if N * (K - 1) != chi else np.inf
    pFF = 1 - stats.f.cdf(FF, K - 1, (K - 1) * (N - 1))
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728}[K]            # q_0,05 de Nemenyi (Demšar 2006, tabla 5a)
    CD = q * np.sqrt(K * (K + 1) / (6 * N))
    res = dict(N=N, K=K, chi2=chi, p=p, FF=FF, pFF=pFF, CD=CD, rangos=Rm.to_dict())
    L += ["", f"## Friedman sobre {N} repeticiones completas × {K} configuraciones ({', '.join(cols)})", "",
          f"- χ²_F = {chi:.3f}, gl = {K - 1}, **p = {p:.4f}**",
          f"- Iman-Davenport: F_F = {FF:.3f} (gl {K - 1}, {(K - 1) * (N - 1)}), p = {pFF:.4f}",
          "- Rangos promedio (1 = mejor): " + " · ".join(f"{c} {Rm[c]:.2f}" for c in cols),
          ]
    POST = pFF < 0.05                            # Nemenyi solo si Friedman (Iman-Davenport) rechaza H0 (Demšar 2006)
    res["nemenyi_aplicado"] = bool(POST)
    if POST:
        L += [f"- Se rechaza H0 → post-hoc de Nemenyi: diferencia crítica CD = {CD:.3f} (α = 0,05, q = {q})", "",
              "| Par | |ΔR| | ¿Supera CD? | Δ MCC medio |", "|---|---|---|---|"]
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                d = abs(Rm[a] - Rm[b])
                L.append(f"| {a}–{b} | {d:.2f} | {'sí' if d > CD else 'no'} | {B[a].mean() - B[b].mean():+.3f} |")
    else:
        L += ["- **No se rechaza H0** (α = 0,05): no hay evidencia de diferencias entre configuraciones; "
              "el post-hoc de Nemenyi no se aplica (Demšar 2006). Se reportan solo los rangos promedio.", "",
              "| Par | Δ rango | Δ MCC medio (descriptivo) |", "|---|---|---|"]
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                L.append(f"| {a}–{b} | {abs(Rm[a] - Rm[b]):.2f} | {B[a].mean() - B[b].mean():+.3f} |")
    # t remuestreada corregida (Nadeau & Bengio 2003) por pares, sobre los 5·N pliegues de las repeticiones completas;
    # rho = n_prueba / n_entrenamiento = 1/4 en 5 pliegues. Corrección de Holm por comparaciones múltiples.
    Pk = T[T.rep.isin(B.index)].pivot_table(index=["rep", "k"], columns="config", values="mcc")
    pares, rho = [], 1 / 4
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            d = (Pk[a] - Pk[b]).dropna().values; n = len(d)
            t = d.mean() / np.sqrt((1 / n + rho) * d.var(ddof=1))
            pares.append(dict(par=f"{a}–{b}", n=n, dif=d.mean(), t=t, p=2 * stats.t.sf(abs(t), n - 1)))
    orden, prev = np.argsort([x["p"] for x in pares]), 0
    for j, idx in enumerate(orden):
        prev = max(prev, min(1, (len(pares) - j) * pares[idx]["p"])); pares[idx]["p_holm"] = prev
    res["t_corregida"] = pares
    L += ["", f"## t remuestreada corregida (Nadeau & Bengio 2003) por pares, {pares[0]['n']} pliegues, ρ = 1/4, Holm", "",
          "| Par | Δ MCC medio | t | p | p Holm | ¿Significativo (α = 0,05)? |", "|---|---|---|---|---|---|"]
    for x in pares:
        L.append(f"| {x['par']} | {x['dif']:+.4f} | {x['t']:.3f} | {x['p']:.3f} | {x['p_holm']:.3f} | {'sí' if x['p_holm'] < 0.05 else 'no'} |")
    L += ["", "| Config. | MCC medio entre repeticiones | Desv. est. | Mín. | Máx. |", "|---|---|---|---|---|"]
    for c in cols:
        L.append(f"| {c} | {B[c].mean():.3f} | {B[c].std():.3f} | {B[c].min():.3f} | {B[c].max():.3f} |")
    # Figura: diagrama de diferencia crítica
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 2.2))
    lo, hi = 1, K
    ax.set_xlim(lo - 0.2, hi + 0.2); ax.set_ylim(0, 1); ax.invert_xaxis()
    ax.hlines(0.75, lo, hi, color="#444", lw=1)
    for x in range(lo, hi + 1): ax.vlines(x, 0.72, 0.78, color="#444", lw=1); ax.text(x, 0.86, str(x), ha="center", fontsize=9)
    orden = Rm.sort_values()
    for j, (c, r) in enumerate(orden.items()):
        y = 0.55 - 0.17 * j
        ax.vlines(r, y, 0.75, color="#0E6B60", lw=1.5); ax.plot(r, 0.75, "o", color="#0E6B60", ms=5)
        ax.text(r, y - 0.08, f"{c} ({r:.2f})", ha="center", fontsize=9)
    if POST: ax.hlines(0.95, hi, hi - CD, color="#B33", lw=2); ax.text(hi - CD / 2, 0.99, f"CD = {CD:.2f}", ha="center", fontsize=8, color="#B33")
    ax.axis("off"); ax.set_title(f"Rangos promedio de MCC (Friedman p = {p:.3f}, N = {N} repeticiones)", fontsize=9)
    fig.tight_layout(); fig.savefig(RES / ("nemenyi_cd.png" if POST else "rangos_friedman.png"), dpi=200); plt.close(fig)
else:
    L += ["", f"Friedman no aplicable aún: {N} repeticiones completas para {cols}."]

if len(dup):
    L += ["", "## Trabajos corridos en dos plataformas (control de reproducibilidad)", "",
          "| Trabajo | Origen | MCC | GPU |", "|---|---|---|---|"]
    for r in dup.itertuples():
        L.append(f"| {r.config}:r{r.rep}k{r.k} | {r.origen} | {r.mcc:.4f} | {r.gpu} |")
(RES / "CV-REPETIDA.md").write_text("\n".join(L) + "\n", encoding="utf-8")
json.dump(res, open(RES / "friedman.json", "w"), indent=1, default=float)
print("\n".join(L))
