"""Genera el cuaderno de la fase 4 de CRISP-DM (modelado) de BRACOL.

Uso:  python _generar_nb_modelado.py          (escribe 04_Modelado_BRACOL.ipynb)
      python _generar_nb_modelado.py --run    (además lo ejecuta completo, exporta HTML y copia ambos a la entrega)

Los entrenamientos corrieron en Kaggle (T4) y Colab (L4); este cuaderno no entrena: lee sus salidas
(kaggle/fase4/salidas y kaggle/fase4/externos), recalcula las métricas por hoja desde los puntajes crudos y
reproduce todas las tablas y pruebas del informe de la fase 4.
"""
import json, pathlib, shutil, sys

BASE = pathlib.Path(__file__).resolve().parent
SALIDA = BASE / "04_Modelado_BRACOL.ipynb"
ENTREGA = BASE.parent / "clases" / "entrega-fase4"


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": t.strip("\n").splitlines(keepends=True)}


C = []
C.append(md("""
# CRISP-DM, fase 4: modelado de BRACOL

**Curso:** Aprendizaje de Máquina en BioInformática (Dr. Néstor Díaz) · Maestría en Computación · Universidad del Cauca
**Autor:** Jhonatan Durán Alvear · noviembre de 2026

Este cuaderno es el registro ejecutable de la fase 4. Los 150 entrenamientos del diseño 10×5 (configuraciones A, B y C)
y las variantes exploratorias D y E corrieron en GPU de Kaggle y Colab, cada uno en su propio cuaderno generado por
`kaggle/fase4/generar_kernels.py`. La sección 3.1 trae el **código de entrenamiento y evaluación** en una función ejecutable
(`ENTRENAR = True`, con GPU). Con `ENTRENAR = False` se leen las salidas guardadas, se **recalculan** las métricas por hoja
desde los puntajes crudos y se reproducen las pruebas estadísticas. Cada paso trae una comprobación (`assert`) que
detiene el cuaderno si un resultado no coincide.

| Tarea CRISP-DM | Sección |
|---|---|
| Selección de la técnica de modelado | 1 |
| Diseño de la prueba (10×5, semillas, controles) | 2 |
| Construcción del modelo (hiperparámetros, trabajos, curvas) | 3 |
| Evaluación: repeticiones, pruebas, por enfermedad, criterios, errores | 4 |
| Variantes exploratorias D y E | 5 |
| Decisión | 6 |
"""))

C.append(md("## 0. Configuración"))
C.append(code("""
import glob, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import matthews_corrcoef
from IPython.display import Image, display

import os, sys, zipfile
# La carpeta compartida de Drive trae este cuaderno y dos archivos: bracol-preparado-v2.zip (datos) y fase4-resultados.zip
CARPETA = Path(".")
if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    cand = [p for pat in ("*", "*/*", "*/*/*") for p in glob.glob(f"/content/drive/MyDrive/{pat}/bracol-preparado-v2.zip")]
    assert cand, "Añada un acceso directo de la carpeta compartida BRACOL-Fase4 a Mi unidad y vuelva a ejecutar"
    CARPETA = Path(cand[0]).parent
    os.makedirs("/content/bracol", exist_ok=True); os.chdir("/content/bracol")
for z in ("bracol-preparado-v2.zip", "fase4-resultados.zip"):
    if (CARPETA / z).exists() and not Path(z.replace(".zip", ".listo")).exists():
        zipfile.ZipFile(CARPETA / z).extractall("."); Path(z.replace(".zip", ".listo")).touch()
F4 = Path("kaggle/fase4")
SAL, EXT, RES = F4 / "salidas", F4 / "externos", F4 / "resultados"
DATOS = next(d for d in (Path("datos/bracol-preparado-v2"), Path("../datos/bracol-preparado-v2")) if d.exists())
MANIFIESTO = DATOS / "manifiesto.csv"
C4 = ["roya", "minador", "phoma", "cercospora"]
UMBRAL = 0.25                      # regla por hoja: la hoja tiene la enfermedad si alguna caja de esa clase supera 0,25
TEAL, TEAL2, OCRE, GRIS = "#0E6B60", "#45C2B0", "#B07A1E", "#8A8F8C"
COLOR = {"A": GRIS, "B": OCRE, "C": TEAL}
pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
"""))

# ------------------------------------------------------------------ 1
C.append(md("""
## 1. Selección de la técnica

**Técnica:** detector de objetos **YOLOv12-s** (Tian et al., 2025) preentrenado en COCO y afinado sobre las cajas de
lesión revisadas de BRACOL (Fragoso et al., 2025). La pregunta del proyecto es **por hoja** (¿esta hoja tiene roya?),
pero se entrena un detector porque las lesiones de cercospora y minador ocupan una fracción mínima de la hoja: las
cajas le dicen al modelo *dónde* mirar. La salida del detector se convierte en una predicción por hoja con una regla
simple:

> puntaje de la hoja para la enfermedad *c* = confianza máxima entre las cajas de clase *c*; positiva si ≥ 0,25.

**Supuestos:** las cajas revisadas son la verdad de referencia; una hoja puede tener varias enfermedades (problema
multietiqueta, 4 salidas independientes); la hoja es la unidad de análisis (nunca la caja).

La celda siguiente aplica la regla a los puntajes crudos guardados por cada entrenamiento de la repetición 0 y verifica
que el MCC recalculado sea idéntico al que reportó el cuaderno de Kaggle.
"""))
C.append(code("""
def mcc_hoja(tabla, umbral=UMBRAL):
    return {c: matthews_corrcoef(tabla[c], (tabla[f"s_{c}"] >= umbral).astype(int)) for c in C4}

for cfg in "ABC":
    for k in range(5):
        p = SAL / f"{cfg.lower()}-ronda{k}" / "salida"
        t = pd.read_csv(next(p.glob("puntajes_prueba_*.csv")))
        r = json.loads(next(p.glob("resumen_*.json")).read_text(encoding="utf-8"))
        m = mcc_hoja(t)
        for c in C4:
            assert abs(m[c] - r["por_hoja"]["umbral_025"]["por_clase"][c]["mcc"]) < 1e-9, (cfg, k, c)
print("MCC por hoja recalculado desde los puntajes = MCC reportado en Kaggle (A, B, C × 5 pliegues de la repetición 0): OK")
"""))

# ------------------------------------------------------------------ 2
C.append(md("""
## 2. Diseño de la prueba

**Validación cruzada de 5 pliegues repetida 10 veces** (recomendación del profesor, 23-nov-2026). Cada repetición usa
una semilla distinta (42 + 100·r) para el `MultilabelStratifiedKFold` estratificado con 5 columnas (las cuatro
enfermedades y "sana"), y dentro de cada pliegue de entrenamiento se aparta un 10 % de validación interna (épocas y
umbral por clase). La repetición 0 (semilla 42) es exactamente la partición de la fase 3.

Comprobaciones: cada hoja cae en prueba **exactamente una vez** por repetición; prueba, validación y entrenamiento son
disjuntos; la cercospora (la clase escasa) queda repartida de forma pareja entre los pliegues.
"""))
C.append(code("""
man = pd.read_csv(MANIFIESTO)
COD = {"E": "entrenamiento", "V": "validacion", "P": "prueba"}
part = json.loads((F4 / "particiones_repetidas.json").read_text(encoding="utf-8"))
roles = {0: {k: man[f"ronda{k}"].values for k in range(5)}}
for r in range(1, 10):
    assert part[f"r{r}"]["semilla"] == 42 + 100 * r
    roles[r] = {k: np.array([COD[x] for x in part[f"r{r}"][f"k{k}"]]) for k in range(5)}

filas = []
for r, rk in roles.items():
    prueba = np.stack([rk[k] == "prueba" for k in range(5)])
    assert (prueba.sum(axis=0) == 1).all(), f"repetición {r}: alguna hoja no está en prueba exactamente una vez"
    for k in range(5):
        filas.append(dict(rep=r, k=k, n_prueba=int((rk[k] == "prueba").sum()), n_val=int((rk[k] == "validacion").sum()),
                          **{c: int(man[c][rk[k] == "prueba"].sum()) for c in C4}))
P = pd.DataFrame(filas)
print(f"{len(man)} hojas · {len(roles)} repeticiones × 5 pliegues: cada hoja en prueba exactamente una vez: OK")
print("Hojas positivas por pliegue de prueba (mín.–máx. sobre los 50 pliegues):")
display(P[["n_prueba", "n_val", *C4]].agg(["min", "max", "mean"]).round(1))
coinc = np.mean([(roles[r][k] == roles[0][k]).mean() for r in range(1, 10) for k in range(5)])
print(f"Coincidencia media de roles con la repetición 0: {coinc:.0%} (las repeticiones sí cambian los pliegues)")
"""))
C.append(md("""
**Métrica:** coeficiente de correlación de Matthews (MCC) por hoja y por enfermedad, promediado sobre las cuatro
enfermedades. Es robusto al desbalance (Chicco & Jurman, 2020) y es la función de aptitud que usaron Díaz & Tischer
(2020). **Unidad de análisis:** el MCC de cada pliegue (50 por configuración).

**Pruebas:** (a) *t remuestreada corregida* de Nadeau & Bengio (2003) por pares sobre los 50 pliegues, con ρ = 1/4
(prueba/entrenamiento), porque los pliegues comparten hojas de entrenamiento y la t ordinaria subestima la varianza;
corrección de Holm (1979) para las tres comparaciones. (b) *Friedman* con las 10 repeticiones como bloques, y Nemenyi
**solo si** Friedman rechaza H₀ (Demšar, 2006).

**Criterios de éxito (fase 1):** MCC promedio ≥ 0,60; MCC ≥ 0,50 en cada enfermedad; roya con MCC ≥ 0,70, recall ≥ 0,90
y precisión ≥ 0,80.
"""))

# ------------------------------------------------------------------ 3
C.append(md("""
## 3. Construcción del modelo

| Hiperparámetro | Valor | Por qué |
|---|---|---|
| Modelo | `yolo12s.pt` (COCO) | Tamaño s: cabe en una T4 gratuita con lote 16 |
| Épocas / paciencia | 100 / 20 | Parada temprana por mAP de validación |
| Optimizador | Adam, lr0 = 1e-3, lote 16 | Valores por defecto de Ultralytics para afinado |
| Aumentos | HSV, rotación ±10°, traslación, escala, volteo horizontal, mosaico | Hojas fotografiadas en orientaciones variables |
| Entrada | A: 640 px · **B: 800 px** · C: 640 px | B prueba si más resolución ayuda a lesiones pequeñas |
| Desbalance | **C:** hojas con cercospora ×3 y minador ×2, solo en entrenamiento | Compensar la clase escasa sin tocar prueba |
| Semilla de entrenamiento | fija, `deterministic=True` | Reproducibilidad |

No hubo búsqueda en rejilla: con ~25 min por entrenamiento en una T4, el presupuesto se dedicó a repetir la validación
cruzada (que mide la variabilidad) en lugar de ajustar hiperparámetros sobre una sola partición.

La celda siguiente junta **todos** los trabajos: los resúmenes de Kaggle (cuenta 1) en `salidas/` y las líneas
`RESUMEN_JSON` copiadas de los registros de Colab y de la cuenta 2 de Kaggle en `externos/`. Si un trabajo aparece en dos
plataformas se conserva el primero.
"""))
C.append(code("""
def fila(tag, ph, origen, epocas=None, gpu=None):
    cfg, parte = tag.split("_", 1)
    m = re.fullmatch(r"ronda(\\d)", parte) or re.fullmatch(r"r(\\d)k(\\d)", parte)
    if not m:
        return None
    rep, k = (0, int(m.group(1))) if parte.startswith("ronda") else (int(m.group(1)), int(m.group(2)))
    f = dict(config=cfg, rep=rep, k=k, origen=origen, epocas=epocas, gpu=gpu,
             mcc=ph["umbral_025"]["mcc_promedio"], mcc_val=ph["umbral_validacion"]["mcc_promedio"])
    for c in C4:
        f[f"mcc_{c}"] = ph["umbral_025"]["por_clase"][c]["mcc"]
    return f

filas = []
for p in sorted(SAL.glob("*/salida/resumen_*.json")):
    r = json.loads(p.read_text(encoding="utf-8"))
    if (f := fila(r["tag"], r["por_hoja"], "kaggle1", r["epocas"], r.get("gpu"))):
        filas.append(f)
for p in sorted(EXT.glob("*.jsonl")):
    for l in p.read_text(encoding="utf-8").splitlines():
        if "{" in l:
            r = json.loads(l[l.index("{"):])
            if (f := fila(r["tag"], r["por_hoja"], p.stem, r.get("epocas"), r.get("gpu"))):
                filas.append(f)
T = pd.DataFrame(filas).drop_duplicates(["config", "rep", "k"], keep="first")
T = T[T.config.isin(list("ABCDE"))]
ABC = T[T.config.isin(list("ABC"))]
assert len(ABC) == 150 and ABC.groupby("config").size().eq(50).all(), "faltan trabajos del 10×5"
print(f"Trabajos leídos: {len(T)}")
display(T.groupby(["config", "gpu"], dropna=False).size().unstack(fill_value=0))
"""))
C.append(code("""
# Costo: tiempo y épocas por entrenamiento (repetición 0, todos en Tesla T4 de Kaggle)
costo = []
for cfg in "ABCD":
    for p in sorted(SAL.glob(f"{cfg.lower()}-ronda[0-4]/salida/resumen_*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        costo.append(dict(config=cfg, minutos=r["min_entrenamiento"], epocas=r["epocas"]))
display(pd.DataFrame(costo).groupby("config").agg(minutos_medios=("minutos", "mean"), epocas_medias=("epocas", "mean"),
                                                  n=("minutos", "size")).round(1))
"""))
C.append(code("""
# Curvas de entrenamiento de un pliegue (B, repetición 1, pliegue 0)
h = pd.read_csv(SAL / "b-r1k0" / "salida" / "historial_B_r1k0.csv")
h.columns = h.columns.str.strip()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(h.epoch, h["train/box_loss"], color=TEAL, lw=2, label="entrenamiento")
ax[0].plot(h.epoch, h["val/box_loss"], color=OCRE, lw=2, label="validación")
ax[0].set(title="Pérdida de cajas", xlabel="época"); ax[0].legend(frameon=False)
fit = 0.1 * h["metrics/mAP50(B)"] + 0.9 * h["metrics/mAP50-95(B)"]   # criterio con que Ultralytics guarda best.pt
ax[1].plot(h.epoch, h["metrics/mAP50(B)"], color=TEAL2, lw=1.5, label="mAP50")
ax[1].plot(h.epoch, h["metrics/mAP50-95(B)"], color=TEAL, lw=2, label="mAP50-95")
mejor = fit.idxmax()
ax[1].axvline(h.epoch[mejor], color=GRIS, ls="--", lw=1)
ax[1].text(h.epoch[mejor] - 1, 0.33, f"best.pt: época {h.epoch[mejor]}", ha="right", fontsize=9, color="#333")
ax[1].set(title="Validación", xlabel="época"); ax[1].legend(frameon=False, loc="lower right")
fig.tight_layout(); plt.show()
print(f"Épocas corridas: {len(h)}; best.pt (fitness = 0,1·mAP50 + 0,9·mAP50-95) en la época {h.epoch[mejor]}; "
      f"la parada temprana cortó {len(h) - h.epoch[mejor]} épocas después.")
"""))

C.append(md("""
### 3.1 Código de entrenamiento y evaluación

Función que repite un trabajo del diseño (configuración × repetición × pliegue): prepara las listas, comprueba la fuga,
afina YOLOv12-s y evalúa por lesión y por hoja. Sigue el procedimiento de los cuadernos de Kaggle y Colab. Cada
trabajo tarda entre 30 y 70 minutos en una T4, por eso `ENTRENAR = False` por defecto.
"""))
C.append(code("""
import shutil, time
ENTRENAR = False                                        # True para entrenar (requiere GPU)

def entrenar(config, rep, k, salida="entrenamientos", epocas=100, paciencia=20, dispositivo=0, pesos="yolo12s.pt", **extra):
    from ultralytics import YOLO                        # pip install ultralytics==8.4.183
    imgsz, semilla, tag = (800 if config == "B" else 640), 42 + 100 * rep, f"{config}_r{rep}k{k}"
    W = Path(salida).resolve() / tag
    OUT = W / "salida"
    for d in ("images", "labels"):
        (W / "ds" / d).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    rol = roles[rep][k]                                 # roles: sección 2
    listas = {p: [] for p in ("entrenamiento", "validacion", "prueba")}
    for a, p, n in zip(man.archivo, rol, man.copias_C):
        copias = int(n) if config == "C" and p == "entrenamiento" else 1        # C: repetir, solo en entrenamiento
        for j in range(copias):
            nom = a[:-4] + (f"_c{j}" if j else "")
            for d, e in (("images", ".jpg"), ("labels", ".txt")):
                o, t = DATOS / d / (a[:-4] + e), W / "ds" / d / (nom + e)
                if o.exists() and not t.exists():
                    shutil.copy(o, t)
            listas[p].append((W / "ds" / "images" / (nom + ".jpg")).as_posix())
    base = {p: {re.match("bracol_[0-9]+", Path(x).name).group(0) for x in l} for p, l in listas.items()}
    assert not (base["entrenamiento"] & base["prueba"] or base["validacion"] & base["prueba"]
                or base["entrenamiento"] & base["validacion"]), "fuga entre conjuntos"
    for p, l in listas.items():
        (W / f"lista_{p}.txt").write_text(chr(10).join(l))
    (W / "data.yaml").write_text(json.dumps(dict(path=W.as_posix(), train="lista_entrenamiento.txt", val="lista_validacion.txt",
                                                 test="lista_prueba.txt", nc=4, names=C4)))
    kw = dict(data=str(W / "data.yaml"), epochs=epocas, patience=paciencia, imgsz=imgsz, batch=16, optimizer="Adam", lr0=1e-3,
              seed=semilla, deterministic=True, device=dispositivo, workers=2, project=str(W / "runs"), name=tag, pretrained=True,
              cls=0.5, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10.0, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.0, mosaic=1.0)
    kw.update(extra)
    t0 = time.time()
    r = YOLO(pesos).train(**kw)
    minutos = (time.time() - t0) / 60
    mejor = YOLO(f"{r.save_dir}/weights/best.pt")
    lesion = mejor.val(data=str(W / "data.yaml"), split="test", imgsz=imgsz, batch=16, device=dispositivo,
                       project=str(W / "runs"), name=tag + "_prueba")     # por lesión
    tablas = {}
    for p in ("validacion", "prueba"):                  # por hoja: confianza máxima por clase
        sub = man[np.asarray(rol) == p].reset_index(drop=True)
        S = np.zeros((len(sub), 4))
        for i, a in enumerate(sub.archivo):
            res = mejor.predict(str(DATOS / "images" / a), imgsz=imgsz, conf=0.01, device=dispositivo, verbose=False)[0]
            for c, q in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                S[i, int(c)] = max(S[i, int(c)], q)
        t = sub[["id_hoja", "archivo", *C4]].copy()
        for j, c in enumerate(C4):
            t[f"s_{c}"] = S[:, j]
        t.to_csv(OUT / f"puntajes_{p}_{tag}.csv", index=False)
        tablas[p] = t
    mcc = mcc_hoja(tablas["prueba"])
    print(tag, "mAP50", round(float(lesion.box.map50), 3), "MCC por hoja", {c: round(float(v), 3) for c, v in mcc.items()},
          "promedio", round(float(np.mean(list(mcc.values()))), 3), f"{minutos:.0f} min")
    return tablas, mcc

if ENTRENAR:
    for config in "ABC":
        entrenar(config, rep=0, k=0)                    # diseño completo: rep en range(10), k en range(5)
else:
    print("ENTRENAR = False: se usan las salidas guardadas de los 150 entrenamientos.")
"""))
C.append(md("""
### 3.2 Desempeño en los datos de entrenamiento

MCC por hoja de los modelos guardados (repetición 0, pliegue 0) sobre sus propias hojas de entrenamiento y sobre la prueba.
La distancia entre ambos mide el sobreajuste. Se calculó con los pesos `best_*.pt` en CPU; en prueba se comprueba que
reproduce el valor reportado.
"""))
C.append(code("""
E = pd.DataFrame(json.loads((RES / "mcc_entrenamiento_ronda0.json").read_text(encoding="utf-8"))).T
for cfg in "ABC":
    ref = json.loads(next((SAL / f"{cfg.lower()}-ronda0" / "salida").glob("resumen_*.json")).read_text(encoding="utf-8"))
    assert abs(E.loc[f"{cfg}_prueba", "promedio"] - ref["por_hoja"]["umbral_025"]["mcc_promedio"]) < 0.02, cfg
E["n"] = E["n"].astype(int)
display(E.sort_index())
"""))

# ------------------------------------------------------------------ 4
C.append(md("""
## 4. Evaluación

### 4.1 Las 10 repeticiones

Cada celda es el MCC promedio por hoja de los 5 pliegues de una repetición.
"""))
C.append(code("""
R = ABC.groupby(["rep", "config"]).mcc.mean().unstack()
assert R.shape == (10, 3)
D = T[T.config == "D"].groupby("rep").agg(n=("k", "nunique"), mcc=("mcc", "mean"))
tabla = R.copy(); tabla.insert(0, "semilla", 42 + 100 * tabla.index)
tabla["D (pegado)"] = D.mcc.where(D.n == 5)
tabla["gana"] = R.idxmax(axis=1)
display(tabla)
resumen = pd.DataFrame({"media": R.mean(), "desv. est.": R.std(), "mín.": R.min(), "máx.": R.max(),
                        "repeticiones ganadas": R.idxmax(axis=1).value_counts()}).fillna(0)
display(resumen)
print(f"D: {int((D.n == 5).sum())} repeticiones completas, media {D.mcc[D.n == 5].mean():.3f} (fuera de las pruebas)")
"""))
C.append(md("### 4.2 Pruebas estadísticas"))
C.append(code("""
# (a) t remuestreada corregida (Nadeau & Bengio, 2003) sobre los 50 pliegues + Holm
Pk = ABC.pivot_table(index=["rep", "k"], columns="config", values="mcc")
assert len(Pk.dropna()) == 50
rho, pares = 1 / 4, []
for a, b in [("A", "B"), ("A", "C"), ("B", "C")]:
    d = (Pk[a] - Pk[b]).values; n = len(d)
    t_c = d.mean() / np.sqrt((1 / n + rho) * d.var(ddof=1))
    t_o = stats.ttest_1samp(d, 0)
    pares.append(dict(par=f"{a}–{b}", dif=d.mean(), t_corregida=t_c, p=2 * stats.t.sf(abs(t_c), n - 1),
                      t_sin_corregir=t_o.statistic, p_sin_corregir=t_o.pvalue))
TP = pd.DataFrame(pares).set_index("par")
orden, prev = TP.p.sort_values().index, 0
for j, par in enumerate(orden):                        # Holm escalonado
    prev = max(prev, min(1, (len(TP) - j) * TP.loc[par, "p"])); TP.loc[par, "p_holm"] = prev
display(TP[["dif", "t_corregida", "p", "p_holm", "t_sin_corregir", "p_sin_corregir"]].round(4))
print("Significativos con t corregida + Holm:", list(TP.index[TP.p_holm < 0.05]) or "ninguno")
print("Significativos si se ignorara la dependencia entre pliegues:", list(TP.index[TP.p_sin_corregir < 0.05]),
      "-> hallazgos sin sustento")
"""))
C.append(code("""
# (b) Friedman con las 10 repeticiones como bloques (+ Iman-Davenport); Nemenyi solo si se rechaza H0
N, K = R.shape
chi, p = stats.friedmanchisquare(*[R[c].values for c in R.columns])
FF = (N - 1) * chi / (N * (K - 1) - chi)
pFF = stats.f.sf(FF, K - 1, (K - 1) * (N - 1))
rangos = R.rank(axis=1, ascending=False).mean()
print(f"Friedman: chi2 = {chi:.2f}, gl = {K - 1}, p = {p:.3f} · Iman-Davenport F = {FF:.2f}, p = {pFF:.3f}")
print("Rangos promedio (1 = mejor):", rangos.round(2).to_dict())
if pFF < 0.05:
    CD = 2.343 * np.sqrt(K * (K + 1) / (6 * N))
    print(f"Se rechaza H0 -> Nemenyi, CD = {CD:.3f}")
else:
    print("No se rechaza H0 (alfa = 0,05): no se aplica Nemenyi (Demšar, 2006).")

ref = json.loads((RES / "friedman.json").read_text(encoding="utf-8"))
assert abs(ref["p"] - p) < 1e-9 and all(abs(ref["rangos"][c] - rangos[c]) < 1e-9 for c in "ABC")
assert all(abs(x["p_holm"] - TP.loc[x["par"], "p_holm"]) < 1e-9 for x in ref["t_corregida"])
print("Coincide con resultados/friedman.json (analisis_cv_repetida.py): OK")

# Sensibilidad: un trabajo (A, rep. 3, pliegue 4) se corrió en T4 (0,5786, el conservado) y en L4 (0,6398)
S2 = ABC.copy(); S2.loc[(S2.config == "A") & (S2.rep == 3) & (S2.k == 4), "mcc"] = 0.6398
RS = S2.groupby(["rep", "config"]).mcc.mean().unstack()
c2, p2 = stats.friedmanchisquare(*[RS[c] for c in RS.columns])
assert p2 > 0.05
print(f"Sensibilidad con el valor de L4: chi2 = {c2:.2f}, p = {p2:.3f}; la conclusión no cambia.")

fig, ax = plt.subplots(figsize=(6.5, 1.8))
ax.hlines(0, 1, 3, color="#444", lw=1); ax.set_xlim(3.2, 0.8); ax.set_ylim(-1, 1); ax.axis("off")
for x in (1, 2, 3):
    ax.text(x, -0.85, str(x), ha="center", fontsize=9, color="#444")
for j, (c, r) in enumerate(rangos.sort_values().items()):
    ax.plot(r, 0, "o", color=COLOR[c], ms=9, mec="white", mew=2)
    ax.text(r, -0.45 if j % 2 == 0 else 0.45, f"{c} ({r:.2f})", ha="center", va="center", fontsize=10)
ax.set_title(f"Rango promedio de MCC en 10 repeticiones (Friedman p = {p:.3f})", fontsize=10)
plt.show()
"""))
C.append(md("""
**Lectura.** C tiene la mejor media y el mejor rango, pero ninguna prueba detecta diferencias. Las dos pruebas
coinciden. La columna sin corregir muestra por qué la corrección importa: tratar los 50 pliegues como independientes
daría p < 0,002 para A–C y B–C: se afirmaría una diferencia que el diseño no sostiene.

### 4.3 MCC por enfermedad
"""))
C.append(code("""
porclase = ABC.groupby("config")[[f"mcc_{c}" for c in C4]].mean()
porclase.columns = C4
display(porclase)
fig, ax = plt.subplots(figsize=(7.5, 3))
for i, c in enumerate(C4):
    for cfg in "ABC":
        ax.plot(porclase.loc[cfg, c], i, "o", color=COLOR[cfg], ms=9, mec="white", mew=2,
                label=cfg if i == 0 else None)
ax.axvline(0.5, color=GRIS, ls=":", lw=1); ax.text(0.505, -0.45, "mínimo 0,50", fontsize=8, color="#555")
ax.set_yticks(range(4), C4); ax.invert_yaxis(); ax.set_xlabel("MCC por hoja (media de 50 pliegues)")
ax.legend(title="config.", frameon=False, ncol=3, loc="upper left"); ax.grid(axis="x", alpha=0.25)
fig.tight_layout(); plt.show()
print(f"Ventaja de C en cercospora: {porclase.loc['C', 'cercospora'] - porclase.loc['A', 'cercospora']:+.3f} frente a A; "
      f"en las otras tres enfermedades la mayor diferencia es "
      f"{(porclase.loc[:, ['roya', 'minador', 'phoma']].max() - porclase.loc[:, ['roya', 'minador', 'phoma']].min()).max():.3f}")
"""))
C.append(md("""
### 4.4 Criterios de éxito de la fase 1

Recall y precisión de la roya se calculan sobre las 1.744 hojas de la repetición 0 (cada hoja predicha una vez, por
el modelo del pliegue en que estuvo en prueba).
"""))
C.append(code("""
def rep0(cfg):
    tb = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(SAL / f"{cfg.lower()}-ronda[0-4]" / "salida" / "puntajes_prueba_*.csv")))])
    assert len(tb) == len(man)
    y, yh = tb.roya.values, (tb.s_roya >= UMBRAL).astype(int).values
    vp, fp, fn = ((y == 1) & (yh == 1)).sum(), ((y == 0) & (yh == 1)).sum(), ((y == 1) & (yh == 0)).sum()
    return vp / (vp + fn), vp / (vp + fp)
R0 = {cfg: rep0(cfg) for cfg in "ABC"}
crit = [("MCC promedio ≥ 0,60", R.mean(), 0.60), ("Roya MCC ≥ 0,70", porclase.roya, 0.70),
        ("Roya recall ≥ 0,90 (rep. 0)", pd.Series({c: R0[c][0] for c in "ABC"}), 0.90),
        ("Roya precisión ≥ 0,80 (rep. 0)", pd.Series({c: R0[c][1] for c in "ABC"}), 0.80),
        ("Minador MCC ≥ 0,50", porclase.minador, 0.50), ("Phoma MCC ≥ 0,50", porclase.phoma, 0.50),
        ("Cercospora MCC ≥ 0,50", porclase.cercospora, 0.50)]
CR = pd.DataFrame({n: {c: f"{v[c]:.3f} {'✔' if v[c] >= u else '✘'}" for c in "ABC"} for n, v, u in crit}).T
display(CR)
cumple = {c: int(sum(v[c] >= u for _, v, u in crit)) for c in "ABC"}
print("Criterios cumplidos:", cumple)
"""))
C.append(md("""
### 4.5 Análisis de errores

La matriz de confusión por lesión de B (generada por `figura_confusion_B.py` con los modelos de la repetición 0)
muestra dónde se equivoca el detector: la cercospora se confunde con phoma y con roya, y muchas de sus lesiones no se
detectan (fondo). Además, la coinfección es frecuente en las hojas con cercospora, de modo que una lesión mal
clasificada suele caer sobre una hoja que sí tiene la otra enfermedad.
"""))
C.append(code("""
display(Image(filename=str(RES / "matriz_confusion_B.png"), width=560))
pub = json.loads(next((SAL / "a-publicada" / "salida").glob("resumen_*.json")).read_text(encoding="utf-8"))
pl = pub["por_lesion"]
print(f"Referencia, partición publicada de BRACOL (A): MCC por hoja {pub['por_hoja']['umbral_025']['mcc_promedio']:.3f}, "
      f"mAP50 por lesión {pl.get('mAP50', pl.get('todas', {}).get('mAP50', float('nan'))):.3f}")
cerco = man.cercospora == 1
print(f"Coinfección: {(man.loc[cerco, C4].sum(axis=1) > 1).mean():.0%} de las {cerco.sum()} hojas con cercospora "
      f"tienen otra enfermedad (frente a {(man.loc[man[C4].sum(axis=1) > 0, C4].sum(axis=1) > 1).mean():.0%} del total de hojas enfermas)")
"""))

# ------------------------------------------------------------------ 5
C.append(md("""
## 5. Variantes exploratorias

- **D (pegado de lesiones):** recortes de cercospora y phoma pegados sobre otras hojas de entrenamiento (6 repeticiones completas;
  ver §4.1). No supera a A.
- **E (peso de clase):** subir el peso de la pérdida de clasificación; solo repetición 0.
"""))
C.append(code("""
alt = {}
for cfg in "ACDE":
    t0 = T[(T.config == cfg) & (T.rep == 0)]
    assert len(t0) == 5
    alt[f"{cfg} (detector), rep. 0"] = {c: t0[f"mcc_{c}"].mean() for c in C4} | {"promedio": t0.mcc.mean()}
ALT = pd.DataFrame(alt).T[[*C4, "promedio"]]
display(ALT)
"""))
C.append(md("""
**Lectura.** En la repetición 0, D y E no superan de forma clara a A; en las 6 repeticiones de D la media queda por debajo
de la de A (§4.1). La cercospora sigue siendo la clase difícil.

## 6. Decisión

**Ninguna configuración es estadísticamente superior.** La decisión se toma con criterios prácticos, declarados:

1. **C es el modelo de trabajo** para la fase 5: mejor media, menor dispersión, mejor rango, gana 7 de 10 repeticiones,
   y su tendencia se concentra en la clase escasa (cercospora), que es justo lo que buscaba la configuración. Su costo
   es parecido al de A (35 frente a 31 min).
2. **B se descarta:** no mejora a A y cuesta el doble de tiempo.
3. **Limitación abierta: cercospora** (MCC < 0,50 en todas las configuraciones). La roya, enfermedad prioritaria,
   cumple todos los criterios.

**Referencias.** Chicco, D., & Jurman, G. (2020). *BMC Genomics*, 21, 6. · Demšar, J. (2006). *JMLR*, 7, 1–30. ·
Díaz, N., & Tischer, I. (2020). *DYNA*, 87(215), 39–46. · Esgario, J. G. M., Krohling, R. A., & Ventura, J. A. (2020).
*Computers and Electronics in Agriculture*, 169, 105162. · Fragoso et al. (2025), anotaciones revisadas de BRACOL
(CC BY 4.0). · Holm, S. (1979). *Scandinavian Journal of Statistics*, 6(2), 65–70. · Nadeau, C., & Bengio, Y. (2003).
*Machine Learning*, 52, 239–281. · Tian, Y., Ye, Q., & Doermann, D.
(2025). YOLOv12: Attention-centric real-time object detectors. *arXiv:2502.12524*.
"""))

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
SALIDA.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("escrito", SALIDA)
if "--run" in sys.argv:
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter
    n = nbformat.read(SALIDA, as_version=4)
    NotebookClient(n, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(BASE)}}).execute()
    nbformat.write(n, SALIDA)
    html, _ = HTMLExporter().from_notebook_node(n)
    SALIDA.with_suffix(".html").write_text(html, encoding="utf-8")
    for s in (".ipynb", ".html"):
        shutil.copy(SALIDA.with_suffix(s), ENTREGA / SALIDA.with_suffix(s).name)
    print("ejecutado sin errores; copiado a", ENTREGA)
