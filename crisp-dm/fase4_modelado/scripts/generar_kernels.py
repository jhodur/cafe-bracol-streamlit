"""Fase 4 (modelado) — genera un cuaderno de Kaggle por trabajo (configuración × partición).

Configuraciones (fijadas en la fase 3, informe_calidad.json):
  A  640 px, lote 16                      (referencia: la del trabajo previo)
  B  800 px, lote 16                      (resolución elegida con el EDA)
  C  640 px, lote 16, cercospora ×3 y minador ×2 solo en entrenamiento (desbalance)
  D  640 px, lote 16, copiar y pegar lesiones reales de cercospora y phoma (pegado_d.py), solo en entrenamiento
  E  640 px, lote 16, peso de la pérdida de clase cls=2,0 en vez de 0,5 (24-nov: el error dominante es de clase, no de caja)
Particiones:
  publicada   train/valid/test de BRACOL (1.213 / 351 / 180), para compararse con trabajos previos
  ronda0..4   validación cruzada de 5 pliegues del dataset v2

Uso:  python generar_kernels.py A:publicada [B:ronda0 ...]
Crea  ./<slug>/<slug>.ipynb + kernel-metadata.json, listo para `python -m kaggle kernels push -p <slug>`.
"""
import json, re, sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
ULTRA = "8.4.183"   # misma versión de la prueba de memoria a 800 px

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip()}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip()}

def cuaderno(config, particion, semilla=42, roles=""):
    return [
        md(f"""
# BRACOL · Fase 4 (modelado) · configuración **{config}** · partición **{particion}**

Proyecto CRISP-DM del curso *Aprendizaje de Máquina en BioInformática* (Unicauca, 2026-2). YOLOv12-s preentrenado
(COCO) afinado sobre BRACOL preparado v2. Evaluación por lesión (mAP, comparable con trabajos previos) y **por hoja**
(MCC por enfermedad: la hoja tiene la clase si hay al menos una detección de esa clase con confianza ≥ umbral).
Generado por `proyecto-bracol/kaggle/fase4/generar_kernels.py`; no editar a mano.
"""),
        code(f"""
CONFIG, PARTICION = "{config}", "{particion}"
IMGSZ = {{"A": 640, "B": 800, "C": 640, "D": 640, "E": 640}}[CONFIG]
CLS = 2.0 if CONFIG == "E" else 0.5   # E: peso de la pérdida de clase ×4 (por defecto ultralytics 0,5)
REPETIR = CONFIG == "C"
TAG = f"{{CONFIG}}_{{PARTICION}}"
SEMILLA_ENT = {semilla}   # 42 en la repetición 0; 42 + 100·r en la validación cruzada repetida 10×5
ROLES = "{roles}"         # r{{r}}k{{k}}: rol de cada hoja (E/V/P, orden del manifiesto), de particiones_repetidas.json
print(TAG, IMGSZ, "repetición de clases escasas:", REPETIR, "semilla:", SEMILLA_ENT)
"""),
        code(f"""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q ultralytics=={ULTRA}
import ultralytics; print("ultralytics", ultralytics.__version__)
"""),
        code("""
import glob, os, json, time
import numpy as np, pandas as pd
cand = glob.glob("/kaggle/input/**/manifiesto.csv", recursive=True)
assert len(cand) == 1, cand
DS = os.path.dirname(cand[0])
man = pd.read_csv(cand[0])
assert len(man) == 1744 and len(os.listdir(f"{DS}/images")) == 1744
CLASES = ["roya", "minador", "phoma", "cercospora"]
print("dataset en", DS)
"""),
        code("%%writefile /tmp/pegado_d.py\n" + (AQUI / "pegado_d.py").read_text(encoding="utf-8")),
        code("""
# Listas de la partición pedida. Las copias de la configuración C se materializan como enlaces con nombre propio
# (bracol_XXXX_c1.jpg ...) para que YOLO las cuente como imágenes distintas; solo en entrenamiento.
W = "/tmp/ds"
os.makedirs(f"{W}/images", exist_ok=True); os.makedirs(f"{W}/labels", exist_ok=True)
for a in man.archivo:
    for sub, ext in [("images", ".jpg"), ("labels", ".txt")]:
        dst = f"{W}/{sub}/{a[:-4]}{ext}"
        if not os.path.exists(dst): os.symlink(f"{DS}/{sub}/{a[:-4]}{ext}", dst)

if PARTICION == "publicada":
    rol = man.particion_publicada.map({"train": "entrenamiento", "valid": "validacion", "test": "prueba"})
elif ROLES:
    assert len(ROLES) == len(man)
    rol = pd.Series(list(ROLES)).map({"E": "entrenamiento", "V": "validacion", "P": "prueba"})
else:
    rol = man[PARTICION]
assert rol.isin(["entrenamiento", "validacion", "prueba"]).all()

def ruta(a): return f"{W}/images/{a}"
listas = {}
ent = man[rol == "entrenamiento"]
listas["entrenamiento"] = [ruta(a) for a in ent.archivo]
if REPETIR:
    for a, n in zip(ent.archivo, ent.copias_C):
        for j in range(1, int(n)):
            for sub, ext in [("images", ".jpg"), ("labels", ".txt")]:
                dst = f"{W}/{sub}/{a[:-4]}_c{j}{ext}"
                if not os.path.exists(dst): os.symlink(f"{DS}/{sub}/{a[:-4]}{ext}", dst)
            listas["entrenamiento"].append(ruta(f"{a[:-4]}_c{j}.jpg"))
OUT = "/kaggle/working/salida"; os.makedirs(OUT, exist_ok=True)
PEGADO = None
if CONFIG == "D":
    exec(open("/tmp/pegado_d.py").read())
    semilla = SEMILLA_ENT + (int(PARTICION[-1]) if PARTICION[-1].isdigit() else 0)   # rondaK: 42+K (igual que antes); rRkK: 42+100r+K
    nuevas = generar_D(man, rol, DS, W, semilla, n_cer=250, n_pho=150, guardar_muestras=f"{OUT}/muestras_D_{TAG}.jpg")
    listas["entrenamiento"] += nuevas; PEGADO = len(nuevas)
for p in ["validacion", "prueba"]:
    listas[p] = [ruta(a) for a in man.archivo[rol == p]]
for p, l in listas.items():
    open(f"{W}/lista_{p}.txt", "w").write("\\n".join(l) + "\\n")
    print(f"{p:14s} {len(l):5d} imágenes")
open(f"{W}/data.yaml", "w").write(
    f"path: {W}\\ntrain: lista_entrenamiento.txt\\nval: lista_validacion.txt\\ntest: lista_prueba.txt\\n"
    f"nc: 4\\nnames: {CLASES}\\n")
# Control de fuga: ninguna hoja en dos conjuntos
import re
base = {p: {re.match(r"bracol_[0-9]+", os.path.basename(x)).group(0) for x in l} for p, l in listas.items()}
assert not (base["entrenamiento"] & base["prueba"]) and not (base["validacion"] & base["prueba"]) \\
       and not (base["entrenamiento"] & base["validacion"])
"""),
        code("""
from ultralytics import YOLO
KW = dict(data=f"{W}/data.yaml", epochs=100, patience=20, imgsz=IMGSZ, batch=16, optimizer="Adam", lr0=1e-3,
          seed=SEMILLA_ENT, deterministic=True, device=0, amp=True, workers=2, project="/kaggle/working/runs", name=TAG,
          pretrained=True, plots=True, save=True,
          cls=CLS, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10.0, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.0, mosaic=1.0)
t0 = time.time()
model = YOLO("yolo12s.pt")
r = model.train(**KW)
MIN_ENT = (time.time() - t0) / 60
print(f"TIEMPO DE ENTRENAMIENTO: {MIN_ENT:.1f} min")
import pandas as _pd
hist = _pd.read_csv(f"{r.save_dir}/results.csv"); EPOCAS = len(hist)
print("épocas corridas:", EPOCAS)
"""),
        code("""
# Evaluación por lesión en prueba (métricas del trabajo previo)
best = YOLO(f"{r.save_dir}/weights/best.pt")
m = best.val(data=f"{W}/data.yaml", split="test", imgsz=IMGSZ, batch=16, plots=True, name=f"{TAG}_prueba")
lesion = {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map), "P": float(m.box.mp), "R": float(m.box.mr), "por_clase": {}}
idx = list(m.box.ap_class_index)
for ci, n in enumerate(CLASES):
    if ci in idx:
        p, rr, a50, a = m.box.class_result(idx.index(ci))
        lesion["por_clase"][n] = {"P": float(p), "R": float(rr), "mAP50": float(a50), "mAP50_95": float(a)}
print(json.dumps(lesion, indent=1))
"""),
        code("""
# Evaluación por hoja: confianza máxima por clase en cada hoja (umbral bajo para poder barrer umbrales después)
from sklearn.metrics import matthews_corrcoef, confusion_matrix
import gc, torch
def puntajes(paths, lote=8):
    # Por tandas pequeñas y liberando la GPU entre tandas: a 800 px la predicción de una lista larga agotó la memoria (OOM, 18-nov)
    S = np.zeros((len(paths), 4))
    for i in range(0, len(paths), lote):
        for k, res in enumerate(best.predict(paths[i:i + lote], imgsz=IMGSZ, conf=0.01, device=0, batch=lote, verbose=False)):
            for c, p in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                S[i + k, int(c)] = max(S[i + k, int(c)], p)
        gc.collect(); torch.cuda.empty_cache()
    return S
gc.collect(); torch.cuda.empty_cache()
tablas = {}
for p in ["validacion", "prueba"]:
    sub = man[rol == p].reset_index(drop=True)
    S = puntajes([ruta(a) for a in sub.archivo])
    t = sub[["id_hoja", "archivo", *CLASES]].copy()
    for c, n in enumerate(CLASES): t[f"s_{n}"] = S[:, c]
    t.to_csv(f"{OUT}/puntajes_{p}_{TAG}.csv", index=False); tablas[p] = t

def metricas(y, yhat):
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(mcc=float(matthews_corrcoef(y, yhat)), recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                especificidad=tn / max(tn + fp, 1), vp=int(tp), fp=int(fp), fn=int(fn), vn=int(tn))
hoja = {}
for modo in ["umbral_025", "umbral_validacion"]:
    filas = {}
    for n in CLASES:
        u = 0.25
        if modo == "umbral_validacion":
            v = tablas["validacion"]; cand = np.arange(0.05, 0.91, 0.05)
            u = float(cand[int(np.argmax([matthews_corrcoef(v[n], (v[f"s_{n}"] >= x).astype(int)) for x in cand]))])
        t = tablas["prueba"]; f = metricas(t[n], (t[f"s_{n}"] >= u).astype(int)); f["umbral"] = u
        filas[n] = {k: (float(x) if isinstance(x, (np.floating, float)) else x) for k, x in f.items()}
    hoja[modo] = {"por_clase": filas, "mcc_promedio": float(np.mean([f["mcc"] for f in filas.values()]))}
    print(f"\\n-- {modo} -- MCC promedio {hoja[modo]['mcc_promedio']:.3f}")
    for n, f in filas.items():
        print(f"{n:11s} u={f['umbral']:.2f} MCC={f['mcc']:.3f} recall={f['recall']:.3f} precisión={f['precision']:.3f} "
              f"especificidad={f['especificidad']:.3f}  VP={f['vp']} FP={f['fp']} FN={f['fn']} VN={f['vn']}")
"""),
        code("""
import shutil, torch
shutil.copy(f"{r.save_dir}/weights/best.pt", f"{OUT}/best_{TAG}.pt")
shutil.copy(f"{r.save_dir}/results.csv", f"{OUT}/historial_{TAG}.csv")
resumen = {"tag": TAG, "config": CONFIG, "particion": PARTICION, "semilla": SEMILLA_ENT, "imgsz": IMGSZ, "repeticion_C": REPETIR, "peso_cls": CLS, "imagenes_pegado_D": PEGADO,
           "n": {p: len(l) for p, l in listas.items()}, "epocas": EPOCAS, "min_entrenamiento": MIN_ENT,
           "gpu": torch.cuda.get_device_name(0), "ultralytics": ultralytics.__version__,
           "por_lesion": lesion, "por_hoja": hoja}
json.dump(resumen, open(f"{OUT}/resumen_{TAG}.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: resumen[k] for k in ["tag", "epocas", "min_entrenamiento"]}))
print("RESUMEN_JSON", json.dumps(resumen, ensure_ascii=False))
"""),
    ]

def main():
    for trabajo in sys.argv[1:]:
        config, particion = trabajo.split(":")
        rr = re.fullmatch(r"r([1-9])k([0-4])", particion)
        assert config in "ABCDE" and (particion == "publicada" or particion in [f"ronda{k}" for k in range(5)] or rr)
        semilla, roles = 42, ""
        if rr:
            P = json.loads((AQUI / "particiones_repetidas.json").read_text(encoding="utf-8"))[f"r{rr.group(1)}"]
            semilla, roles = P["semilla"], P[f"k{rr.group(2)}"]
        slug = f"bracol-04-{config.lower()}-{particion}"
        d = AQUI / slug; d.mkdir(exist_ok=True)
        nb = {"cells": cuaderno(config, particion, semilla, roles), "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        (d / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        meta = {"id": f"jhonatanduranalvear/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": ["jhonatanduranalvear/bracol-preparado-v2"], "kernel_sources": [], "competition_sources": [],
                "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print("generado", slug)

if __name__ == "__main__":
    main()
