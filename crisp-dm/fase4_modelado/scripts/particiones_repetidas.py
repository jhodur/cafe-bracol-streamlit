"""Validación cruzada repetida 10×5 (recomendación del profesor Néstor Díaz, 23-nov-2026: 10 repeticiones × 5 pliegues,
cada repetición con semilla distinta para que cambien los pliegues).

Repite EXACTAMENTE el procedimiento de la fase 3 (_generar_nb_prep.py §4.2): MultilabelStratifiedKFold de 5 pliegues
estratificado con 5 columnas (4 enfermedades + "sana") y validación interna del 10 % con semilla + k.
- Repetición 0 = semilla 42 = las columnas ronda0..4 del manifiesto (se verifica que se reproducen idénticas).
- Repeticiones 1..9 = semillas 42 + 100·r.
Salida: particiones_repetidas.json  {"r1": {"semilla": 142, "k0": "EEVP...", ...}, ...}  (E/V/P por hoja, orden del manifiesto)
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold, MultilabelStratifiedShuffleSplit

AQUI = Path(__file__).resolve().parent
man = pd.read_csv(AQUI.parents[2] / "datos" / "bracol-preparado-v2" / "manifiesto.csv")
C = ["roya", "minador", "phoma", "cercospora"]
Y = np.zeros((len(man), 5), dtype=int); Y[:, :4] = man[C].values; Y[:, 4] = (man[C].sum(axis=1) == 0).astype(int)
COD = {"entrenamiento": "E", "validacion": "V", "prueba": "P"}

def particion(semilla):
    pl = np.full(len(man), -1)
    for k, (_, te) in enumerate(MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=semilla).split(np.zeros(len(man)), Y)):
        pl[te] = k
    rondas = {}
    for k in range(5):
        ie = np.where(pl != k)[0]
        a, b = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=semilla + k).split(np.zeros(len(ie)), Y[ie]))
        r = np.full(len(man), "prueba", dtype=object); r[ie[a]] = "entrenamiento"; r[ie[b]] = "validacion"
        rondas[k] = r
    return rondas

base = particion(42)
for k in range(5):
    assert (base[k] == man[f"ronda{k}"].values).all(), f"la ronda {k} no reproduce la fase 3"
print("semilla 42 reproduce exactamente las 5 rondas del manifiesto: OK")

out = {}
for rep in range(1, 10):
    s = 42 + 100 * rep
    rs = particion(s)
    out[f"r{rep}"] = {"semilla": s, **{f"k{k}": "".join(COD[x] for x in rs[k]) for k in range(5)}}
    prueba = np.stack([rs[k] == "prueba" for k in range(5)])
    assert (prueba.sum(axis=0) == 1).all()                      # cada hoja en prueba exactamente una vez
    igual = np.mean([(rs[k] == base[k]).mean() for k in range(5)])
    print(f"r{rep} semilla {s}: cada hoja en prueba 1 vez OK · coincidencia de roles con la repetición 0: {igual:.0%} · "
          f"cercospora en prueba por pliegue {[int(man.cercospora[rs[k] == 'prueba'].sum()) for k in range(5)]}")
(AQUI / "particiones_repetidas.json").write_text(json.dumps(out), encoding="utf-8")
