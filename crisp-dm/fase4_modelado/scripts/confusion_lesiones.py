"""Confusión por lesión de B: para cada caja real, ¿qué predice el modelo encima? (CPU, 1.744 hojas de prueba, modelo de su ronda).
También guarda, por caja predicha sin caja real debajo, la clase real de la hoja (falsas alarmas)."""
from pathlib import Path
import numpy as np, pandas as pd
from ultralytics import YOLO

AQUI = Path(__file__).resolve().parent
DS = AQUI.parents[2] / "datos" / "bracol-preparado-v2"
C = ["roya", "minador", "phoma", "cercospora"]
man = pd.read_csv(DS / "manifiesto.csv")

def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter)

reales, falsas = [], []
for k in range(5):
    m = YOLO(str(AQUI / f"salidas/b-ronda{k}/salida/best_B_ronda{k}.pt"))
    sub = man[man[f"ronda{k}"] == "prueba"]
    paths = [str(DS / "images" / a) for a in sub.archivo]
    for i in range(0, len(paths), 16):
        for res, (_, fila) in zip(m.predict(paths[i:i + 16], imgsz=800, conf=0.25, device="cpu", verbose=False), sub.iloc[i:i + 16].iterrows()):
            W, H = res.orig_shape[1], res.orig_shape[0]
            lab = [l.split() for l in (DS / "labels" / (fila.archivo[:-4] + ".txt")).read_text().split("\n") if l.strip()]
            g = np.array([[float(v) for v in l[:5]] for l in lab]) if lab else np.zeros((0, 5))
            gb = np.c_[(g[:, 1] - g[:, 3] / 2) * W, (g[:, 2] - g[:, 4] / 2) * H, (g[:, 1] + g[:, 3] / 2) * W, (g[:, 2] + g[:, 4] / 2) * H]
            pb, pc = res.boxes.xyxy.numpy(), res.boxes.cls.numpy().astype(int)
            M = iou(gb, pb) if len(gb) and len(pb) else np.zeros((len(gb), len(pb)))
            for j in range(len(gb)):
                cand = np.where(M[j] >= 0.3)[0] if M.shape[1] else []
                if len(cand) == 0: pred = "nada"
                elif (pc[cand] == int(g[j, 0])).any(): pred = C[int(g[j, 0])]
                else: pred = C[pc[cand[np.argmax(M[j, cand])]]]
                reales.append((fila.id_hoja, C[int(g[j, 0])], pred, np.sqrt(g[j, 3] * W * g[j, 4] * H)))
            for q in range(len(pb)):
                if not M.shape[0] or M[:, q].max() < 0.3:
                    falsas.append((fila.id_hoja, C[pc[q]], ",".join(c for c in C if fila[c] == 1) or "sana"))
    print("ronda", k, "lista", flush=True)

R = pd.DataFrame(reales, columns=["id_hoja", "real", "pred", "lado"]); R.to_csv(AQUI / "resultados/confusion_lesiones_B.csv", index=False)
F = pd.DataFrame(falsas, columns=["id_hoja", "pred", "clases_hoja"]); F.to_csv(AQUI / "resultados/falsas_alarmas_B.csv", index=False)
print("\nLesión real (fila) → qué predice encima el modelo, IoU ≥ 0,3, confianza ≥ 0,25 (proporción por fila)")
print(pd.crosstab(R.real, R.pred, normalize="index").round(2).reindex(index=C, columns=C + ["nada"]).to_string())
print(pd.crosstab(R.real, R.pred).reindex(index=C, columns=C + ["nada"]).to_string())
print("\nCajas predichas sin lesión real debajo, por clase predicha:", F.pred.value_counts().to_dict())
for c in ["phoma", "cercospora"]:
    f = F[F.pred == c]
    print(f"  {c}: en hojas que tienen →", {o: round(f.clases_hoja.str.contains(o).mean(), 2) for o in C + ["sana"]})
print("\nLado mediano (px) de lesiones reales acertadas vs perdidas:")
R["ok"] = R.real == R.pred
print(R.groupby(["real", "ok"]).lado.median().round(0).unstack().to_string())
