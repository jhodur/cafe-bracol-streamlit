"""Modelo C (YOLOv12-s, 640 px) en ONNX: lee una foto y devuelve las lesiones y el puntaje por enfermedad de la hoja."""
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps

CLASES = ["roya", "minador", "phoma", "cercospora"]
COLORES = {"roya": "#E8590C", "minador": "#7048E8", "phoma": "#C2255C", "cercospora": "#1971C2"}
LADO, UMBRAL = 640, 0.25


def cargar(ruta):
    op = ort.SessionOptions()
    op.intra_op_num_threads = 2
    return ort.InferenceSession(str(ruta), op, providers=["CPUExecutionProvider"])


def abrir(archivo):
    """Abre la foto y respeta el giro con que la guardó el celular."""
    return ImageOps.exif_transpose(Image.open(archivo)).convert("RGB")


def predecir(sesion, imagen, conf_min=0.01, iou=0.7):
    """Lista de cajas {enfermedad, confianza, caja (x1, y1, x2, y2 en la foto original)}."""
    a = np.asarray(imagen)
    h, w = a.shape[:2]
    r = min(LADO / h, LADO / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (LADO - nw) % 32 / 2, (LADO - nh) % 32 / 2
    if (nw, nh) != (w, h):
        a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)
    izq, arr = round(dw - .1), round(dh - .1)
    a = cv2.copyMakeBorder(a, arr, round(dh + .1), izq, round(dw + .1), cv2.BORDER_CONSTANT, value=(114,) * 3)
    x = a.transpose(2, 0, 1)[None].astype(np.float32) / 255
    s = sesion.run(None, {sesion.get_inputs()[0].name: x})[0][0].T      # N x (4 + clases)
    cl = s[:, 4:].argmax(1)
    cf = s[np.arange(len(s)), 4 + cl]
    ok = cf > conf_min
    s, cl, cf = s[ok], cl[ok], cf[ok]
    if not len(s):
        return []
    xy = s[:, :2] - s[:, 2:4] / 2
    cajas = np.concatenate([xy + cl[:, None] * 7680, s[:, 2:4]], 1)      # desplaza por clase: NMS dentro de cada enfermedad
    q = np.array(cv2.dnn.NMSBoxes(cajas.tolist(), cf.tolist(), conf_min, iou)).reshape(-1)[:300]
    out = []
    for i in q:
        x1, y1 = (xy[i] - (izq, arr)) / r
        x2, y2 = (xy[i] + s[i, 2:4] - (izq, arr)) / r
        out.append(dict(enfermedad=CLASES[cl[i]], confianza=float(cf[i]),
                        caja=(max(x1, 0), max(y1, 0), min(x2, w), min(y2, h))))
    return out


def por_hoja(cajas):
    """Puntaje de la hoja por enfermedad: la confianza de su caja más segura."""
    return {c: max((b["confianza"] for b in cajas if b["enfermedad"] == c), default=0.0) for c in CLASES}


def dibujar(imagen, cajas, umbral=UMBRAL):
    im = imagen.copy()
    d = ImageDraw.Draw(im)
    g = max(2, im.width // 350)
    f = ImageFont.load_default(size=max(14, im.width // 55))
    for b in sorted((b for b in cajas if b["confianza"] >= umbral), key=lambda b: b["confianza"]):
        col, t = COLORES[b["enfermedad"]], f"{b['enfermedad']} {b['confianza']:.2f}".replace(".", ",")
        x1, y1, x2, y2 = b["caja"]
        d.rectangle((x1, y1, x2, y2), outline=col, width=g)
        tx0, ty0, tx1, ty1 = d.textbbox((0, 0), t, font=f)
        alto = ty1 + g
        y = y1 - alto if y1 > alto else y2
        d.rectangle((x1, y, x1 + tx1 + 2 * g, y + alto), fill=col)
        d.text((x1 + g, y), t, fill="white", font=f)
    return im


def calidad(imagen):
    """Avisos sobre fotos distintas de las de BRACOL (una hoja, fondo claro, buena luz)."""
    a = np.asarray(imagen.resize((256, max(1, 256 * imagen.height // imagen.width)))).astype(float)
    luz = a.mean(2)
    borde = np.concatenate([luz[:8].ravel(), luz[-8:].ravel(), luz[:, :8].ravel(), luz[:, -8:].ravel()])
    av = []
    if max(imagen.size) < LADO:
        av.append(f"La foto es pequeña ({imagen.width}×{imagen.height} px): las lesiones pequeñas se pueden perder.")
    if luz.mean() < 60:
        av.append("La foto está oscura.")
    if np.median(borde) < 110:
        av.append("El fondo no es claro. El modelo solo se evaluó con una hoja sobre fondo claro.")
    return av
