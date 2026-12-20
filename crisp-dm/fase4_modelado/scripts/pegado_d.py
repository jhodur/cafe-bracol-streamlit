"""Configuración D: copiar y pegar lesiones reales de cercospora y phoma (solo de hojas de entrenamiento de la ronda)
sobre otras hojas de entrenamiento. Se embebe tal cual en el cuaderno de Kaggle (generar_kernels.py) y se prueba en local.

- Banco: recorte de cada caja de cercospora/phoma de las hojas de ENTRENAMIENTO (con margen), nunca de validación/prueba.
- Destino: hojas de entrenamiento; cercospora sobre hojas con roya, phoma o sanas (coinfección); phoma sobre hojas con roya,
  minador o sanas (sus dos fuentes de confusión), con escala 0,6–1,2 para cubrir lesiones pequeñas.
- Pegado con clonación de Poisson (cv2.seamlessClone) y máscara elíptica; giro 90°·k, volteos; la caja nueva no toca
  ninguna caja existente y cae entera sobre la hoja (máscara de hoja por color).
"""
import os
import numpy as np, cv2

CLASES_D = ["roya", "minador", "phoma", "cercospora"]

def leer_cajas(p, W, H):
    out = []
    if os.path.exists(p):
        for l in open(p).read().split("\n"):
            if l.strip():
                c, x, y, w, h = map(float, l.split()[:5])
                out.append([int(c), (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
    return out

def mascara_hoja(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 30)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))   # incluye lesiones pardas dentro de la hoja
    return cv2.erode(m, np.ones((15, 15), np.uint8))

def banco(man, rol, DS, clases=("cercospora", "phoma"), margen=0.15):
    B = {c: [] for c in clases}
    for a in man.archivo[rol == "entrenamiento"]:
        img = None
        for c, x1, y1, x2, y2 in leer_cajas(f"{DS}/labels/{a[:-4]}.txt", 2048, 1024):
            n = CLASES_D[c]
            if n not in B: continue
            if img is None: img = cv2.imread(f"{DS}/images/{a}")
            H, W = img.shape[:2]
            mx, my = (x2 - x1) * margen, (y2 - y1) * margen
            X1, Y1, X2, Y2 = int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(W, x2 + mx)), int(min(H, y2 + my))
            if X2 - X1 >= 12 and Y2 - Y1 >= 12:
                rec = img[Y1:Y2, X1:X2].copy()
                # descarta lesiones del borde: el recorte no puede traer fondo (gris/blanco poco saturado)
                # muchas cercosporas están en el borde de la hoja: el fondo (gris/blanco poco saturado) conectado al
                # marco del recorte se vuelve transparente al pegar; el centro claro de la cercospora no toca el marco
                hsv = cv2.cvtColor(rec, cv2.COLOR_BGR2HSV)
                claro = ((hsv[..., 1] < 40) & (hsv[..., 2] > 120)).astype(np.uint8)
                _, comp = cv2.connectedComponents(claro)
                borde = set(np.unique(np.r_[comp[0], comp[-1], comp[:, 0], comp[:, -1]])) - {0}
                fondo = np.isin(comp, list(borde))
                if fondo.mean() > 0.35: continue
                B[n].append((rec, (x1 - X1, y1 - Y1, x2 - X1, y2 - Y1), a, ~fondo))
    return B

def _choca(b, cajas):
    return any(not (b[2] <= c[1] or b[0] >= c[3] or b[3] <= c[2] or b[1] >= c[4]) for c in cajas)

def pegar(img, cajas, recorte, caja_rel, cls, rng, escala=(0.8, 1.2), hojam=None, intentos=40):
    H, W = img.shape[:2]
    r = recorte; bx1, by1, bx2, by2 = caja_rel
    hm = np.ones(r.shape[:2], np.float32) if hojam is None else hojam.astype(np.float32)
    k = int(rng.integers(4))                       # giro 90°·k con su caja
    for _ in range(k):
        h, w = r.shape[:2]; r = np.ascontiguousarray(np.rot90(r)); hm = np.ascontiguousarray(np.rot90(hm))
        bx1, by1, bx2, by2 = by1, w - bx2, by2, w - bx1
    if rng.random() < 0.5:
        w = r.shape[1]; r = r[:, ::-1].copy(); hm = hm[:, ::-1].copy(); bx1, bx2 = w - bx2, w - bx1
    s = float(rng.uniform(*escala))
    r = cv2.resize(r, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    hm = cv2.resize(hm, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_LINEAR)
    bx1, by1, bx2, by2 = bx1 * s, by1 * s, bx2 * s, by2 * s
    h, w = r.shape[:2]
    if h + 4 >= H or w + 4 >= W: return False
    hoja = mascara_hoja(img)
    for _ in range(intentos):
        x0, y0 = int(rng.integers(2, W - w - 2)), int(rng.integers(2, H - h - 2))
        nb = [x0 + bx1, y0 + by1, x0 + bx2, y0 + by2]
        if hoja[y0:y0 + h, x0:x0 + w].mean() < 0.97 or _choca(nb, cajas): continue
        # mezcla alfa con elipse de borde difuminado: conserva el color real de la lesión (Poisson la oscurecía)
        m = np.zeros((h, w), np.float32)
        cv2.ellipse(m, (w // 2, h // 2), (max(1, int(w * 0.47)), max(1, int(h * 0.47))), 0, 0, 360, 1.0, -1)
        k = max(3, (min(w, h) // 6) | 1)
        m = cv2.GaussianBlur(m * hm, (k, k), 0)[..., None]   # sin fondo del recorte
        zona = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
        # iguala el verde del margen (fuera de la caja de la lesión) al de la hoja destino; la lesión no se toca
        rf = r.astype(np.float32)
        fuera = hm > 0.5; fuera[int(by1):int(np.ceil(by2)), int(bx1):int(np.ceil(bx2))] = False
        if fuera.sum() > 20:
            rf[fuera] += zona[fuera].mean(axis=0) - rf[fuera].mean(axis=0)
        img[y0:y0 + h, x0:x0 + w] = (m * rf + (1 - m) * zona).clip(0, 255).astype(np.uint8)
        cajas.append([cls, *nb])
        return True
    return False

def generar_D(man, rol, DS, W_OUT, seed, n_cer=250, n_pho=150, guardar_muestras=None):
    """Crea W_OUT/images/<hoja>_d<j>.jpg y su etiqueta; devuelve las rutas nuevas."""
    rng = np.random.default_rng(seed)
    B = banco(man, rol, DS)
    ent = man[rol == "entrenamiento"]
    otras = lambda df, cols: df[(df[cols].sum(axis=1) > 0) | (df[CLASES_D].sum(axis=1) == 0)]
    dest = {"cercospora": otras(ent[ent.cercospora == 0], ["roya", "phoma"]),
            "phoma": otras(ent[ent.phoma == 0], ["roya", "minador"])}
    plan = [("cercospora", n_cer, (1, 3), (0.8, 1.2)), ("phoma", n_pho, (1, 2), (0.6, 1.2))]
    nuevas, cuenta, muestras = [], {}, []
    for cls, n, (lo, hi), esc in plan:
        filas = dest[cls].sample(n=n, replace=n > len(dest[cls]), random_state=int(rng.integers(1e9)))
        for j, (_, f) in enumerate(filas.iterrows()):
            img = cv2.imread(f"{DS}/images/{f.archivo}")
            H, W = img.shape[:2]
            cajas = leer_cajas(f"{DS}/labels/{f.archivo[:-4]}.txt", W, H)
            puestas = 0
            for _ in range(int(rng.integers(lo, hi + 1))):
                rec, rel, _src, hm = B[cls][int(rng.integers(len(B[cls])))]
                puestas += pegar(img, cajas, rec, rel, CLASES_D.index(cls), rng, esc, hm)
            if not puestas: continue
            nom = f"{f.archivo[:-4]}_d{cls[0]}{j}"
            cv2.imwrite(f"{W_OUT}/images/{nom}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(f"{W_OUT}/labels/{nom}.txt", "w") as fh:
                for c, x1, y1, x2, y2 in cajas:
                    fh.write(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
            nuevas.append(f"{W_OUT}/images/{nom}.jpg"); cuenta[cls] = cuenta.get(cls, 0) + puestas
            if guardar_muestras and len(muestras) < 8 and j % 20 == 0:
                vis = img.copy()
                for c, x1, y1, x2, y2 in cajas[-puestas:]:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)
                muestras.append(cv2.resize(vis, (1024, 512)))
    if guardar_muestras and muestras:
        while len(muestras) % 2: muestras.append(np.zeros_like(muestras[0]))
        cv2.imwrite(guardar_muestras, np.vstack([np.hstack(muestras[i:i + 2]) for i in range(0, len(muestras), 2)]))
    print(f"D: banco {{'cercospora': {len(B['cercospora'])}, 'phoma': {len(B['phoma'])}}} recortes; "
          f"{len(nuevas)} imágenes nuevas; lesiones pegadas {cuenta}")
    return nuevas
