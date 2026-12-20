"""Genera el cuaderno de análisis exploratorio profundo de BRACOL (CRISP-DM, fase 2).

Uso:  python _generar_nb_eda.py          (escribe 02_EDA_profundo_BRACOL.ipynb)
      python _generar_nb_eda.py --run    (además lo ejecuta completo)
"""

import json
import pathlib
import sys

BASE = pathlib.Path(__file__).resolve().parent
SALIDA = BASE / "02_EDA_profundo_BRACOL.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


C = []

C.append(md("""
# Análisis exploratorio profundo de BRACOL

**Proyecto del curso Aprendizaje de Máquina en BioInformática · CRISP-DM, fase 2: Comprensión de los datos**
Jhonatan Durán Alvear · Universidad del Cauca · octubre de 2026

---

En la asesoría del 20 de octubre el profesor Néstor Díaz pidió no fijar la resolución de entrenamiento a priori,
sino **analizar estadísticamente las fotos y las cajas, en crudo y después del escalado, y tomar una decisión
argumentada**. Este cuaderno hace ese análisis.

Preguntas que responde:

1. ¿Cómo son las fotos y las anotaciones? ¿Hay problemas de calidad?
2. ¿Qué tamaño tienen las lesiones de cada clase en la foto original?
3. ¿Qué les pasa a esas lesiones cuando la foto se reduce para entrenar (640, 800, 960, 1.024, 1.280 píxeles)?
4. ¿Cuántas **hojas** quedarían en riesgo de no detectarse en cada resolución, que es la decisión que le importa al caficultor?
5. ¿Cuánto cuesta en memoria y tiempo de GPU cada resolución?
6. Con todo lo anterior, ¿qué resolución conviene, y por qué?

También responde una pregunta que surgió en la asesoría: **¿se pueden descartar las cajas más pequeñas?**
"""))

C.append(md("## 1. Carga de los datos"))
C.append(code("""
import glob, os, re, time, math, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from PIL import Image

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

RAIZ = "../datos/bracol/BRACOL_REVIEWED_ANNOTATIONS/BRACOL_REVIEWED"
ORDEN_ARCHIVO = ["cercospora", "minador", "phoma", "roya"]       # orden de los índices en los archivos de BRACOL
CLASES = ["roya", "phoma", "minador", "cercospora"]               # orden en que se reportan
COLOR = {"roya": "#C8571B", "phoma": "#0E6B60", "minador": "#45C2B0", "cercospora": "#6B4E9B"}

filas_img, filas_caja = [], []
for ruta in sorted(glob.glob(f"{RAIZ}/*/images/*.jpg")):
    particion = ruta.replace(os.sep, "/").split("/")[-3]
    nombre = os.path.basename(ruta)
    ident = int(re.match(r"^(\\d+)_jpg", nombre).group(1))
    etiqueta = os.path.join(os.path.dirname(os.path.dirname(ruta)), "labels", nombre[:-4] + ".txt")
    ancho, alto = Image.open(ruta).size
    lineas = [l.split() for l in open(etiqueta).read().splitlines() if l.strip()]
    for l in lineas:
        c, cx, cy, w, h = int(l[0]), *map(float, l[1:5])
        filas_caja.append(dict(id=ident, clase=ORDEN_ARCHIVO[c], cx=cx, cy=cy, w=w, h=h))
    filas_img.append(dict(id=ident, archivo=ruta, particion_publicada=particion, ancho=ancho, alto=alto,
                          n_cajas=len(lineas)))

imgs = pd.DataFrame(filas_img).set_index("id")
cajas = pd.DataFrame(filas_caja)
print(f"{len(imgs)} imágenes · {len(cajas)} cajas")
"""))

C.append(md("""
## 2. Descripción general

### 2.1 Las fotos
"""))
C.append(code("""
print("Tamaños de imagen:", imgs.groupby(["ancho", "alto"]).size().to_dict())
print("Imágenes por partición publicada:", imgs.particion_publicada.value_counts().to_dict())
"""))
C.append(md("""
Todas las fotos miden exactamente **2.048 × 1.024 píxeles**: la misma proporción 2:1 y la misma resolución. Eso
simplifica el análisis del escalado, porque el factor de reducción es el mismo para todas.
"""))

C.append(md("### 2.2 Clases: lesiones y hojas"))
C.append(code("""
presencia = pd.crosstab(cajas.id, cajas.clase).reindex(imgs.index, fill_value=0)[CLASES]
tabla = pd.DataFrame({
    "lesiones (cajas)": cajas.clase.value_counts().reindex(CLASES),
    "hojas con la clase": (presencia > 0).sum(),
})
tabla["% de lesiones"] = (100 * tabla["lesiones (cajas)"] / len(cajas)).round(1)
tabla["% de hojas"] = (100 * tabla["hojas con la clase"] / len(imgs)).round(1)
tabla["lesiones por hoja (mediana)"] = [int(presencia.loc[presencia[c] > 0, c].median()) for c in CLASES]
tabla["lesiones por hoja (máximo)"] = [int(presencia[c].max()) for c in CLASES]
tabla
"""))
C.append(code("""
n_clases = (presencia > 0).sum(axis=1)
print("Hojas según cuántas clases tienen:", n_clases.value_counts().sort_index().to_dict())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for c in CLASES:
    v = presencia.loc[presencia[c] > 0, c]
    ax[0].hist(v, bins=np.arange(1, 60, 1), histtype="step", lw=1.8, color=COLOR[c], label=c)
ax[0].set_xlabel("lesiones de esa clase en la hoja"); ax[0].set_ylabel("hojas"); ax[0].set_yscale("log")
ax[0].set_title("¿Cuántas lesiones tiene una hoja afectada?"); ax[0].legend()
co = pd.DataFrame([[((presencia[a] > 0) & (presencia[b] > 0)).sum() for b in CLASES] for a in CLASES], index=CLASES, columns=CLASES)
im = ax[1].imshow(co, cmap="Greens"); ax[1].set_xticks(range(4), CLASES, rotation=30); ax[1].set_yticks(range(4), CLASES)
for i in range(4):
    for j in range(4): ax[1].text(j, i, co.iloc[i, j], ha="center", va="center", fontsize=9)
ax[1].set_title("Hojas que comparten dos clases (diagonal: total)")
plt.tight_layout(); plt.show()
"""))
C.append(md("""
Dos rasgos estructurales del problema:

- **La roya tiene muchas lesiones por hoja** (la mediana es varias veces la de las otras clases). Eso importa más
  adelante: para acertar que una hoja tiene roya basta con encontrar una de muchas lesiones.
- **Las clases se superponen en la misma hoja**, sobre todo roya con phoma. El problema es multietiqueta.
"""))

C.append(md("""
## 3. Verificación de calidad

Se revisa que las coordenadas estén dentro de la imagen, que no haya cajas degeneradas o repetidas, y qué son las
hojas sin ninguna caja.
"""))
C.append(code("""
fuera = ((cajas.cx - cajas.w / 2 < -1e-6) | (cajas.cx + cajas.w / 2 > 1 + 1e-6) |
         (cajas.cy - cajas.h / 2 < -1e-6) | (cajas.cy + cajas.h / 2 > 1 + 1e-6))
cajas["ancho_px"] = cajas.w * 2048
cajas["alto_px"] = cajas.h * 1024
cajas["lado_px"] = np.sqrt(cajas.ancho_px * cajas.alto_px)          # lado de un cuadrado de igual área
cajas["lado_min_px"] = np.minimum(cajas.ancho_px, cajas.alto_px)
cajas["area_frac"] = cajas.w * cajas.h

def iou(a, b):
    ax1, ay1, ax2, ay2 = a.cx - a.w/2, a.cy - a.h/2, a.cx + a.w/2, a.cy + a.h/2
    bx1, by1, bx2, by2 = b.cx - b.w/2, b.cy - b.h/2, b.cx + b.w/2, b.cy + b.h/2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih; union = a.w*a.h + b.w*b.h - inter
    return inter / union if union > 0 else 0

repetidas = 0
for (_, _), g in cajas.groupby(["id", "clase"]):
    r = list(g.itertuples())
    repetidas += sum(iou(r[i], r[j]) > 0.9 for i in range(len(r)) for j in range(i + 1, len(r)))

print("Cajas que salen de la imagen:", int(fuera.sum()))
print("Cajas con algún lado menor de 1 píxel en la foto original:", int((cajas.lado_min_px < 1).sum()))
print("Pares de cajas de la misma clase casi idénticas (IoU > 0,9):", repetidas)
print("Hojas sin ninguna caja:", int((imgs.n_cajas == 0).sum()))
"""))
C.append(code("""
sanas = imgs[imgs.n_cajas == 0].sample(6, random_state=1)
fig, ax = plt.subplots(2, 3, figsize=(11, 3.6))
for a, (i, r) in zip(ax.ravel(), sanas.iterrows()):
    a.imshow(Image.open(r.archivo).reduce(8)); a.set_title(f"hoja {i}", fontsize=9); a.axis("off")
fig.suptitle("Muestra de hojas sin ninguna caja", y=1.0); plt.tight_layout(); plt.show()
"""))
C.append(md("""
Las hojas sin cajas se ven sin lesiones: corresponden a las hojas sanas del dataset original, no a datos faltantes.
Las cajas con un lado menor de un píxel son errores de anotación (no hay lesión de ese tamaño): se excluyen desde
aquí y también se eliminarán en la preparación de los datos.
"""))
C.append(code("""
degeneradas = cajas[cajas.lado_min_px < 1]
print("Cajas degeneradas por clase:", degeneradas.clase.value_counts().to_dict())
print(degeneradas[["id", "clase", "ancho_px", "alto_px"]].round(2).to_string(index=False))
cajas = cajas[cajas.lado_min_px >= 1].reset_index(drop=True)
print(f"Cajas que siguen en el análisis: {len(cajas)}")
"""))
C.append(md("""
Las cajas degeneradas no son cajas fuera de la hoja: son cajas **deformes, prácticamente sin área**, con un lado de
menos de un píxel en una foto de 2.048 × 1.024. Ninguna lesión real tiene ese tamaño; lo más probable es un clic
accidental al anotar.

### 3.1 ¿Hay cajas por fuera de la hoja?

Ninguna caja sale de la imagen, pero una caja podría estar dentro de la foto y fuera de la hoja, sobre el fondo. Se
separa la hoja del fondo con un umbral de color (el fondo es claro y poco saturado; ver la sección 8) y se revisa si
el centro de cada caja cae sobre la hoja.
"""))
C.append(code("""
def mascara_hoja(ruta):
    im = cv2.resize(cv2.imread(ruta), (512, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 60) | (hsv[..., 2] < 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return cv2.dilate((lab == k).astype(np.uint8), np.ones((7, 7), np.uint8))   # margen de unos píxeles

sobre_hoja = []
for i, g in cajas.groupby("id"):
    m = mascara_hoja(imgs.loc[i, "archivo"])
    for r in g.itertuples():
        sobre_hoja.append((r.Index, bool(m[min(255, int(r.cy * 256)), min(511, int(r.cx * 512))])))
cajas["centro_en_hoja"] = pd.Series(dict(sobre_hoja))
fuera_hoja = cajas[~cajas.centro_en_hoja]
print(f"Cajas con el centro fuera de la hoja: {len(fuera_hoja)} de {len(cajas)}")
print("Por clase:", fuera_hoja.clase.value_counts().to_dict())
"""))
C.append(code("""
COLOR_BGR = {"roya": (27, 87, 200), "phoma": (120, 0, 230), "minador": (0, 210, 255), "cercospora": (230, 90, 40)}
casos = fuera_hoja.id.drop_duplicates().iloc[:6]
fig, ax = plt.subplots(2, 3, figsize=(13, 4.6))
for a, i in zip(ax.ravel(), casos):
    im = cv2.imread(imgs.loc[i, "archivo"])
    for r in cajas[cajas.id == i].itertuples():
        x1, y1 = int((r.cx - r.w / 2) * 2048), int((r.cy - r.h / 2) * 1024)
        x2, y2 = int((r.cx + r.w / 2) * 2048), int((r.cy + r.h / 2) * 1024)
        cv2.rectangle(im, (x1, y1), (x2, y2), COLOR_BGR[r.clase], 10 if not r.centro_en_hoja else 4)
    a.imshow(cv2.cvtColor(cv2.resize(im, (512, 256)), cv2.COLOR_BGR2RGB)); a.set_title(f"hoja {i}", fontsize=9); a.axis("off")
plt.suptitle("Hojas con alguna caja cuyo centro cae fuera de la hoja (trazo grueso)", y=1.0); plt.tight_layout(); plt.show()
"""))
C.append(md("""
Al abrir los casos, **no son errores de anotación**. Son casi todos de phoma, y la phoma necrosa el tejido: en los
bordes la hoja queda rota o con huecos. La caja enmarca bien la lesión, pero su centro cae justo sobre el hueco o el
borde, donde ya no hay hoja. Estas cajas **se conservan**: son un rasgo propio de la phoma que el modelo debe
aprender.

**Resumen de la verificación de calidad:** se excluyen solo las 7 cajas degeneradas. No hay cajas fuera de la
imagen, ni cajas repetidas, ni cajas sobre el fondo; las que parecen estar fuera de la hoja son lesiones de borde.
"""))

C.append(md("""
## 4. Tamaño de las lesiones en la foto original

Para comparar cajas de formas distintas se usa el **lado equivalente**: el lado de un cuadrado de la misma área que
la caja, en píxeles de la foto original (2.048 × 1.024). También se registra el **lado menor**, que es el que se
pierde primero al reducir la imagen.
"""))
C.append(code("""
resumen = cajas.groupby("clase").lado_px.describe(percentiles=[.1, .25, .5, .75, .9])[["count", "10%", "25%", "50%", "75%", "90%", "max"]]
resumen = resumen.reindex(CLASES).round(0).astype(int)
resumen.columns = ["lesiones", "p10", "p25", "mediana", "p75", "p90", "máximo"]
print("Lado equivalente de la lesión, en píxeles de la foto original")
resumen
"""))
C.append(code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
bins = np.logspace(np.log10(3), np.log10(1500), 50)
for c in CLASES:
    ax[0].hist(cajas.loc[cajas.clase == c, "lado_px"], bins=bins, histtype="step", lw=1.8, color=COLOR[c], label=c, density=True)
ax[0].set_xscale("log"); ax[0].set_xlabel("lado equivalente (px, foto original)"); ax[0].set_ylabel("densidad")
ax[0].set_title("Distribución del tamaño por clase"); ax[0].legend()
datos = [cajas.loc[cajas.clase == c, "lado_px"] for c in CLASES]
b = ax[1].boxplot(datos, labels=CLASES, showfliers=False, patch_artist=True)
for p, c in zip(b["boxes"], CLASES): p.set_facecolor(COLOR[c]); p.set_alpha(0.6)
ax[1].set_yscale("log"); ax[1].set_ylabel("lado equivalente (px)"); ax[1].set_title("Comparación por clase (sin atípicos)")
plt.tight_layout(); plt.show()
"""))
C.append(code("""
asp = (cajas.ancho_px / cajas.alto_px)
print("Relación ancho/alto de las cajas (mediana por clase):", asp.groupby(cajas.clase).median().reindex(CLASES).round(2).to_dict())
por_hoja = cajas.groupby(["id", "clase"]).agg(n=("lado_px", "size"), mediana=("lado_px", "median")).reset_index()
fig, ax = plt.subplots(figsize=(6.5, 4))
for c in CLASES:
    d = por_hoja[por_hoja.clase == c]
    ax.scatter(d.n, d.mediana, s=10, alpha=0.5, color=COLOR[c], label=c)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("lesiones de la clase en la hoja"); ax.set_ylabel("lado mediano (px)")
ax.set_title("Hojas con muchas lesiones tienen lesiones más pequeñas"); ax.legend(); plt.tight_layout(); plt.show()
"""))
C.append(md("""
La roya es la clase de lesiones más pequeñas y, a la vez, la de más lesiones por hoja. El minador es la de lesiones
más grandes. La phoma y la cercospora quedan en medio. Las hojas con muchas lesiones tienden a tener lesiones más
pequeñas: es el patrón típico de una infección de roya que avanza con muchos puntos.
"""))

C.append(md("""
## 5. Qué les pasa a las lesiones cuando se reduce la foto

Para entrenar, YOLO reduce cada foto hasta que su lado largo mide el tamaño de entrada elegido (S). Como todas las
fotos miden 2.048 de ancho, el factor es el mismo para todas: **S / 2.048**. A 640 píxeles cada lesión queda a
menos de un tercio de su tamaño.

**Umbrales de referencia.** No hay un tamaño exacto por debajo del cual un detector deje de ver un objeto, pero hay
dos referencias usadas en la literatura:

- **8 y 16 píxeles:** la cuadrícula más fina de YOLOv12 divide la imagen en celdas de 8 × 8 píxeles. Un objeto
  más pequeño que una celda deja muy poca información en esa capa; uno de menos de dos celdas (16 píxeles), poca.
- **32 × 32 píxeles:** el benchmark COCO (Lin et al., 2014) llama "pequeños" a los objetos de área menor a 32² píxeles.
  Son los que peor detectan, en general, todos los modelos.

Se usan como **referencia para comparar resoluciones**, no como frontera real de detección.
"""))
C.append(code("""
CANDIDATAS = [640, 800, 960, 1024, 1280, 1600, 2048]
filas = []
for S in CANDIDATAS:
    f = S / 2048
    for c in CLASES:
        d = cajas[cajas.clase == c]
        filas.append(dict(S=S, clase=c,
                          lado_mediano=round(float((d.lado_px * f).median()), 1),
                          pct_bajo_8=round(100 * float((d.lado_min_px * f < 8).mean()), 1),
                          pct_bajo_16=round(100 * float((d.lado_min_px * f < 16).mean()), 1),
                          pct_area_bajo_32=round(100 * float(((d.lado_px * f) ** 2 < 32 ** 2).mean()), 1)))
    filas.append(dict(S=S, clase="todas",
                      lado_mediano=round(float((cajas.lado_px * f).median()), 1),
                      pct_bajo_8=round(100 * float((cajas.lado_min_px * f < 8).mean()), 1),
                      pct_bajo_16=round(100 * float((cajas.lado_min_px * f < 16).mean()), 1),
                      pct_area_bajo_32=round(100 * float(((cajas.lado_px * f) ** 2 < 32 ** 2).mean()), 1)))
escala = pd.DataFrame(filas)
for col, txt in [("pct_bajo_8", "lado menor < 8 px"), ("pct_bajo_16", "lado menor < 16 px"), ("pct_area_bajo_32", "área < 32² px (pequeños según COCO)")]:
    print(f"\\n% de lesiones con {txt}")
    print(escala.pivot(index="S", columns="clase", values=col)[CLASES + ["todas"]].to_string())
"""))
C.append(code("""
print("Lado mediano de la lesión (px) en cada resolución")
escala.pivot(index="S", columns="clase", values="lado_mediano")[CLASES]
"""))
C.append(code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for c in CLASES:
    d = escala[escala.clase == c]
    ax[0].plot(d.S, d.pct_bajo_16, "o-", color=COLOR[c], label=c)
    ax[1].plot(d.S, d.pct_area_bajo_32, "o-", color=COLOR[c], label=c)
ax[0].set_title("Lesiones con lado menor < 16 px"); ax[1].set_title("Lesiones 'pequeñas' según COCO (área < 32²)")
for a in ax:
    a.set_xlabel("resolución de entrada S (px)"); a.set_ylabel("% de lesiones"); a.set_xticks(CANDIDATAS); a.tick_params(axis="x", rotation=45)
    a.axvline(640, ls=":", color="gray"); a.legend()
plt.tight_layout(); plt.show()
"""))
C.append(md("""
El umbral de 8 píxeles casi no distingue entre resoluciones: incluso a 640 menos del 5 % de las lesiones queda por
debajo. Los de 16 píxeles y 32² sí muestran el efecto, y lo concentran en la roya: a 640 píxeles más de la mitad de
sus lesiones tiene el lado menor por debajo de 16 píxeles, y casi nueve de cada diez son "pequeñas" según COCO.
"""))

C.append(md("""
### 5.1 Verlo en una lesión real

Una zona de una hoja con roya, reducida a cada resolución y ampliada de nuevo para poder compararla.
"""))
C.append(code("""
c_ej = cajas[(cajas.clase == "roya")].copy()
hoja_ej = c_ej.groupby("id").size().sort_values().index[len(c_ej.groupby("id")) * 3 // 4]
d_ej = c_ej[c_ej.id == hoja_ej].sort_values("lado_px").iloc[len(c_ej[c_ej.id == hoja_ej]) // 2]
foto = Image.open(imgs.loc[hoja_ej, "archivo"]).convert("RGB")
cx, cy = d_ej.cx * 2048, d_ej.cy * 1024
recorte = (int(cx - 120), int(cy - 60), int(cx + 120), int(cy + 60))
fig, ax = plt.subplots(1, 5, figsize=(13, 2.2))
for a, S in zip(ax, [2048, 1280, 960, 800, 640]):
    f = S / 2048
    red = foto.resize((S, S // 2), Image.BILINEAR)
    zona = red.crop(tuple(int(v * f) for v in recorte)).resize((240, 120), Image.NEAREST)
    a.imshow(zona); a.set_title(f"{S} px · lesión ≈ {d_ej.lado_px * f:.0f} px", fontsize=9); a.axis("off")
plt.suptitle(f"Hoja {hoja_ej}: la misma zona a distintas resoluciones", y=1.05); plt.show()
"""))

C.append(md("""
## 6. El riesgo que importa: hojas, no lesiones

El objetivo del proyecto es decir si **la hoja** tiene cada enfermedad. Para eso basta con detectar una de sus
lesiones, y la más fácil de detectar es la más grande. Por eso la pregunta útil no es cuántas lesiones quedan
diminutas, sino **en cuántas hojas hasta la lesión más grande de una clase queda por debajo del umbral**. En esas
hojas la clase está realmente en riesgo de pasar desapercibida.
"""))
C.append(code("""
mayor = cajas.groupby(["id", "clase"]).lado_min_px.max().reset_index()
filas = []
for S in CANDIDATAS:
    f = S / 2048
    for c in CLASES:
        d = mayor[mayor.clase == c]
        filas.append(dict(S=S, clase=c, hojas=len(d),
                          en_riesgo=int((d.lado_min_px * f < 16).sum()),
                          en_riesgo_32=int((d.lado_min_px * f < 32).sum())))
riesgo = pd.DataFrame(filas)
riesgo["% en riesgo"] = (100 * riesgo.en_riesgo / riesgo.hojas).round(1)
riesgo["% en riesgo (32 px)"] = (100 * riesgo.en_riesgo_32 / riesgo.hojas).round(1)
print("% de hojas en las que incluso la lesión más grande de la clase queda con lado menor < 16 px")
print(riesgo.pivot(index="S", columns="clase", values="% en riesgo")[CLASES].to_string())
print("\\nMismo cálculo con un umbral más exigente, 32 px")
print(riesgo.pivot(index="S", columns="clase", values="% en riesgo (32 px)")[CLASES].to_string())
"""))
C.append(code("""
comp = escala[escala.clase.isin(CLASES)].merge(riesgo, on=["S", "clase"])
fig, ax = plt.subplots(figsize=(7, 3.8))
for c in CLASES:
    d = comp[comp.clase == c]
    ax.plot(d.S, d.pct_bajo_16, "o--", color=COLOR[c], alpha=0.5)
    ax.plot(d.S, d["% en riesgo"], "o-", color=COLOR[c], label=c)
ax.set_xlabel("resolución de entrada S (px)"); ax.set_ylabel("%"); ax.set_xticks(CANDIDATAS); ax.tick_params(axis="x", rotation=45)
ax.set_title("Lesiones bajo 16 px (punteado) contra hojas en riesgo (continuo)"); ax.legend(); plt.tight_layout(); plt.show()
"""))
C.append(md("""
La diferencia entre las dos curvas explica algo que ya se observó en la prueba piloto: a 640 píxeles el modelo deja
escapar muchas lesiones de roya, pero casi ninguna **hoja** con roya. Muchas lesiones quedan diminutas, pero casi
todas las hojas tienen alguna lesión de tamaño suficiente.
"""))

C.append(md("""
## 7. ¿Se pueden descartar las cajas más pequeñas?

En la asesoría se preguntó si convenía eliminar las cajas por debajo de un tamaño mínimo. El profesor advirtió que
eso sería tratarlas como datos atípicos, que no lo son: una lesión pequeña puede ser la enfermedad en una etapa
temprana. Los datos permiten medir qué se perdería.
"""))
C.append(code("""
filas = []
for umbral in [8, 16, 24, 32]:          # umbral sobre el lado menor, en px de la foto original
    quedan = cajas[cajas.lado_min_px >= umbral]
    for c in CLASES:
        hojas_antes = cajas.loc[cajas.clase == c, "id"].nunique()
        hojas_despues = quedan.loc[quedan.clase == c, "id"].nunique()
        filas.append(dict(umbral_px=umbral, clase=c,
                          cajas_eliminadas_pct=round(100 * (1 - (quedan.clase == c).sum() / (cajas.clase == c).sum()), 1),
                          hojas_que_pierden_la_clase=hojas_antes - hojas_despues))
descarte = pd.DataFrame(filas)
descarte.pivot(index="umbral_px", columns="clase", values="hojas_que_pierden_la_clase")[CLASES]
"""))
C.append(md("""
La tabla cuenta, para cada umbral (en píxeles de la foto original), cuántas hojas **dejarían de tener esa clase**
si se eliminaran sus cajas pequeñas: hojas que el experto sí marcó como enfermas y que el modelo aprendería como
sanas. Eso cambia la etiqueta de la hoja, justo en los casos de infección temprana. **Las cajas pequeñas se
conservan.** Solo se eliminan las degeneradas de la sección 3.
"""))

C.append(md("""
## 8. Cuánto de la foto ocupa la hoja

Si la hoja ocupa solo una parte de la foto, recortarla antes de reducir la imagen daría más píxeles por lesión sin
aumentar el costo. La hoja se separa del fondo con un umbral simple de color (el fondo es gris y poco saturado).
"""))
C.append(code("""
def caja_de_la_hoja(ruta):
    im = cv2.resize(cv2.imread(ruta), (512, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 60) | (hsv[..., 2] < 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = st[k]
    fondo = hsv[..., 2][lab != k]
    return w / 512, h / 256, a / (512 * 256), float(np.median(fondo))

t0 = time.time()
ocup = pd.DataFrame([caja_de_la_hoja(r) for r in imgs.archivo], index=imgs.index,
                    columns=["ancho_hoja", "alto_hoja", "area_hoja", "brillo_fondo"])
imgs = imgs.join(ocup)
print(f"Segmentadas {len(imgs)} hojas en {time.time() - t0:.0f} s")
imgs[["ancho_hoja", "alto_hoja", "area_hoja"]].describe(percentiles=[.1, .5, .9]).round(2)
"""))
C.append(code("""
ganancia = 1 / imgs.ancho_hoja.clip(upper=1)
print(f"Ganancia de resolución si se recorta a la hoja: mediana ×{ganancia.median():.2f}, p10 ×{ganancia.quantile(.1):.2f}, p90 ×{ganancia.quantile(.9):.2f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].hist(100 * imgs.ancho_hoja, bins=30, color="#0E6B60"); ax[0].set_xlabel("ancho de la hoja (% del ancho de la foto)"); ax[0].set_ylabel("fotos")
ax[0].set_title("La hoja ocupa casi todo el ancho")
ax[1].hist(imgs.brillo_fondo, bins=30, color="#5E706D"); ax[1].set_xlabel("brillo mediano del fondo (0–255)")
ax[1].set_title("Variación de iluminación entre fotos")
plt.tight_layout(); plt.show()
"""))
C.append(md("""
La hoja ya llena casi todo el ancho de la foto, así que recortarla daría una ganancia de resolución pequeña. No es
una alternativa que reemplace aumentar la resolución de entrada. El brillo del fondo varía entre fotos: la
iluminación no es uniforme, lo que justifica conservar los aumentos de brillo y color durante el entrenamiento.
"""))

C.append(md("## 9. Dónde aparecen las lesiones en la foto"))
C.append(code("""
fig, ax = plt.subplots(1, 4, figsize=(13, 2.4))
for a, c in zip(ax, CLASES):
    d = cajas[cajas.clase == c]
    a.hist2d(d.cx, d.cy, bins=[32, 16], range=[[0, 1], [0, 1]], cmap="magma")
    a.invert_yaxis(); a.set_title(c); a.set_xticks([]); a.set_yticks([])
plt.suptitle("Densidad de centros de lesión sobre la foto", y=1.05); plt.show()
"""))
C.append(md("""
Las lesiones se reparten por toda la hoja y siguen su forma alargada, sin zonas vacías marcadas. Los aumentos de
traslación y volteo que usa el entrenamiento son coherentes con esta distribución.
"""))

C.append(md("""
## 10. Estadística descriptiva: cómo se distribuyen las variables

Esta sección resume, con medidas estadísticas clásicas, todas las variables del dataset: las de cada lesión (caja)
y las de cada hoja (foto). Para cada una se reporta:

| Medida | Qué dice |
|---|---|
| Media y mediana | El centro de la distribución. Si la media es mucho mayor que la mediana, hay una cola de valores grandes |
| Varianza y desviación estándar | Cuánto se dispersan los valores alrededor de la media (la desviación, en las mismas unidades) |
| Coeficiente de variación (CV) | Desviación ÷ media, en %: permite comparar la dispersión de variables con escalas distintas |
| Rango intercuartílico (RIC) | Ancho del 50 % central de los datos; no lo afectan los valores extremos |
| Asimetría | 0 si es simétrica; positiva si tiene cola larga hacia valores altos |
| Curtosis (exceso) | 0 como la normal; positiva si tiene colas más pesadas y más valores extremos |

### 10.1 Diccionario de variables
"""))
C.append(md("""
| Variable | Nivel | Descripción | Tipo | Unidad |
|---|---|---|---|---|
| clase | Lesión | Roya, phoma, minador o cercospora | Categórica | — |
| ancho_px, alto_px | Lesión | Ancho y alto de la caja en la foto original | Continua | píxeles |
| lado_px | Lesión | Lado de un cuadrado de igual área que la caja | Continua | píxeles |
| area_pct | Lesión | Área de la caja como porcentaje de la foto | Continua | % |
| aspecto | Lesión | Ancho ÷ alto de la caja | Continua | — |
| cx, cy | Lesión | Posición del centro de la caja en la foto (0 a 1) | Continua | proporción |
| n_lesiones | Hoja | Número total de cajas en la hoja | Discreta | conteo |
| n_clases | Hoja | Número de clases distintas en la hoja | Discreta | conteo |
| ancho_hoja, area_hoja | Hoja | Ancho y área de la hoja como proporción de la foto | Continua | proporción |
| brillo_fondo | Hoja | Brillo mediano del fondo (0 a 255) | Continua | nivel de gris |
"""))
C.append(md("### 10.2 Variables de cada lesión"))
C.append(code("""
from scipy import stats

def resumen_estadistico(serie):
    s = pd.Series(serie).dropna().astype(float)
    q1, q3 = s.quantile([0.25, 0.75])
    return pd.Series({
        "n": len(s), "media": s.mean(), "mediana": s.median(), "varianza": s.var(), "desv. estándar": s.std(),
        "CV %": 100 * s.std() / s.mean() if s.mean() else np.nan, "mín": s.min(), "p25": q1, "p75": q3,
        "máx": s.max(), "RIC": q3 - q1, "asimetría": stats.skew(s), "curtosis": stats.kurtosis(s),
    })

cajas["area_pct"] = 100 * cajas.area_frac
cajas["aspecto"] = cajas.ancho_px / cajas.alto_px
VARS_CAJA = ["ancho_px", "alto_px", "lado_px", "area_pct", "aspecto", "cx", "cy"]
tab_caja = pd.DataFrame({v: resumen_estadistico(cajas[v]) for v in VARS_CAJA}).T
tab_caja.round(3)
"""))
C.append(md("@@INTERP_CAJA@@"))
C.append(md("### 10.3 El tamaño de la lesión, clase por clase"))
C.append(code("""
tab_lado = pd.DataFrame({c: resumen_estadistico(cajas.loc[cajas.clase == c, "lado_px"]) for c in CLASES}).T
tab_lado.round(2)
"""))
C.append(code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
xs = np.linspace(np.log10(5), np.log10(800), 400)
for c in CLASES:
    v = cajas.loc[cajas.clase == c, "lado_px"]
    kde = stats.gaussian_kde(np.log10(v))
    ax[0].plot(10 ** xs, kde(xs), color=COLOR[c], lw=2, label=c)
    ax[0].axvline(v.median(), color=COLOR[c], lw=1.2)
    ax[0].axvline(v.mean(), color=COLOR[c], lw=1.2, ls="--")
    ord_v = np.sort(v)
    ax[1].plot(ord_v, np.arange(1, len(ord_v) + 1) / len(ord_v), color=COLOR[c], lw=2, label=c)
ax[0].set_xscale("log"); ax[0].set_xlabel("lado equivalente (px, foto original)"); ax[0].set_ylabel("densidad (escala log)")
ax[0].set_title("Curvas de densidad · línea continua: mediana, punteada: media"); ax[0].legend()
for S, est in [(640, ":"), (800, "-.")]:
    ax[1].axvline(16 * 2048 / S, color="gray", ls=est, lw=1)
    ax[1].text(16 * 2048 / S, 0.62 if S == 640 else 0.32, f" 16 px a {S}", rotation=90, fontsize=8, color="gray", va="bottom")
ax[1].set_xscale("log"); ax[1].set_xlim(10, 800); ax[1].set_xlabel("lado equivalente (px, foto original)"); ax[1].set_ylabel("proporción acumulada")
ax[1].set_title("Curva de distribución acumulada"); ax[1].legend()
plt.tight_layout(); plt.show()
"""))
C.append(md("""
La curva acumulada de la derecha se lee así: el punto donde cada curva cruza una línea vertical gris es la
proporción de lesiones de esa clase que quedan por debajo de 16 píxeles al entrenar a esa resolución.
"""))
C.append(md("""
### 10.4 ¿Qué forma tiene la distribución del tamaño?

Si el tamaño siguiera una distribución normal, sus puntos caerían sobre la recta en un gráfico cuantil-cuantil (Q-Q).
Se compara el tamaño de la lesión de roya en su escala original y en escala logarítmica.
"""))
C.append(code("""
v = cajas.loc[cajas.clase == "roya", "lado_px"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
stats.probplot(v, dist="norm", plot=ax[0]); ax[0].set_title("Lado de la lesión de roya contra la normal")
stats.probplot(np.log(v), dist="norm", plot=ax[1]); ax[1].set_title("Logaritmo del lado contra la normal")
for a in ax:
    a.get_lines()[0].set(markersize=2, color="#C8571B"); a.get_lines()[1].set(color="#0B3D38")
    a.set_xlabel("cuantiles teóricos de la normal"); a.set_ylabel("valores observados ordenados")
plt.tight_layout(); plt.show()
print("Asimetría del lado:", round(stats.skew(v), 2), "| del logaritmo del lado:", round(stats.skew(np.log(v)), 2))
print("Curtosis del lado:", round(stats.kurtosis(v), 2), "| del logaritmo del lado:", round(stats.kurtosis(np.log(v)), 2))
"""))
C.append(md("@@INTERP_FORMA@@"))
C.append(md("""
### 10.5 ¿El tamaño difiere entre clases?

Como el tamaño no es normal, se usa una prueba no paramétrica: **Kruskal-Wallis** compara las cuatro clases a la vez
y, si encuentra diferencias, **Mann-Whitney** compara cada par, con la corrección de Bonferroni por hacer seis
comparaciones. El tamaño del efecto (delta de Cliff) dice qué tan grande es la diferencia: cerca de 0 es
despreciable; por encima de 0,47 en valor absoluto, grande.
"""))
C.append(code("""
grupos = [cajas.loc[cajas.clase == c, "lado_px"] for c in CLASES]
h, p = stats.kruskal(*grupos)
print(f"Kruskal-Wallis: H = {h:.1f}, p = {p:.1e}")

def delta_cliff(a, b):
    u = stats.mannwhitneyu(a, b).statistic
    return 2 * u / (len(a) * len(b)) - 1

filas = []
for i in range(4):
    for j in range(i + 1, 4):
        a, b = grupos[i], grupos[j]
        filas.append(dict(par=f"{CLASES[i]} vs {CLASES[j]}", p_ajustado=min(1, 6 * stats.mannwhitneyu(a, b).pvalue),
                          delta_cliff=round(delta_cliff(a, b), 2)))
tab_mw = pd.DataFrame(filas).set_index("par")
tab_mw["p_ajustado"] = tab_mw.p_ajustado.map(lambda x: f"{x:.1e}")
tab_mw
"""))
C.append(md("@@INTERP_PRUEBA@@"))
C.append(md("### 10.6 Variables de cada hoja"))
C.append(code("""
imgs["n_lesiones"] = imgs.n_cajas
imgs["n_clases"] = n_clases
VARS_HOJA = ["n_lesiones", "n_clases", "ancho_hoja", "area_hoja", "brillo_fondo"]
tab_hoja = pd.DataFrame({v: resumen_estadistico(imgs[v]) for v in VARS_HOJA}).T
tab_hoja.round(3)
"""))
C.append(code("""
conteos = presencia[presencia > 0]
disp = pd.DataFrame({c: {"media": conteos[c].mean(), "varianza": conteos[c].var()} for c in CLASES}).T
disp["varianza / media"] = disp.varianza / disp.media
print("Lesiones por hoja, en las hojas que tienen la clase")
print(disp.round(2).to_string())

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
v = imgs.n_lesiones
ax[0].hist(v, bins=range(0, v.max() + 2), color="#0E6B60")
ax[0].axvline(v.mean(), color="#C8571B", ls="--", label=f"media {v.mean():.1f}"); ax[0].axvline(v.median(), color="#0B3D38", label=f"mediana {v.median():.0f}")
ax[0].set_xlabel("lesiones en la hoja"); ax[0].set_ylabel("hojas"); ax[0].set_title("Lesiones por hoja (todas las clases)"); ax[0].legend()
for a, var, tit in [(ax[1], "area_hoja", "Área de la hoja (proporción de la foto)"), (ax[2], "brillo_fondo", "Brillo del fondo (0–255)")]:
    a.hist(imgs[var], bins=30, color="#5E706D")
    a.axvline(imgs[var].mean(), color="#C8571B", ls="--", label="media"); a.axvline(imgs[var].median(), color="#0B3D38", label="mediana")
    a.set_title(tit); a.legend()
plt.tight_layout(); plt.show()
"""))
C.append(md("@@INTERP_HOJA@@"))
C.append(md("""
### 10.7 Relaciones entre variables

Correlación de Spearman (no exige normalidad ni relación lineal) entre las variables de cada lesión y las de la hoja
a la que pertenece.
"""))
C.append(code("""
rel = cajas.merge(imgs[["n_lesiones", "area_hoja", "brillo_fondo"]], left_on="id", right_index=True)
cols = ["lado_px", "aspecto", "cx", "cy", "n_lesiones", "area_hoja", "brillo_fondo"]
rho = rel[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.2, 5))
im = ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right"); ax.set_yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)): ax.text(j, i, f"{rho.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, fraction=0.046); ax.set_title("Correlación de Spearman"); plt.tight_layout(); plt.show()
"""))
C.append(md("@@INTERP_CORR@@"))

C.append(md("""
## 11. Costo de cada resolución en la GPU de Kaggle

La prueba piloto midió dos puntos en una GPU NVIDIA T4 (15 GB), con YOLOv12-s:

| Resolución | Lote | Memoria de GPU | Tiempo por época |
|---|---:|---:|---:|
| 640 px | 16 | 6,4 GB | ~27 s |
| 1.280 px | 4 | 12,7 GB | ~225 s |

Con dos puntos se estima cómo crecen la memoria por imagen y el tiempo con la resolución, y se extrapola a las
resoluciones intermedias. **Es una estimación**: hay que confirmarla con una corrida corta en Kaggle antes de
entrenar.
"""))
C.append(code("""
mem_img = {640: 6.4 / 16, 1280: 12.7 / 4}                 # GB por imagen del lote
seg_epoca = {640: 27.0, 1280: 225.0}
p_mem = math.log(mem_img[1280] / mem_img[640], 2)          # exponente: memoria ∝ S^p
p_t = math.log(seg_epoca[1280] / seg_epoca[640], 2)
print(f"Memoria por imagen crece como S^{p_mem:.2f}; tiempo por época como S^{p_t:.2f}")

DISPONIBLE = 14.9 * 0.90                                   # GB usables, con margen (la corrida a 1.280 px usó 12,7 GB sin fallar)
filas = []
for S in CANDIDATAS[:5]:
    m = mem_img[640] * (S / 640) ** p_mem
    lote = max(l for l in [1, 2, 4, 8, 16, 32] if l * m <= DISPONIBLE) if m <= DISPONIBLE else 0
    t = seg_epoca[640] * (S / 640) ** p_t
    filas.append(dict(S=S, GB_por_imagen=round(m, 2), lote_max=lote,
                      seg_por_epoca=round(t), horas_100_epocas=round(100 * t / 3600, 1)))
costo = pd.DataFrame(filas).set_index("S")
costo
"""))
C.append(md("""
El costo crece mucho más rápido que el número de píxeles: doblar la resolución multiplicó por ocho la memoria por
imagen y el tiempo, por los módulos de atención de YOLOv12. Por eso la resolución útil no es la más alta posible,
sino la que conserva las lesiones **sin obligar a reducir el lote**, que fue el problema de la corrida a 1.280.
"""))

C.append(md("## 12. Síntesis y decisión argumentada"))
C.append(code("""
sintesis = pd.DataFrame({
    "% lesiones de roya bajo 16 px": escala[escala.clase == "roya"].set_index("S").pct_bajo_16,
    "% lesiones (todas) bajo 16 px": escala[escala.clase == "todas"].set_index("S").pct_bajo_16,
    "% hojas con roya en riesgo": riesgo[riesgo.clase == "roya"].set_index("S")["% en riesgo"],
    "% hojas con cercospora en riesgo": riesgo[riesgo.clase == "cercospora"].set_index("S")["% en riesgo"],
}).join(costo[["lote_max", "horas_100_epocas"]])
sintesis.loc[CANDIDATAS[:5]]
"""))
C.append(md("@@CONCLUSIONES@@"))

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

if __name__ == "__main__":
    conclusiones = (BASE / "_conclusiones_eda.md")
    texto = conclusiones.read_text(encoding="utf-8") if conclusiones.exists() else "*(Conclusiones pendientes: se escriben después de ejecutar.)*"
    interp = {}
    f_interp = BASE / "_interpretaciones_eda.md"
    if f_interp.exists():
        for trozo in f_interp.read_text(encoding="utf-8").split("@@")[1:]:
            clave, _, cuerpo = trozo.partition(chr(10))
            interp[clave.strip()] = cuerpo.strip()
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "markdown" and s.startswith("@@INTERP_"):
            c["source"] = interp.get(s.strip("@"), "*(Interpretación pendiente.)*").splitlines(keepends=True)
    for c in nb["cells"]:
        if c["cell_type"] == "markdown" and "".join(c["source"]) == "@@CONCLUSIONES@@":
            c["source"] = texto.strip("\n").splitlines(keepends=True)
    SALIDA.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("escrito", SALIDA.name, "·", len(C), "celdas")
    if "--run" in sys.argv:
        import nbformat
        from nbclient import NotebookClient
        n = nbformat.read(SALIDA, as_version=4)
        NotebookClient(n, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(BASE)}}).execute()
        nbformat.write(n, SALIDA)
        print("ejecutado sin errores")
