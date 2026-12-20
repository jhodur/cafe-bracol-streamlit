"""Genera el cuaderno de la fase 3 de CRISP-DM (preparación de los datos) de BRACOL.

Uso:  python _generar_nb_prep.py          (escribe 03_Preparacion_datos_BRACOL.ipynb)
      python _generar_nb_prep.py --run    (además lo ejecuta completo y exporta HTML)
"""
import json, pathlib, subprocess, sys

BASE = pathlib.Path(__file__).resolve().parent
SALIDA = BASE / "03_Preparacion_datos_BRACOL.ipynb"


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": t.strip("\n").splitlines(keepends=True)}


C = []
C.append(md("""
# CRISP-DM, fase 3: preparación de los datos de BRACOL

**Curso:** Aprendizaje de Máquina en BioInformática (Dr. Néstor Díaz) · Maestría en Computación · Universidad del Cauca
**Autor:** Jhonatan Durán Alvear · noviembre de 2026

Este cuaderno convierte las anotaciones **revisadas** de BRACOL, en crudo, en el **conjunto preparado** que usan todos
los experimentos del proyecto. Es el registro ejecutable de cada transformación: cada paso dice **qué** se hace,
**por qué**, y trae una **comprobación automática** (`assert`) que detiene el cuaderno si el resultado no es el esperado.

| Paso | Sección |
|---|---|
| Carga de los datos y fijación de la versión de etiquetas | 1 |
| Limpieza y aseguramiento de la calidad | 2 |
| Ingeniería de atributos: la variable objetivo por hoja | 3 |
| Partición: partición piloto + validación cruzada de 5 pliegues estratificada multietiqueta | 4 |
| Compensación del desbalance (configuración C), solo en entrenamiento | 5 |
| Comprobaciones contra la fuga de datos | 6 |
| Escritura del conjunto preparado | 7 |
| Reproducibilidad: semillas, versiones, huellas | 8 |

Entrada: `../datos/bracol/BRACOL_REVIEWED_ANNOTATIONS/BRACOL_REVIEWED` (Fragoso et al., 2025, CC BY 4.0; imágenes de
Esgario et al., 2020). Salida: `../datos/bracol-preparado-v2/`. Las decisiones se apoyan en el análisis exploratorio
de la fase 2 (`02_EDA_profundo_BRACOL.ipynb`).
"""))

C.append(md("## 0. Configuración"))
C.append(code("""
import glob, hashlib, json, os, platform, random, re, shutil, sys
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
import sklearn
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold, MultilabelStratifiedShuffleSplit

SEMILLA = 42
random.seed(SEMILLA); np.random.seed(SEMILLA)

CRUDO = "../datos/bracol/BRACOL_REVIEWED_ANNOTATIONS/BRACOL_REVIEWED"
SALIDA = "../datos/bracol-preparado-v2"
VERSION = "v2"

ORDEN_ARCHIVO = ["cercospora", "minador", "phoma", "roya"]   # índices dentro de los archivos de BRACOL
CANON = ["roya", "minador", "phoma", "cercospora"]           # orden canónico de los modelos del proyecto
REMAPEO = {ORDEN_ARCHIVO.index(c): CANON.index(c) for c in CANON}
N_PLIEGUES = 5
VAL_INTERNA = 0.10        # parte de los pliegues de entrenamiento reservada para validación (épocas, pesos, umbral)
REPETICIONES = {"cercospora": 3, "minador": 2}   # configuración C: copias de una hoja, SOLO en entrenamiento
print("Reasignación índice BRACOL -> índice canónico:", REMAPEO)
"""))

C.append(md("""
## 1. Carga de los datos

**Versión de las etiquetas.** El paquete descargado trae dos carpetas, cada una con su `data.yaml`: las anotaciones
originales de Esgario y las revisadas por el experto. La ruta se fija explícitamente en `BRACOL_REVIEWED`, porque
las etiquetas revisadas son la verdad de referencia del proyecto. La comprobación verifica que los nombres de clase
de ese `data.yaml` sean los esperados antes de seguir.
"""))
C.append(code("""
texto_yaml = open(f"{CRUDO}/data.yaml", encoding="utf-8").read()
nombres = re.search(r"names:\\s*\\[(.*?)\\]", texto_yaml).group(1)
nombres = [n.strip().strip("'\\"").lower() for n in nombres.split(",")]
assert nombres == ["cercospora", "miner", "phoma", "rust"], nombres
print("Clases del data.yaml (orden del archivo):", nombres)

hojas, cajas = [], []
for ruta in sorted(glob.glob(f"{CRUDO}/*/images/*.jpg")):
    part_pub = ruta.replace(os.sep, "/").split("/")[-3]
    nombre = os.path.basename(ruta)
    id_hoja = int(re.match(r"^(\\d+)_jpg", nombre).group(1))        # número de hoja de Esgario, en el nombre
    etiq = os.path.join(os.path.dirname(os.path.dirname(ruta)), "labels", nombre[:-4] + ".txt")
    assert os.path.exists(etiq), f"falta el archivo de etiquetas de {nombre}"
    with Image.open(ruta) as im:
        W, H = im.size
    filas = [l.split() for l in open(etiq).read().splitlines() if l.strip()]
    for f in filas:
        assert len(f) == 5, (nombre, f)
        c, cx, cy, w, h = int(f[0]), *map(float, f[1:])
        cajas.append(dict(id_hoja=id_hoja, clase=ORDEN_ARCHIVO[c], cx=cx, cy=cy, w=w, h=h, W=W, H=H))
    hojas.append(dict(id_hoja=id_hoja, ruta_origen=ruta, nombre_origen=nombre, particion_publicada=part_pub,
                      W=W, H=H, md5=hashlib.md5(open(ruta, "rb").read()).hexdigest()))

hojas = pd.DataFrame(hojas).sort_values("id_hoja").reset_index(drop=True)
cajas = pd.DataFrame(cajas)
print(f"{len(hojas)} imágenes · {len(cajas)} cajas")
print("Partición publicada:", hojas.particion_publicada.value_counts().to_dict())
"""))

C.append(md("""
## 2. Limpieza y aseguramiento de la calidad

Cada verificación se ejecuta aquí, no solo se describe. Los resultados quedan en el diccionario `calidad`, que se
guarda con el conjunto preparado (`informe_calidad.json`).
"""))
C.append(code("""
calidad = {}
# 2.1 Imágenes: todas legibles, mismo tamaño, cada una con su archivo de etiquetas (verificado al cargar)
calidad["imagenes"] = len(hojas)
calidad["tamanos_de_imagen"] = {f"{w}x{h}": n for (w, h), n in hojas.groupby(["W", "H"]).size().items()}
assert len(hojas) == 1744 and calidad["tamanos_de_imagen"] == {"2048x1024": 1744}

# 2.2 Una imagen por hoja de Esgario, y ninguna imagen idéntica byte a byte
assert hojas.id_hoja.is_unique, "identificador de hoja repetido"
calidad["imagenes_identicas"] = int(hojas.md5.duplicated().sum())
assert calidad["imagenes_identicas"] == 0

# 2.3 Coordenadas normalizadas y cajas dentro de la imagen
dentro = ((cajas.cx - cajas.w / 2 >= -1e-6) & (cajas.cx + cajas.w / 2 <= 1 + 1e-6) &
          (cajas.cy - cajas.h / 2 >= -1e-6) & (cajas.cy + cajas.h / 2 <= 1 + 1e-6))
calidad["cajas_fuera_de_la_imagen"] = int((~dentro).sum())
assert calidad["cajas_fuera_de_la_imagen"] == 0

# 2.4 Anotaciones repetidas: misma hoja, misma clase, intersección sobre unión > 0,9
def iou(a, b):
    ax0, ay0, ax1, ay1 = a.cx - a.w/2, a.cy - a.h/2, a.cx + a.w/2, a.cy + a.h/2
    bx0, by0, bx1, by1 = b.cx - b.w/2, b.cy - b.h/2, b.cx + b.w/2, b.cy + b.h/2
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a.w*a.h + b.w*b.h - inter + 1e-12)
rep = 0
for _, g in cajas.groupby(["id_hoja", "clase"]):
    r = list(g.itertuples())
    rep += sum(iou(r[i], r[j]) > 0.9 for i in range(len(r)) for j in range(i + 1, len(r)))
calidad["cajas_repetidas_iou_0.9"] = int(rep)
assert rep == 0

# 2.5 Cajas degeneradas: un lado de menos de 1 píxel en la foto original -> error de anotación, se excluyen
cajas["ancho_px"], cajas["alto_px"] = cajas.w * cajas.W, cajas.h * cajas.H
cajas["lado_min_px"] = cajas[["ancho_px", "alto_px"]].min(axis=1)
degeneradas = cajas[cajas.lado_min_px < 1].copy()
calidad["cajas_degeneradas"] = degeneradas.clase.value_counts().to_dict()
assert len(degeneradas) == 7
print("Cajas degeneradas excluidas:")
print(degeneradas[["id_hoja", "clase", "ancho_px", "alto_px"]].round(2).to_string(index=False))

limpias = cajas[cajas.lado_min_px >= 1].copy()
# Excluirlas no puede cambiar la etiqueta de ninguna hoja (cada hoja afectada conserva otras cajas de esa clase)
antes = cajas.groupby("id_hoja").clase.apply(set)
despues = limpias.groupby("id_hoja").clase.apply(set).reindex(antes.index)
assert (antes == despues).all(), "una hoja perdió una clase"
calidad["cajas_tras_limpieza"] = len(limpias)
assert len(limpias) == 8219
print()
for k, v in calidad.items(): print(f"{k:26s} {v}")
"""))
C.append(md("""
**Lo que se conserva a propósito (decisiones tomadas con datos, no por costumbre):**

- **Las cajas pequeñas se conservan.** Quitar las cajas con el lado menor por debajo de 32 píxeles (en la foto original) le quitaría una
  enfermedad a 13 hojas que el experto marcó como enfermas (14 casos hoja–enfermedad, 9 de ellos de phoma):
  infecciones tempranas, justo los casos que más interesa detectar. Se calcula abajo.
- **Las 57 cajas con el centro fuera de la hoja se conservan.** Son lesiones de phoma en el borde de la hoja (EDA §3.1).
- **Las 272 imágenes sin cajas se conservan** como imágenes de fondo con un archivo de etiquetas vacío. Su número
  coincide con las hojas sanas del conjunto original de Esgario: son hojas sanas, no datos faltantes.
- **La clase "sana" del cuaderno de referencia se elimina como clase** (en detección no tiene sentido una caja que diga
  "sana": la salud es la ausencia de lesiones), pero sus imágenes se conservan.
- **No se recorta la hoja:** ya ocupa el 85 % del ancho; recortarla daría solo ×1,16 de resolución (EDA §7).
"""))
C.append(code("""
pequenas = limpias[limpias.lado_min_px < 32]       # mismo criterio del EDA: lado menor
sin_pequenas = limpias.drop(pequenas.index).groupby("id_hoja").clase.apply(set)
perdidas = [(i, sorted(antes[i] - sin_pequenas.get(i, set()))) for i in antes.index
            if antes[i] - sin_pequenas.get(i, set())]
print(f"Hojas que perderían una clase si se quitaran las cajas con lado menor < 32 px: {len(perdidas)}")
print("Casos hoja–enfermedad que se perderían:", dict(Counter(c for _, cs in perdidas for c in cs)))
assert len(perdidas) == 13 and sum(len(cs) for _, cs in perdidas) == 14
n_vacias = int((~hojas.id_hoja.isin(limpias.id_hoja)).sum())
print("Imágenes sin cajas (hojas sanas, se conservan como fondo):", n_vacias)
assert n_vacias == 272
"""))

C.append(md("""
## 3. Ingeniería de atributos: la variable objetivo por hoja

En detección con redes neuronales, la red aprende sola los atributos de bajo nivel (bordes, color, textura); no se le
entregan atributos de píxel construidos a mano. Los atributos construidos en este proyecto son:

1. **La variable objetivo por hoja** `y = (roya, minador, phoma, cercospora) ∈ {0,1}⁴`: vale 1 si el experto marcó
   al menos una caja de esa clase en la hoja. Es la variable que se evalúa con el MCC por enfermedad, y es el puente
   entre lo que entrega el detector (lesiones) y lo que necesita el caficultor (¿esta hoja está enferma, y de qué?).
2. **El orden canónico de las clases** (roya primero), aplicado con una tabla explícita, nunca a mano.
3. **Atributos descriptivos que sirven para decidir, no como entradas del modelo**: lado de la caja en píxeles,
   lesiones por hoja, número de enfermedades por hoja. Con ellos se eligió la resolución (800 px, EDA §11) y se
   estratificó la partición.
4. **La resolución de entrada y el aumento de datos** son transformaciones del entrenamiento; se dejan fijadas en la
   sección 8 para que los cuadernos de entrenamiento usen exactamente esos valores.
"""))
C.append(code("""
limpias["idx_canon"] = limpias.clase.map(CANON.index)
Y = np.zeros((len(hojas), 4), dtype=int)
pos = {i: k for k, i in enumerate(hojas.id_hoja)}
for i, c in zip(limpias.id_hoja, limpias.idx_canon):
    Y[pos[i], c] = 1
for k, c in enumerate(CANON):
    hojas[c] = Y[:, k]
hojas["n_cajas"] = hojas.id_hoja.map(limpias.groupby("id_hoja").size()).fillna(0).astype(int)
hojas["n_enfermedades"] = Y.sum(1)
hojas["archivo"] = hojas.id_hoja.map(lambda i: f"bracol_{i:04d}.jpg")

resumen = pd.DataFrame({"hojas": Y.sum(0), "% de hojas": (100 * Y.mean(0)).round(1),
                        "cajas": [int((limpias.clase == c).sum()) for c in CANON]}, index=CANON)
print(resumen.to_string())
print("\\nEnfermedades por hoja:", hojas.n_enfermedades.value_counts().sort_index().to_dict())
assert resumen.hojas.tolist() == [687, 212, 803, 129]
"""))

C.append(md("""
## 4. Estrategia de partición y validación

**Unidad de partición: la hoja.** Todas las cajas de una hoja quedan del mismo lado; nunca se reparten lesiones de
una misma hoja entre entrenamiento y prueba.

**¿Por qué no la partición publicada?** Se describe como estratificada, pero no conserva las proporciones de clase
(se muestra abajo: minador en el 8,8 % de las hojas de entrenamiento y el 20 % de las de prueba; phoma, 50,5 % y
31,1 %). El resultado de prueba dependería de la suerte de la partición.

**Estratificación multietiqueta.** Una hoja puede tener varias enfermedades (332 hojas tienen dos o más), así que una
estratificación común no sirve. `iterative-stratification` (Sechidis et al., 2011) equilibra las cuatro etiquetas a
la vez. La partición piloto usa una quinta columna en cero, que reproduce exactamente la partición usada en Kaggle.

**Versión 2: "sana" como quinta etiqueta en la validación cruzada.** El algoritmo reparte primero las hojas de las
etiquetas escasas y usa las que no tienen ninguna etiqueta para rellenar cupos. En la versión 1, las 272 hojas sanas
(sin etiquetas) quedaron desparejas: entre 44 y 71 por pliegue. En la versión 2 la quinta columna vale 1 en las hojas
sanas, de modo que también se estratifican. Es solo una columna para partir; el modelo sigue teniendo 4 clases.

Dos productos:

- **4.1 Partición piloto** 80/10/10 (1.395 / 174 / 175), semilla 42: la de las pruebas piloto, reproducida y verificada.
- **4.2 Validación cruzada de 5 pliegues** (el protocolo de evaluación del proyecto): cada hoja queda exactamente una
  vez en el pliegue de prueba; dentro de los cuatro pliegues de entrenamiento se reserva un 10 % como **validación
  interna** para escoger épocas, pesos y umbral de decisión. El pliegue de prueba no se usa para ninguna elección.
  Las configuraciones A (640 px), B (800 px) y C (compensación del desbalance) usan **los mismos cinco pliegues**,
  para que la diferencia se deba a la configuración y no a qué hojas tocaron. Los cinco valores de MCC por
  configuración alimentan la prueba de Friedman y, si se rechaza, la de Nemenyi (diferencia crítica de 1,48 rangos
  para k = 3, N = 5, α = 0,05; Demšar, 2006).
"""))
C.append(code("""
def proporcion(mascara):
    return (100 * hojas.loc[mascara, CANON].mean()).round(1)

pub = pd.DataFrame({p: proporcion(hojas.particion_publicada == p) for p in ["train", "valid", "test"]})
print("Partición publicada, % de hojas con cada clase:")
print(pub.to_string())

# 4.1 Partición piloto (misma lógica que el cuaderno de preparación de Kaggle, versión 5)
orden = np.argsort(["bracol_" + n[:-4] for n in hojas.nombre_origen])   # el piloto ordenaba por nombre de archivo
Ys = np.zeros((len(hojas), 5), dtype=int); Ys[:, :4] = Y
Yo = Ys[orden]
tr, ho = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEMILLA).split(np.zeros(len(Yo)), Yo))
vr, te = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SEMILLA).split(np.zeros(len(ho)), Yo[ho]))
piloto = np.empty(len(hojas), dtype=object)
piloto[orden[tr]], piloto[orden[ho[vr]]], piloto[orden[ho[te]]] = "entrenamiento", "validacion", "prueba"
hojas["particion_piloto"] = piloto
assert hojas.particion_piloto.value_counts().to_dict() == {"entrenamiento": 1395, "prueba": 175, "validacion": 174}
print("\\nPartición piloto:", hojas.particion_piloto.value_counts().to_dict(), "(coincide con las corridas de Kaggle)")
"""))
C.append(code("""
# 4.2 Validación cruzada de 5 pliegues, estratificada multietiqueta (4 enfermedades + "sana")
Ycv = Ys.copy(); Ycv[:, 4] = (Y.sum(1) == 0).astype(int)        # quinta columna: 1 si la hoja es sana
assert Ycv[:, 4].sum() == 272
hojas["pliegue"] = -1
mskf = MultilabelStratifiedKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=SEMILLA)
for k, (_, idx_prueba) in enumerate(mskf.split(np.zeros(len(hojas)), Ycv)):
    hojas.loc[idx_prueba, "pliegue"] = k
assert (hojas.pliegue >= 0).all()

# Validación interna dentro de los pliegues de entrenamiento de cada ronda
for k in range(N_PLIEGUES):
    idx_ent = np.where(hojas.pliegue != k)[0]
    a, b = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=VAL_INTERNA, random_state=SEMILLA + k)
                .split(np.zeros(len(idx_ent)), Ycv[idx_ent]))
    r = np.full(len(hojas), "prueba", dtype=object)
    r[idx_ent[a]] = "entrenamiento"; r[idx_ent[b]] = "validacion"
    hojas[f"ronda{k}"] = r

filas = []
for k in range(N_PLIEGUES):
    for p in ["entrenamiento", "validacion", "prueba"]:
        m = hojas[f"ronda{k}"] == p
        filas.append(dict(ronda=k, parte=p, hojas=int(m.sum()), **proporcion(m).to_dict()))
balance = pd.DataFrame(filas)
print("Hojas y % con cada clase, por ronda y parte:")
print(balance.to_string(index=False))
print("\\nHojas positivas por clase en cada pliegue de prueba:")
sanas = (hojas.n_enfermedades == 0)
print(hojas.groupby("pliegue")[CANON].sum().assign(sanas=sanas.groupby(hojas.pliegue).sum()).to_string())
assert sanas.groupby(hojas.pliegue).sum().between(54, 55).all(), "las hojas sanas deben quedar parejas entre pliegues"
rango = balance.groupby("parte")[CANON].agg(lambda s: s.max() - s.min()).round(1)
print("\\nDiferencia máxima entre rondas (puntos porcentuales):"); print(rango.to_string())
"""))
C.append(md("""
**Lectura.** Las proporciones de las cuatro enfermedades varían entre rondas en menos de un punto porcentual en
entrenamiento y prueba: la estratificación multietiqueta funcionó. La cercospora, que en la partición piloto tenía
apenas 13 hojas de prueba, ahora se evalúa en sus 129 hojas (unas 26 por pliegue). Las hojas sanas también quedan
parejas: 54 o 55 por pliegue (en la versión 1 iban de 44 a 71).
"""))

C.append(md("""
## 5. Compensación del desbalance (configuración C): solo listas de entrenamiento

Por cada lesión de cercospora hay unas 30 de roya. La configuración C **repite** las hojas de entrenamiento que tienen
las clases escasas: las hojas con cercospora aparecen 3 veces y las hojas con minador (sin cercospora), 2 veces.
Repetir, no inventar: las copias son las mismas hojas marcadas por el experto, y el aumento de datos en línea hace que
cada copia se vea un poco distinta. **La repetición se aplica después de partir y solo a la lista de entrenamiento**;
las listas de validación y prueba son idénticas para A, B y C.
"""))
C.append(code("""
def copias(fila):
    if fila.cercospora: return REPETICIONES["cercospora"]
    if fila.minador: return REPETICIONES["minador"]
    return 1
hojas["copias_C"] = hojas.apply(copias, axis=1)

filasC = []
for k in range(N_PLIEGUES):
    t = hojas[hojas[f"ronda{k}"] == "entrenamiento"]
    w = t.copias_C
    filasC.append(dict(ronda=k, ent_A=len(t), ent_C=int(w.sum()),
                       **{f"% {c} A": round(100 * t[c].mean(), 1) for c in ["cercospora", "minador"]},
                       **{f"% {c} C": round(100 * (t[c] * w).sum() / w.sum(), 1) for c in ["cercospora", "minador"]}))
print(pd.DataFrame(filasC).to_string(index=False))
"""))

C.append(md("## 6. Comprobaciones contra la fuga de datos"))
C.append(code("""
for k in range(N_PLIEGUES):
    r = hojas[f"ronda{k}"]
    ids = {p: set(hojas.id_hoja[r == p]) for p in ["entrenamiento", "validacion", "prueba"]}
    assert not (ids["entrenamiento"] & ids["prueba"]) and not (ids["entrenamiento"] & ids["validacion"])
    assert not (ids["validacion"] & ids["prueba"])
    assert ids["prueba"] == set(hojas.id_hoja[hojas.pliegue == k])
    assert sum(len(v) for v in ids.values()) == len(hojas)
    md5 = {p: set(hojas.md5[r == p]) for p in ids}             # el mismo contenido no puede estar a ambos lados
    assert not (md5["entrenamiento"] & md5["prueba"]) and not (md5["validacion"] & md5["prueba"])
assert hojas.pliegue.value_counts().sum() == len(hojas) and hojas.id_hoja.is_unique

print("- Cada hoja se evalúa exactamente una vez (un solo pliegue de prueba por hoja): OK")
print("- Entrenamiento, validación y prueba disjuntos por identificador de hoja y por md5, en las 5 rondas: OK")
print("- Repeticiones de la configuración C solo en entrenamiento (verificado al escribir las listas, sección 7)")
print("- Épocas, pesos y umbral se eligen con la validación interna; el pliegue de prueba solo se usa para reportar")
print("\\nRiesgo residual (declarado): BRACOL no registra planta, lote ni fecha de cada hoja; dos hojas de la misma"
      " planta podrían quedar en lados distintos. No se puede controlar con los datos disponibles.")
"""))

C.append(md("""
## 7. Escritura del conjunto preparado

Estructura (formato YOLO, plano):

```
bracol-preparado-v2/
  images/bracol_XXXX.jpg      1.744 imágenes, píxeles sin cambios, renombradas por el número de hoja de Esgario
  labels/bracol_XXXX.txt      orden canónico de clases, sin cajas degeneradas; archivo vacío = hoja sana
  lista_piloto_{entrenamiento,validacion,prueba}.txt      listas de partición: una ruta por línea (./images/...)
  lista_cv_ronda{k}_{entrenamiento,entrenamientoC,validacion,prueba}.txt
  data_piloto.yaml, data_cv_ronda{k}.yaml, data_cv_ronda{k}_C.yaml
  manifiesto.csv              una fila por hoja: identificadores, partición publicada, objetivo, piloto, pliegue, rol por ronda
  cajas_excluidas.csv         las 7 cajas degeneradas, para trazabilidad
  informe_calidad.json        resultado de cada comprobación de este cuaderno
  checksums.sha256            huella de cada archivo
  entorno.txt                 versiones de las librerías
  README.md
```

Las carpetas `images/` y `labels/` conservan esos nombres en inglés porque la librería YOLO los exige, y las listas
van en la raíz porque YOLO resuelve las rutas `./` con respecto a la carpeta de la lista. Los YAML usan
`path: .`; el cuaderno de entrenamiento reescribe `path` con la ubicación real (por ejemplo
`/kaggle/input/bracol-preparado-v2`) para que las listas se resuelvan bien.
"""))
C.append(code("""
# Se parte de una carpeta limpia (se borran los archivos de una ejecución anterior; las carpetas se conservan)
for p in glob.glob(f"{SALIDA}/**/*", recursive=True):
    if os.path.isfile(p):
        os.remove(p)
for d in ["images", "labels"]:
    os.makedirs(f"{SALIDA}/{d}", exist_ok=True)

for fila in hojas.itertuples():
    shutil.copy2(fila.ruta_origen, f"{SALIDA}/images/{fila.archivo}")
    b = limpias[limpias.id_hoja == fila.id_hoja]
    with open(f"{SALIDA}/labels/{fila.archivo[:-4]}.txt", "w", newline="\\n") as f:
        for x in b.itertuples():
            f.write(f"{x.idx_canon} {x.cx:.6f} {x.cy:.6f} {x.w:.6f} {x.h:.6f}\\n")

def escribir_lista(nombre, archivos):
    with open(f"{SALIDA}/lista_{nombre}.txt", "w", newline="\\n") as f:
        f.writelines(f"./images/{x}\\n" for x in archivos)

def escribir_yaml(nombre, ent, val, pru):
    with open(f"{SALIDA}/{nombre}.yaml", "w", newline="\\n") as f:
        f.write(f"path: .\\ntrain: lista_{ent}.txt\\nval: lista_{val}.txt\\ntest: lista_{pru}.txt\\n"
                f"nc: 4\\nnames: {CANON}\\n")

for p in ["entrenamiento", "validacion", "prueba"]:
    escribir_lista(f"piloto_{p}", hojas.archivo[hojas.particion_piloto == p])
escribir_yaml("data_piloto", "piloto_entrenamiento", "piloto_validacion", "piloto_prueba")
for k in range(N_PLIEGUES):
    r = hojas[f"ronda{k}"]
    for p in ["entrenamiento", "validacion", "prueba"]:
        escribir_lista(f"cv_ronda{k}_{p}", hojas.archivo[r == p])
    t = hojas[r == "entrenamiento"]
    escribir_lista(f"cv_ronda{k}_entrenamientoC", np.repeat(t.archivo.values, t.copias_C.values))
    escribir_yaml(f"data_cv_ronda{k}", f"cv_ronda{k}_entrenamiento", f"cv_ronda{k}_validacion", f"cv_ronda{k}_prueba")
    escribir_yaml(f"data_cv_ronda{k}_C", f"cv_ronda{k}_entrenamientoC", f"cv_ronda{k}_validacion", f"cv_ronda{k}_prueba")
    for p in ["validacion", "prueba"]:
        lst = open(f"{SALIDA}/lista_cv_ronda{k}_{p}.txt").read().split()
        assert len(lst) == len(set(lst)), "imagen repetida en una lista de validación o prueba"

cols = ["id_hoja", "archivo", "nombre_origen", "particion_publicada", "md5", "n_cajas", "n_enfermedades", *CANON,
        "particion_piloto", "pliegue", *[f"ronda{k}" for k in range(N_PLIEGUES)], "copias_C"]
hojas[cols].to_csv(f"{SALIDA}/manifiesto.csv", index=False)
degeneradas[["id_hoja", "clase", "cx", "cy", "w", "h", "ancho_px", "alto_px"]].to_csv(f"{SALIDA}/cajas_excluidas.csv", index=False)

# Se relee lo escrito y se verifica contra la tabla limpia
n_lineas = sum(len(open(p).read().splitlines()) for p in glob.glob(f"{SALIDA}/labels/*.txt"))
assert n_lineas == 8219 and len(os.listdir(f"{SALIDA}/images")) == 1744 and len(os.listdir(f"{SALIDA}/labels")) == 1744
print("Conjunto preparado escrito en:", os.path.abspath(SALIDA))
print("líneas de etiqueta:", n_lineas, "| listas:", len(glob.glob(f"{SALIDA}/lista_*.txt")))
"""))

C.append(md("""
## 8. Reproducibilidad: semillas, versiones, parámetros de entrenamiento y huellas

- **Semilla 42** en todas las particiones (la validación interna de la ronda *k* usa 42 + *k*); el entrenamiento usa
  `seed=42, deterministic=True`.
- **Volver a ejecutar este cuaderno produce listas y etiquetas idénticas byte a byte**: se comprueba con la huella que
  se imprime abajo y queda en el `README.md` del conjunto. La versión 1 (5-nov-2026) tenía la huella
  `6bee29ad4e3b1997`.
- **Versiones:** la carpeta lleva su versión (`v2`); cualquier cambio en la limpieza o la partición crea una `v2`, nunca
  sobrescribe. El cuaderno se genera con `_generar_nb_prep.py` y se ejecuta completo antes de entregarlo.
- **Parámetros de entrenamiento fijados aquí**, para que los cuadernos de entrenamiento los lean y no dependan de los
  valores por defecto de la librería.
"""))
C.append(code("""
PARAMETROS_ENTRENAMIENTO = dict(
    modelo="yolo12s.pt", imgsz={"A": 640, "B": 800, "C": 640}, lote=16, epocas=100, paciencia=20,
    seed=SEMILLA, deterministic=True, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10.0, translate=0.1, scale=0.5,
    fliplr=0.5, mosaic=1.0, redimensionado="letterbox (conserva la proporción, con relleno)",
    regla_por_hoja="la hoja tiene la clase c si hay al menos una detección de c con confianza >= umbral",
    umbral="0,25 por defecto; umbral por clase elegido solo con la validación interna")

informe = {"version": VERSION, "semilla": SEMILLA, "calidad": {k: str(v) for k, v in calidad.items()},
           "resumen_clases": resumen.to_dict(), "parametros_entrenamiento": PARAMETROS_ENTRENAMIENTO,
           "particion_piloto": hojas.particion_piloto.value_counts().to_dict(),
           "tamano_pliegues": {int(k): int(v) for k, v in hojas.pliegue.value_counts().sort_index().items()}}
json.dump(informe, open(f"{SALIDA}/informe_calidad.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

import iterstrat, importlib.metadata as md_
entorno = {"python": sys.version.split()[0], "plataforma": platform.platform(), "numpy": np.__version__,
           "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "Pillow": Image.__version__,
           "iterative-stratification": md_.version("iterative-stratification")}
with open(f"{SALIDA}/entorno.txt", "w", newline="\\n") as f:
    f.writelines(f"{k}=={v}\\n" for k, v in entorno.items())

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
archivos = sorted(p for p in glob.glob(f"{SALIDA}/**/*", recursive=True)
                  if os.path.isfile(p) and not p.endswith(("checksums.sha256", "README.md", "dataset-metadata.json")))
lineas = [f"{sha(p)}  {os.path.relpath(p, SALIDA).replace(os.sep, '/')}" for p in archivos]
open(f"{SALIDA}/checksums.sha256", "w", newline="\\n").write("\\n".join(lineas) + "\\n")
DET = [l for l in lineas if not l.endswith(("informe_calidad.json", "entorno.txt"))]
huella = hashlib.sha256("\\n".join(DET).encode()).hexdigest()[:16]
print("archivos con huella:", len(lineas))
print("huella del conjunto (imágenes + etiquetas + listas + yaml + csv):", huella)
HUELLA_V2 = "99fd5fc2de22b259"
if HUELLA_V2: assert huella == HUELLA_V2, "el conjunto cambió: crear una versión nueva"
for k, v in entorno.items(): print(f"{k:26s} {v}")
"""))

C.append(md("""
## 9. Resumen

| Aspecto | Valor |
|---|---|
| Imágenes (hojas) | 1.744 · todas de 2.048 × 1.024 · 1.744 hojas distintas de Esgario · 0 imágenes idénticas |
| Cajas | 8.226 en crudo → **8.219** tras excluir 7 degeneradas (6 de roya, 1 de cercospora) |
| Hojas sanas | 272, conservadas como fondo (archivo de etiquetas vacío) |
| Variable objetivo | 4 etiquetas binarias por hoja: roya 687 · phoma 803 · minador 212 · cercospora 129 hojas |
| Partición piloto | 1.395 / 174 / 175, estratificada multietiqueta, semilla 42 (reproduce las corridas de Kaggle) |
| Partición de evaluación | Validación cruzada de 5 pliegues estratificada multietiqueta; validación interna del 10 %; mismos pliegues para A, B y C; "sana" como quinta columna de estratificación (v2) |
| Desbalance | Configuración C: hojas con cercospora ×3, con minador ×2, **solo en entrenamiento** |
| Controles de fuga | hoja como unidad, identificadores y md5 disjuntos, repetición después de partir, umbral con validación |
| Privacidad | sin datos personales (hojas sobre fondo blanco); atribución CC BY 4.0; clave de Roboflow del autor retirada del cuaderno de referencia; cuadernos de Kaggle privados |

**Siguiente (fase 4, modelado):** 15 entrenamientos (A, B, C × 5 rondas) en la T4 de Kaggle, MCC por hoja y por
enfermedad, Friedman + Nemenyi sobre los resultados por ronda.

**Referencias.** Esgario, J. G. M., Krohling, R. A., & Ventura, J. A. (2020). Deep learning for classification and
severity estimation of coffee leaf biotic stress. *Computers and Electronics in Agriculture*, 169, 105162. ·
Fragoso et al. (2025), anotaciones revisadas de BRACOL (CC BY 4.0). · Sechidis, K., Tsoumakas, G., & Vlahavas, I.
(2011). On the stratification of multi-label data. *ECML PKDD*. · Demšar, J. (2006). Statistical comparisons of
classifiers over multiple data sets. *JMLR*, 7, 1–30. · Díaz, N., & Tischer, I. (2020). *DYNA*, 87(215), 39–46.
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
    NotebookClient(n, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(BASE)}}).execute()
    nbformat.write(n, SALIDA)
    html, _ = HTMLExporter().from_notebook_node(n)
    SALIDA.with_suffix(".html").write_text(html, encoding="utf-8")
    print("ejecutado sin errores")
