"""Café BRACOL: prototipo académico que detecta enfermedades en una foto de hoja de café. Ejecutar: streamlit run app.py"""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

import detector as D

AQUI = Path(__file__).resolve().parent
REPO = "https://github.com/jhodur/cafe-bracol-streamlit"
VIDEO = "https://drive.google.com/file/d/1EEqAHFQvn5flHl3pnbqYzsd6GpiueQvf/view"
NOMBRE = {"roya": "Roya", "minador": "Minador", "phoma": "Phoma", "cercospora": "Cercospora"}
EJEMPLOS = {"Hoja sana": "sana.jpg", "Roya": "roya.jpg", "Roya y phoma": "roya_phoma.jpg", "Minador": "minador.jpg",
            "Cercospora": "cercospora.jpg", "Roya que empieza (el modelo falla)": "roya_leve_error.jpg"}
METAS = {"roya": .70, "minador": .50, "phoma": .50, "cercospora": .50}
coma = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")

st.set_page_config(page_title="Enfermedades de la hoja de café", page_icon="🍃", layout="wide")


@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo():
    return D.cargar(AQUI / "modelo_c.onnx")


@st.cache_data(show_spinner=False, max_entries=20)
def analizar(datos):
    """Se guarda en memoria para no repetir la predicción de la misma foto."""
    im = D.abrir(io.BytesIO(datos))
    return D.predecir(modelo(), im), D.calidad(im)


def veredicto(puntaje, umbral):
    hay = [c for c in D.CLASES if puntaje[c] >= umbral]
    if not hay:
        st.success("**Sin señales de enfermedad.** El modelo no encontró lesiones en esta hoja. Si hay síntomas a simple vista, "
                   "consulte al técnico: la roya que apenas empieza es la que más se le escapa.")
    for c in hay:
        if c == "cercospora":
            st.warning(f"**Posible cercospora** (confianza {coma(puntaje[c])}). Aviso poco confiable: en la evaluación, 2 de cada 3 "
                       "avisos de cercospora fueron errados.")
        else:
            st.error(f"**{NOMBRE[c]} detectada** (confianza {coma(puntaje[c])}). Un técnico debe confirmarla antes de actuar."
                     if c != "minador" else
                     f"**Minador detectado** (confianza {coma(puntaje[c])}). Un técnico debe confirmarlo antes de actuar.")


def pag_inicio():
    st.title("Detección temprana de enfermedades de la hoja de café a partir de una fotografía")
    st.caption("Proyecto final · Aprendizaje de Máquina en BioInformática · Maestría en Computación · Universidad del Cauca · Diciembre de 2026")
    izq, der = st.columns([3, 2], gap="large")
    with izq:
        st.markdown("""
La roya y otras enfermedades de la hoja hacen perder cosecha cuando se detectan tarde. Hoy la revisión se hace a ojo,
hoja por hoja, y depende de que un técnico pase por la finca.

**Objetivo.** Detectar en la foto de una hoja de café cuatro enfermedades (**roya, minador, phoma y cercospora**) y
avisar a tiempo, como apoyo al técnico y no como reemplazo.

**Método.** El proyecto siguió las seis fases de CRISP-DM: comprensión del negocio, comprensión de los datos,
preparación, modelado, evaluación y despliegue. Esta app es el ejercicio de despliegue.
""")
        a, b = st.columns(2)
        a.markdown("**Autor**  \nJhonatan Durán Alvear")
        b.markdown("**Docente**  \nDr. Néstor Milciades Díaz")
    with der:
        st.image(str(AQUI / "ejemplos" / "roya_phoma.jpg"), caption="Hoja de BRACOL con roya y phoma")

    st.subheader("El conjunto de datos")
    st.markdown("**BRACOL** (Esgario et al., 2020): fotos de hojas de café arábica tomadas por el envés sobre fondo claro, "
                "con las lesiones marcadas una por una. Se usaron las anotaciones revisadas por Fragoso et al. (2025), licencia CC BY 4.0.")
    m = st.columns(4)
    m[0].metric("Hojas", "1.744")
    m[1].metric("Lesiones marcadas", "8.219")
    m[2].metric("Hojas sanas", "272")
    m[3].metric("Enfermedades", "4")
    st.dataframe(pd.DataFrame({"Enfermedad": ["Roya", "Phoma", "Minador", "Cercospora"], "Hojas": ["687", "803", "212", "129"],
                               "Lesiones": ["6.007", "1.671", "341", "200"]}), hide_index=True, width="stretch")
    st.caption("Una hoja puede tener más de una enfermedad. Cercospora y minador son escasas, y eso pesa en los resultados.")

    st.subheader("El modelo y su resultado")
    st.markdown("""
- **Modelo:** YOLOv12-s a 640 px, con las clases escasas repetidas en el entrenamiento (configuración C). Se comparó con otras dos
  configuraciones en validación cruzada de 5 pliegues repetida 10 veces, con la prueba de Friedman.
- **Medida:** MCC por hoja (1 es perfecto, 0 es adivinar). MCC medio **0,663**.
- **Roya:** MCC 0,909; detecta 97 de cada 100 hojas con roya. **Cercospora** queda bajo la meta (0,379): el modelo no es confiable ahí.
- **Hojas sanas:** solo 4 de 272 recibieron una falsa alarma.
""")
    st.warning("El modelo no está listo para usarse en campo. Esta app es un ejercicio académico de despliegue.", icon=":material/science:")

    st.subheader("Cómo usar la app")
    c = st.columns(3)
    c[0].page_link(P_DIAG, label="Diagnóstico: suba una foto", icon=":material/search:")
    c[1].page_link(P_BANCO, label="Banco de fotos: pruebe sin foto propia", icon=":material/collections:")
    c[2].page_link(P_RES, label="Qué tan bien funciona", icon=":material/bar_chart:")
    st.markdown(f"[Código en GitHub]({REPO}) · [Video de la sustentación]({VIDEO})")


def pag_diagnostico():
    st.title("¿Qué tiene esta hoja de café?")
    st.write("Suba la foto de **una hoja por el envés**, sobre un fondo claro. El modelo marca las lesiones y dice de qué enfermedad son.")
    izq, der = st.columns([2, 3], gap="large")
    with izq:
        origen = st.radio("Foto", ["Subir una foto", "Usar un ejemplo"], horizontal=True)
        if origen == "Subir una foto":
            f = st.file_uploader("Foto de la hoja", type=["jpg", "jpeg", "png"])
            datos = f.getvalue() if f else None
        else:
            e = st.selectbox("Ejemplo", list(EJEMPLOS))
            datos = (AQUI / "ejemplos" / EJEMPLOS[e]).read_bytes()
            st.caption("Los ejemplos son hojas de BRACOL que este modelo no vio al entrenar.")
        umbral = st.slider("Confianza mínima para dar un aviso", .10, .60, D.UMBRAL, .05,
                           help="0,25 es el valor con que se evaluó el modelo. Más bajo: se escapan menos hojas enfermas, pero hay más falsas alarmas.")
        clic = st.button("Analizar la hoja", type="primary", disabled=datos is None, width="stretch")
        if clic:
            st.session_state["foto"] = datos
    with der:
        resultado(st.session_state.get("foto"), umbral)


def resultado(datos, umbral, experto=None):
    """Muestra el análisis de una foto; si viene del banco, lo compara con lo que marcó el experto."""
    if not datos:
        st.info("El resultado aparece aquí.")
        return
    try:
        with st.spinner("Analizando…"):
            cajas, avisos = analizar(datos)
    except Exception:
        st.error("No se pudo leer la foto. Pruebe con otro archivo JPG o PNG.")
        return
    p = D.por_hoja(cajas)
    veredicto(p, umbral)
    for a in avisos:
        st.warning(a)
    if experto is not None:
        marc = [NOMBRE[c] for c in D.CLASES if experto[c]]
        igual = all((p[c] >= umbral) == bool(experto[c]) for c in D.CLASES)
        texto = f"**El experto marcó:** {', '.join(marc) if marc else 'hoja sana'}."
        (st.success if igual else st.info)(texto + (" El modelo coincide." if igual else " El modelo no coincide en todo: compare la tabla."))
    st.image(D.dibujar(D.abrir(io.BytesIO(datos)), cajas, umbral), width="stretch")
    filas = []
    for c in D.CLASES:
        f = {"Enfermedad": NOMBRE[c], "Confianza": p[c],
             "Lesiones marcadas": sum(b["enfermedad"] == c and b["confianza"] >= umbral for b in cajas),
             "Aviso del modelo": "Sí" if p[c] >= umbral else "No"}
        if experto is not None:
            f["Experto"] = "Sí" if experto[c] else "No"
        filas.append(f)
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch",
                 column_config={"Confianza": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})


@st.cache_data
def banco():
    return pd.read_csv(AQUI / "banco" / "banco.csv")


def pag_banco():
    st.title("Banco de fotos")
    st.write("28 hojas de BRACOL que el modelo **no vio al entrenar**, escogidas al azar dentro de cada grupo. "
             "Escoja una y compare lo que dice el modelo con lo que marcó el experto.")
    b = banco()
    izq, der = st.columns([2, 3], gap="large")
    with izq:
        g = st.pills("Grupo", ["Todas"] + list(dict.fromkeys(b.grupo)), default="Todas")
        umbral = st.slider("Confianza mínima para dar un aviso", .10, .60, D.UMBRAL, .05, key="umbral_banco")
        x = b if g in (None, "Todas") else b[b.grupo == g]
        rejilla = st.container(height=560)
        cols = rejilla.columns(3)
        for i, r in enumerate(x.itertuples()):
            with cols[i % 3]:
                st.image(str(AQUI / "banco" / "mini" / r.archivo), width="stretch")
                if st.button(r.grupo, key=r.archivo, width="stretch",
                             type="primary" if st.session_state.get("banco") == r.archivo else "secondary"):
                    st.session_state["banco"] = r.archivo
                    st.rerun()
    with der:
        a = st.session_state.get("banco")
        if not a:
            st.info("Pulse el botón debajo de una foto para analizarla.")
            return
        st.caption(a)
        resultado((AQUI / "banco" / a).read_bytes(), umbral, b.set_index("archivo").loc[a].to_dict())


def pag_lote():
    st.title("Analizar varias hojas")
    st.write("Suba varias fotos. En las columnas **Técnico** se anota lo que confirma una persona; ese archivo alimenta el monitoreo.")
    fs = st.file_uploader("Fotos de las hojas", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if not fs:
        return
    filas, barra = [], st.progress(0.0, "Analizando…")
    for i, f in enumerate(fs, 1):
        try:
            p = D.por_hoja(analizar(f.getvalue())[0])
            filas.append({"Foto": f.name, **{f"Modelo {c}": p[c] >= D.UMBRAL for c in D.CLASES}, **{f"Técnico {c}": p[c] >= D.UMBRAL for c in D.CLASES},
                          **{f"Confianza {c}": round(p[c], 3) for c in D.CLASES}, "Revisada": False})
        except Exception:
            st.warning(f"No se pudo leer {f.name}.")
        barra.progress(i / len(fs), f"{i} de {len(fs)} hojas")
    barra.empty()
    if not filas:
        return
    t = pd.DataFrame(filas)
    m = t[[f"Modelo {c}" for c in D.CLASES]]
    a, b = st.columns(2)
    a.metric("Hojas analizadas", len(t))
    b.metric("Hojas con algún aviso", int(m.any(axis=1).sum()))
    st.caption("Las columnas Técnico empiezan copiando al modelo. Corrija lo que esté mal y marque Revisada.")
    ed = st.data_editor(t, hide_index=True, width="stretch",
                        disabled=[c for c in t.columns if not c.startswith("Técnico") and c != "Revisada"])
    st.download_button("Descargar resultados (CSV)", ed.to_csv(index=False).encode("utf-8-sig"), "hojas_revisadas.csv", "text/csv")


def pag_resultados():
    st.title("Qué tan bien funciona")
    st.write("Evaluación en BRACOL: 1.744 hojas, validación cruzada de 5 pliegues repetida 10 veces. La medida es el **MCC por hoja**: "
             "1 es perfecto y 0 equivale a adivinar.")
    r = pd.DataFrame({"Enfermedad": ["Roya", "Minador", "Phoma", "Cercospora"], "MCC": [.909, .682, .681, .379], "Meta": [.70, .50, .50, .50],
                      "De cada 100 hojas enfermas, detecta": [97, 87, 77, 53], "De cada 100 avisos, acierta": [92, 54, 86, 33],
                      "¿Cumple?": ["Sí", "Sí", "Sí", "No"]})
    st.dataframe(r, hide_index=True, width="stretch", column_config={"MCC": st.column_config.NumberColumn(format="%.3f"),
                                                                    "Meta": st.column_config.NumberColumn(format="%.2f")})
    st.caption("El MCC es la media de las 10 repeticiones. Los demás conteos son de la primera repetición, que cubre las 1.744 hojas.")
    a, b, c = st.columns(3)
    a.metric("Hojas enfermas que reciben aviso", "99 %", help="1.454 de 1.472")
    b.metric("Hojas sanas con falsa alarma", "4 de 272")
    c.metric("Roya con 1 o 2 lesiones detectada", "84 %", help="Media de tres repeticiones, 124 hojas")
    st.subheader("Para qué sirve y para qué no")
    st.markdown("- **Sirve** para separar hojas sanas de enfermas y para avisar de roya, como apoyo a un técnico.\n"
                "- **No sirve todavía** para decidir sobre cercospora.\n"
                "- **Falla más** con la roya que empieza y en hojas con dos enfermedades.\n"
                "- **Solo se evaluó** con fotos de una hoja sobre fondo claro.")


def pag_monitoreo():
    st.title("Monitoreo del modelo")
    st.write("Suba el archivo de hojas revisadas por el técnico. Se compara lo que dijo el modelo con lo que confirmó la persona.")
    f = st.file_uploader("hojas_revisadas.csv", type="csv")
    if not f:
        st.info("El archivo se genera en «Varias hojas». Solo cuentan las filas marcadas como Revisada.")
        return
    try:
        t = pd.read_csv(f)
        t = t[t["Revisada"].astype(str).str.lower() == "true"]
        filas = []
        for c in D.CLASES:
            m, v = (t[f"{q} {c}"].astype(str).str.lower() == "true" for q in ("Modelo", "Técnico"))
            vp, fp, fn, vn = int((m & v).sum()), int((m & ~v).sum()), int((~m & v).sum()), int((~m & ~v).sum())
            den = ((vp + fp) * (vp + fn) * (vn + fp) * (vn + fn)) ** .5
            mcc = (vp * vn - fp * fn) / den if den else None
            est = "Faltan datos" if mcc is None or vp + fn < 30 else ("Revisar: bajo la meta" if mcc < METAS[c] else "En meta")
            filas.append({"Enfermedad": NOMBRE[c], "Hojas con la enfermedad": vp + fn, "Detectadas": vp, "No detectadas": fn,
                          "Falsas alarmas": fp, "MCC": mcc, "Meta": METAS[c], "Estado": est})
    except KeyError:
        st.error("El archivo no tiene las columnas esperadas. Use el que se descarga en «Varias hojas».")
        return
    st.metric("Hojas revisadas", len(t))
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch", column_config={"MCC": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Se pide un mínimo de 30 hojas con la enfermedad antes de sacar conclusiones.")


def pag_acerca():
    st.title("Acerca de este prototipo")
    st.markdown(f"""
Ejercicio de despliegue del curso **Aprendizaje de Máquina en BioInformática**, Maestría en Computación, Universidad del Cauca.
Autor: **Jhonatan Durán Alvear**. Docente: Dr. Néstor Milciades Díaz.

- **No reemplaza a un técnico.** Todo aviso debe confirmarse antes de actuar sobre el cultivo.
- **Las fotos no se guardan.** Se procesan en memoria y se descartan al cerrar la sesión.
- **Modelo:** YOLOv12-s a 640 px, configuración C. Se escogió el entrenamiento con mejor resultado en validación.
- **Datos:** BRACOL (Esgario et al., 2020), anotaciones revisadas por Fragoso et al. (2025), CC BY 4.0.
- **Código:** [GitHub]({REPO}), licencia AGPL-3.0, la misma de Ultralytics.
- **Video de la sustentación:** [Drive]({VIDEO}).
""")


P_DIAG = st.Page(pag_diagnostico, title="Diagnóstico", icon=":material/search:", url_path="pag_diagnostico")
P_BANCO = st.Page(pag_banco, title="Banco de fotos", icon=":material/collections:", url_path="pag_banco")
P_RES = st.Page(pag_resultados, title="Qué tan bien funciona", icon=":material/bar_chart:", url_path="pag_resultados")
st.navigation([st.Page(pag_inicio, title="Inicio", icon=":material/home:", default=True), P_DIAG, P_BANCO,
               st.Page(pag_lote, title="Varias hojas", icon=":material/photo_library:"), P_RES,
               st.Page(pag_monitoreo, title="Monitoreo", icon=":material/monitoring:"),
               st.Page(pag_acerca, title="Acerca", icon=":material/info:")]).run()
