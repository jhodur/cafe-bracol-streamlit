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
    ax[1].text(16 * 2048 / S, 0.02, f" 16 px a {S}", rotation=90, fontsize=8, color="gray", va="bottom")
ax[1].set_xscale("log"); ax[1].set_xlabel("lado equivalente (px, foto original)"); ax[1].set_ylabel("proporción acumulada")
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
pd.DataFrame(filas).set_index("par").style.format({"p_ajustado": "{:.1e}"})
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
