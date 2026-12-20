# Por qué fallan cercospora y phoma (fase 4, 19-nov-2026)

Fuente: `analisis_errores.py` (por hoja, A/B/C, 1.744 hojas de prueba juntando las 5 rondas) y `confusion_lesiones.py`
(por lesión, modelo B de cada ronda, IoU ≥ 0,3, confianza ≥ 0,25). Salidas: `analisis_errores.txt`, `confusion_lesiones_B.csv`,
`falsas_alarmas_B.csv`, `fn_persistentes_*.csv`, `fp_persistentes_*.csv`.

## 1. No es el umbral

| Clase | Hojas + | AUC | AP | MCC @0,25 | MCC con el mejor umbral posible |
|---|---|---|---|---|---|
| Roya | 687 | 0,985 | 0,976 | 0,906 | 0,908 |
| Minador | 212 | 0,888 | 0,717 | 0,716 | 0,721 |
| Phoma | 803 | 0,920 | 0,904 | 0,691 | 0,695 |
| Cercospora | 129 | 0,869 | 0,322 | 0,297 | 0,399 (umbral 0,13) |

Incluso eligiendo el umbral con la prueba (trampa), la cercospora no pasa de 0,40: el modelo no separa bien la clase.

## 2. Lesión real → qué predice el modelo encima (B)

| Real \ predicho | Roya | Minador | Phoma | Cercospora | Nada |
|---|---|---|---|---|---|
| Roya (6.007) | **0,69** | 0,00 | 0,01 | 0,00 | 0,30 |
| Minador (341) | 0,01 | **0,73** | 0,21 | 0,00 | 0,05 |
| Phoma (1.671) | 0,03 | 0,03 | **0,74** | 0,02 | 0,18 |
| Cercospora (200) | 0,22 | 0,00 | 0,24 | **0,22** | 0,30 |

- **Cercospora: confusión, no ceguera.** Solo 22 % de sus lesiones se reconocen como cercospora; 46 % se ven como phoma o roya.
  Es la clase con menos ejemplos (200 lesiones frente a 6.007 de roya y 1.671 de phoma) y el modelo "tira" a las clases grandes.
- **Phoma: se pierden las pequeñas.** Lesiones perdidas: lado mediano 75 px; acertadas: 139 px.
- **Minador → phoma (21 %)**: es la principal fuente de falsas alarmas de phoma por hoja.

## 3. Por hoja: la coinfección es el punto débil

| | Sola | Acompañada | Con roya |
|---|---|---|---|
| Recall cercospora | 0,44 (41 hojas) | 0,30 (88) | 0,23 (61) |
| Recall phoma | 0,95 (555) | 0,67 (248) | 0,61 (185) |

- Falsos positivos de cercospora (80 hojas): 0 % sanas; 70 % tienen roya, 64 % phoma.
- Falsos positivos de phoma (158 hojas): 2 % sanas; 48 % tienen minador, 46 % roya.
- En las hojas sanas casi no hay falsas alarmas: el modelo sabe "hay enfermedad"; falla en **cuál**, sobre todo cuando hay varias.

## 4. Hojas difíciles en las tres configuraciones

- Cercospora: 47 de 129 hojas se pierden en A, B y C; solo 12 se detectan en las tres.
- Phoma: 76 hojas se pierden en las tres; 58 hojas sanas de phoma dan falsa alarma en las tres.
- Candidatas a revisión visual / de etiqueta (listas en `fn_persistentes_*.csv`, `fp_persistentes_*.csv`).

## 5. Por qué B y C no lo arreglaron

- **B (800 px)**: las lesiones de cercospora (~100 px) y phoma (~120 px) ya son grandes a 640; más resolución solo ayuda a las phoma pequeñas y al minador.
- **C (repetir hojas)**: repite las mismas 93 hojas de cercospora; no añade variedad visual. Sube el recall (0,29 → 0,53) pero el modelo
  aprende a decir "cercospora" en hojas con roya/phoma → más falsas alarmas; el MCC casi no se mueve.

## 6. Líneas de mejora (por evaluar)

1. Más variedad real de cercospora: copiar y pegar lesiones (copy-paste) sobre otras hojas en vez de repetir hojas completas; o datos externos con cercospora.
2. Segunda etapa de clasificación: recortar cada lesión detectada y clasificarla a mayor resolución (separar phoma / cercospora / roya).
3. Pérdida con peso por clase o focal para clases escasas.
4. Revisar con un experto las hojas de error persistente (¿etiqueta incompleta o confusión real?).

## 7. Configuración D: copiar y pegar lesiones reales (19-nov, 5 rondas)

`pegado_d.py`: ~400 imágenes nuevas por ronda (250 con 1–3 cercosporas sobre hojas con roya/phoma/sanas; 150 con 1–2 phomas
sobre hojas con roya/minador/sanas, escala 0,6–1,2), banco solo de entrenamiento (~115 cercosporas, ~1.000 phomas).

| Por hoja (1.744) | MCC prom. 5 rondas | Phoma | Cercospora MCC | Recall | Precisión |
|---|---|---|---|---|---|
| A | 0,624 ± 0,040 | 0,659 | 0,292 | 0,29 | 0,39 |
| B | 0,653 ± 0,033 | 0,691 | 0,297 | 0,34 | 0,35 |
| C | 0,640 ± 0,042 | 0,672 | 0,358 | 0,53 | 0,33 |
| D | 0,647 ± 0,033 | 0,678 | 0,337 | 0,29 | 0,49 |

Por lesión (D): cercospora reconocida 18 % (B 22 %), vista como phoma 32 % (B 24 %), como roya 16 % (B 22 %), perdida 33 %.
Cajas de cercospora sin lesión real debajo: 15 (B 26) → sube la precisión por hoja.

Lectura: pegar no enseñó a reconocer más cercospora; volvió al modelo más prudente con esa clase y la confusión pasó de roya a
phoma. La frontera cercospora ↔ phoma es el problema de fondo, y con ~115 lesiones distintas no se aprende. Hace falta variedad
real (más hojas de cercospora) o un clasificador de segunda etapa sobre recortes; D no mejora a B en promedio.
