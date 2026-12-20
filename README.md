# Enfermedades de la hoja de café

Prototipo académico en Streamlit que detecta roya, minador, phoma y cercospora en la foto de una hoja de café. Es el ejercicio de despliegue (fase 6 de CRISP-DM) del curso Aprendizaje de Máquina en BioInformática, Maestría en Computación, Universidad del Cauca.

**No reemplaza a un técnico.** Todo aviso debe confirmarse antes de actuar sobre el cultivo.

En línea: https://jhodur-cafe-bracol-streamlit-app-dmicvi.streamlit.app

## Ejecutar

```
pip install -r requirements.txt
streamlit run app.py
```

## Páginas

| Página | Qué hace |
|---|---|
| Inicio | Presentación del proyecto, autor, conjunto de datos y resultados |
| Diagnóstico | Analiza una foto, marca las lesiones y dice la enfermedad |
| Banco de fotos | 28 hojas de prueba escogidas al azar, con lo que marcó el experto para comparar |
| Varias hojas | Analiza un grupo de fotos, el técnico corrige y se descarga un CSV |
| Qué tan bien funciona | Resultados de la evaluación |
| Monitoreo | Compara los avisos del modelo con lo que confirmó el técnico |

## Modelo

YOLOv12-s a 640 px, configuración C, exportado a ONNX. De los entrenamientos disponibles se escogió el de mejor MCC en validación (repetición 2, pliegue 1). La estimación de desempeño es la media de 10 repeticiones de validación cruzada de 5 pliegues:

| Enfermedad | MCC por hoja | Meta | Cumple |
|---|---|---|---|
| Roya | 0,909 | 0,70 | Sí |
| Minador | 0,682 | 0,50 | Sí |
| Phoma | 0,681 | 0,50 | Sí |
| Cercospora | 0,379 | 0,50 | No |

Límites: solo se evaluó con fotos de una hoja sobre fondo claro, los avisos de cercospora son poco confiables y la roya que apenas empieza es la que más se escapa.

## Proyecto CRISP-DM completo

Los notebooks, scripts y resultados de las fases 2 a 4 están en [`crisp-dm/`](crisp-dm/).

## Datos y licencia

Las imágenes de `ejemplos/` vienen de BRACOL (Esgario et al., 2020), con anotaciones revisadas por Fragoso et al. (2025), CC BY 4.0. El código y el modelo se publican con licencia AGPL-3.0, la misma de Ultralytics.
