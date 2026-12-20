# Proyecto CRISP-DM — detección de enfermedades de la hoja de café (BRACOL)

Código y resultados de las fases 2 a 4. La fase 6 (despliegue) es la app de la raíz de este repositorio.

| Fase | Carpeta | Contenido |
|---|---|---|
| 2. Comprensión de los datos | `fase2_comprension/` | `02_EDA_profundo_BRACOL.ipynb` (ejecutado) y su generador |
| 3. Preparación de los datos | `fase3_preparacion/` | `03_Preparacion_datos_BRACOL.ipynb` (ejecutado) y su generador |
| 4. Modelado | `fase4_modelado/` | `04_Modelado_BRACOL.ipynb`, generador y bloque estadístico |
| | `fase4_modelado/scripts/` | particiones repetidas 10×5, cola de entrenamientos, consolidación, análisis de la validación repetida, errores y confusión por lesión |
| | `fase4_modelado/resultados/` | MCC por trabajo y por repetición, Friedman, tablas resumen |

## Reproducir

- Datos: BRACOL (Esgario et al., 2020) con anotaciones de Fragoso et al. (2025), CC BY 4.0; no incluidos aquí. Los notebooks esperan la carpeta `datos/` un nivel arriba.
- Entrenamiento: YOLOv12-s con Ultralytics 8.4.183 (Adam, lr 0.001, batch 16, 100 épocas, paciencia 20), en GPU de Kaggle.
- Semillas: 42 + 100·r por repetición r. Particiones fijas en `scripts/particiones_repetidas.json`.
- Comparación de configuraciones A/B/C: MCC medio de 10 repeticiones × 5 pliegues, prueba de Friedman.
