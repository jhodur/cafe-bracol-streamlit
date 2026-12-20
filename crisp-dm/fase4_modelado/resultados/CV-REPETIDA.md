# Validación cruzada repetida 10×5 — Friedman + Nemenyi

Generado por `analisis_cv_repetida.py ABC`. Trabajos leídos: 190 (A: 50, B: 50, C: 50, D: 30, E: 5, F: 5).

## MCC promedio por hoja (umbral 0,25), media de los 5 pliegues de cada repetición

| Repetición | Semilla | A | B | C | D | E | F |
|---|---|---|---|---|---|---|---|
| 0 | 42 | 0.624 | 0.653 | 0.640 | 0.647 | 0.613 | 0.410 |
| 1 | 142 | 0.663 | 0.618 | 0.653 | 0.631 | — | — |
| 2 | 242 | 0.626 | 0.659 | 0.684 | 0.586 | — | — |
| 3 | 342 | 0.596 | 0.608 | 0.672 | — | — | — |
| 4 | 442 | 0.647 | 0.655 | 0.658 | 0.648 | — | — |
| 5 | 542 | 0.648 | 0.625 | 0.668 | 0.662 | — | — |
| 6 | 642 | 0.639 | 0.627 | 0.670 | — | — | — |
| 7 | 742 | 0.640 | 0.647 | 0.638 | — | — | — |
| 8 | 842 | 0.636 | 0.650 | 0.674 | — | — | — |
| 9 | 942 | 0.656 | 0.641 | 0.672 | 0.634 | — | — |

## Friedman sobre 10 repeticiones completas × 3 configuraciones (A, B, C)

- χ²_F = 5.600, gl = 2, **p = 0.0608**
- Iman-Davenport: F_F = 3.500 (gl 2, 18), p = 0.0520
- Rangos promedio (1 = mejor): A 2.40 · B 2.20 · C 1.40
- **No se rechaza H0** (α = 0,05): no hay evidencia de diferencias entre configuraciones; el post-hoc de Nemenyi no se aplica (Demšar 2006). Se reportan solo los rangos promedio.

| Par | Δ rango | Δ MCC medio (descriptivo) |
|---|---|---|
| A–B | 0.20 | -0.001 |
| A–C | 1.00 | -0.025 |
| B–C | 0.80 | -0.024 |

## t remuestreada corregida (Nadeau & Bengio 2003) por pares, 50 pliegues, ρ = 1/4, Holm

| Par | Δ MCC medio | t | p | p Holm | ¿Significativo (α = 0,05)? |
|---|---|---|---|---|---|
| A–B | -0.0010 | -0.031 | 0.975 | 0.975 | no |
| A–C | -0.0255 | -0.913 | 0.366 | 0.878 | no |
| B–C | -0.0244 | -1.064 | 0.293 | 0.878 | no |

| Config. | MCC medio entre repeticiones | Desv. est. | Mín. | Máx. |
|---|---|---|---|---|
| A | 0.637 | 0.019 | 0.596 | 0.663 |
| B | 0.638 | 0.018 | 0.608 | 0.659 |
| C | 0.663 | 0.015 | 0.638 | 0.684 |

## Trabajos corridos en dos plataformas (control de reproducibilidad)

| Trabajo | Origen | MCC | GPU |
|---|---|---|---|
| A:r3k0 | kaggle1 | 0.6525 | Tesla T4 |
| A:r3k0 | kaggle2_r3r7 | 0.6525 | Tesla T4 |
| A:r4k0 | 0_colab_drive_27nov | 0.5948 | NVIDIA L4 |
| A:r4k0 | colab | 0.5948 | NVIDIA L4 |
| A:r4k1 | 0_colab_drive_27nov | 0.6483 | NVIDIA L4 |
| A:r4k1 | colab | 0.6483 | NVIDIA L4 |
| A:r4k2 | 0_colab_drive_27nov | 0.6455 | NVIDIA L4 |
| A:r4k2 | colab | 0.6455 | NVIDIA L4 |
| A:r4k3 | 0_colab_drive_27nov | 0.7224 | NVIDIA L4 |
| A:r4k3 | colab | 0.7224 | NVIDIA L4 |
| A:r5k0 | 0_colab_drive_27nov | 0.6433 | NVIDIA L4 |
| A:r5k0 | colab | 0.6433 | NVIDIA L4 |
| A:r5k1 | 0_colab_drive_27nov | 0.6468 | NVIDIA L4 |
| A:r5k1 | colab | 0.6468 | NVIDIA L4 |
| A:r5k2 | 0_colab_drive_27nov | 0.6674 | NVIDIA L4 |
| A:r5k2 | colab | 0.6674 | NVIDIA L4 |
| A:r5k3 | 0_colab_drive_27nov | 0.6076 | NVIDIA L4 |
| A:r5k3 | colab | 0.6076 | NVIDIA L4 |
| A:r5k4 | 0_colab_drive_27nov | 0.6733 | NVIDIA L4 |
| A:r5k4 | colab | 0.6733 | NVIDIA L4 |
| A:r9k0 | 0_colab_drive_27nov | 0.6792 | Tesla T4 |
| A:r9k0 | colab | 0.6792 | Tesla T4 |
| A:r9k1 | 0_colab_drive_27nov | 0.6048 | Tesla T4 |
| A:r9k1 | colab | 0.6048 | Tesla T4 |
| B:r4k0 | 0_colab_drive_27nov | 0.6923 | NVIDIA L4 |
| B:r4k0 | colab | 0.6923 | NVIDIA L4 |
| B:r4k1 | 0_colab_drive_27nov | 0.6556 | NVIDIA L4 |
| B:r4k1 | colab | 0.6556 | NVIDIA L4 |
| B:r4k2 | 0_colab_drive_27nov | 0.6425 | NVIDIA L4 |
| B:r4k2 | colab | 0.6425 | NVIDIA L4 |
| B:r4k3 | 0_colab_drive_27nov | 0.6889 | NVIDIA L4 |
| B:r4k3 | colab | 0.6889 | NVIDIA L4 |
| B:r5k0 | 0_colab_drive_27nov | 0.6281 | NVIDIA L4 |
| B:r5k0 | colab | 0.6281 | NVIDIA L4 |
| B:r5k1 | 0_colab_drive_27nov | 0.6634 | NVIDIA L4 |
| B:r5k1 | colab | 0.6634 | NVIDIA L4 |
| B:r5k2 | 0_colab_drive_27nov | 0.6149 | NVIDIA L4 |
| B:r5k2 | colab | 0.6149 | NVIDIA L4 |
| B:r5k3 | 0_colab_drive_27nov | 0.5824 | NVIDIA L4 |
| B:r5k3 | colab | 0.5824 | NVIDIA L4 |
| B:r5k4 | 0_colab_drive_27nov | 0.6375 | NVIDIA L4 |
| B:r5k4 | colab | 0.6375 | NVIDIA L4 |
| B:r9k0 | 0_colab_drive_27nov | 0.7029 | Tesla T4 |
| B:r9k0 | colab | 0.7029 | Tesla T4 |
| C:r4k0 | 0_colab_drive_27nov | 0.6740 | NVIDIA L4 |
| C:r4k0 | colab | 0.6740 | NVIDIA L4 |
| C:r4k1 | 0_colab_drive_27nov | 0.6348 | NVIDIA L4 |
| C:r4k1 | colab | 0.6348 | NVIDIA L4 |
| C:r4k2 | 0_colab_drive_27nov | 0.6337 | NVIDIA L4 |
| C:r4k2 | colab | 0.6337 | NVIDIA L4 |
| C:r4k3 | 0_colab_drive_27nov | 0.6790 | NVIDIA L4 |
| C:r4k3 | colab | 0.6790 | NVIDIA L4 |
| C:r5k0 | 0_colab_drive_27nov | 0.6604 | NVIDIA L4 |
| C:r5k0 | colab | 0.6604 | NVIDIA L4 |
| C:r5k1 | 0_colab_drive_27nov | 0.6854 | NVIDIA L4 |
| C:r5k1 | colab | 0.6854 | NVIDIA L4 |
| C:r5k2 | 0_colab_drive_27nov | 0.6606 | NVIDIA L4 |
| C:r5k2 | colab | 0.6606 | NVIDIA L4 |
| C:r5k3 | 0_colab_drive_27nov | 0.6710 | NVIDIA L4 |
| C:r5k3 | colab | 0.6710 | NVIDIA L4 |
| C:r5k4 | 0_colab_drive_27nov | 0.6621 | NVIDIA L4 |
| C:r5k4 | colab | 0.6621 | NVIDIA L4 |
| C:r9k0 | 0_colab_drive_27nov | 0.6988 | Tesla T4 |
| C:r9k0 | colab | 0.6988 | Tesla T4 |
| D:r4k0 | 0_colab_drive_27nov | 0.6683 | NVIDIA L4 |
| D:r4k0 | colab | 0.6683 | NVIDIA L4 |
| D:r4k1 | 0_colab_drive_27nov | 0.6752 | NVIDIA L4 |
| D:r4k1 | colab | 0.6752 | NVIDIA L4 |
| D:r4k2 | 0_colab_drive_27nov | 0.5843 | NVIDIA L4 |
| D:r4k2 | colab | 0.5843 | NVIDIA L4 |
| D:r5k0 | 0_colab_drive_27nov | 0.6755 | NVIDIA L4 |
| D:r5k0 | colab | 0.6755 | NVIDIA L4 |
| D:r5k1 | 0_colab_drive_27nov | 0.6814 | NVIDIA L4 |
| D:r5k1 | colab | 0.6814 | NVIDIA L4 |
| D:r5k2 | 0_colab_drive_27nov | 0.6269 | NVIDIA L4 |
| D:r5k2 | colab | 0.6269 | NVIDIA L4 |
| D:r5k3 | 0_colab_drive_27nov | 0.6503 | NVIDIA L4 |
| D:r5k3 | colab | 0.6503 | NVIDIA L4 |
| D:r5k4 | 0_colab_drive_27nov | 0.6741 | NVIDIA L4 |
| D:r5k4 | colab | 0.6741 | NVIDIA L4 |
