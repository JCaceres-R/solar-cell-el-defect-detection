
# Corrida CNN v2 en la VM — 2026-11-28T02:08:24Z

- Host: tesis-juan · CPUs: 8 · memoria: 23 GB · disco libre: 57G
- Commit: 8d91374 (rama main)
- Python: Python 3.10.12 · dependencias: versiones exactas de requirements-vm.txt
- torch: 2.13.0+cpu | hilos: 8
- SIMD seguro al empezar: 0
- E10 tensores: OK en 218 s

## E20 · entrenamientos (red v2, 40 épocas)

| corrida | estado | minutos | AUC val (todas / mono / poly) |
|---|---|---|---|
| original s0 | OK | 73 | 0.696 / 0.655 / 0.711 |
| In s0 | OK | 71 | 0.837 / 0.882 / 0.795 |
| A-global s0 | OK | 72 | 0.834 / 0.894 / 0.813 |
| A-filas s0 | OK | 72 | 0.826 / 0.779 / 0.901 |
| B s0 | OK | 73 | 0.847 / 0.855 / 0.850 |
| B-dedos s0 | OK | 70 | 0.842 / 0.842 / 0.857 |
| original s1 | OK | 75 | 0.685 / 0.637 / 0.730 |
| In s1 | OK | 71 | 0.833 / 0.877 / 0.813 |
| A-global s1 | OK | 75 | 0.866 / 0.886 / 0.842 |
| A-filas s1 | OK | 74 | 0.779 / 0.781 / 0.796 |
| B s1 | OK | 70 | 0.801 / 0.852 / 0.762 |
| B-dedos s1 | OK | 75 | 0.857 / 0.918 / 0.857 |
| original s2 | OK | 73 | 0.666 / 0.629 / 0.697 |
| In s2 | OK | 70 | 0.830 / 0.867 / 0.786 |
| A-global s2 | OK | 74 | 0.793 / 0.785 / 0.789 |
| A-filas s2 | OK | 74 | 0.754 / 0.774 / 0.825 |
| B s2 | OK | 72 | 0.798 / 0.830 / 0.791 |
| B-dedos s2 | OK | 73 | 0.832 / 0.901 / 0.800 |
| original s3 | OK | 75 | 0.776 / 0.819 / 0.743 |
| In s3 | OK | 70 | 0.823 / 0.842 / 0.809 |
| A-global s3 | OK | 73 | 0.795 / 0.795 / 0.787 |
| A-filas s3 | OK | 73 | 0.772 / 0.754 / 0.849 |
| B s3 | OK | 73 | 0.843 / 0.877 / 0.827 |
| B-dedos s3 | OK | 73 | 0.829 / 0.827 / 0.875 |
| original s4 | OK | 75 | 0.724 / 0.744 / 0.724 |
| In s4 | OK | 75 | 0.837 / 0.903 / 0.806 |
| A-global s4 | OK | 72 | 0.774 / 0.768 / 0.789 |
| A-filas s4 | OK | 73 | 0.773 / 0.758 / 0.868 |
| B s4 | OK | 72 | 0.829 / 0.848 / 0.872 |
| B-dedos s4 | OK | 75 | 0.853 / 0.884 / 0.829 |

## E30 · decisión

- Método de busbars elegido: **B** · quitar dedos: True
- Detalle: reports/metricas/semana3_cnn.json · figuras c1-c3 en reports/figures/
- Pesos copiados a modelos/cnn_v2/: cnn_B-dedos_s0.pt cnn_B-dedos_s1.pt cnn_B-dedos_s2.pt cnn_B-dedos_s3.pt cnn_B-dedos_s4.pt cnn_B_s0.pt cnn_B_s1.pt cnn_B_s2.pt cnn_B_s3.pt cnn_B_s4.pt 

Fin: 2026-11-29T15:05:33Z
