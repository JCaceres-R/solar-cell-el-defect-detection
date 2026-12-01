"""Comparación de alternativas · quitar busbars y dedos: NOTCH en Fourier (lab 9) vs CIERRE morfológico (lab 10).

Uso:   python scripts/05_comparar_busbars.py          (~1-2 min, sin red neuronal)
       PARTE=val python scripts/05_comparar_busbars.py (comparación oficial, cuando el pipeline esté listo)

Por defecto usa una muestra de 400 celdas de ENTRENAMIENTO (estratificada por tipo y clase), que es un
análisis preliminar para la propuesta. La comparación que va al informe se repite en VALIDACIÓN.
Test no se usa.

Métricas por celda (src/busbars_v1.py):
  contraste_busbar_despues  cuánto valle de busbar queda (0 = desapareció)          -> menor es mejor
  cambio_fuera_busbar       cuánto se alteró la celda fuera de los busbars          -> menor es mejor
  AUC(area_oscura_15)       qué tan bien separa defectuosas de funcionales el área   -> mayor es mejor
                            oscura medida DESPUÉS de quitar la estructura
  ms                        tiempo por celda

Salidas: reports/metricas/comparacion_busbars_<parte>.json, reports/figures/c1_*.png, c2_*.png
"""
import json
import os
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from busbars_v1 import mascara_notch, metricas, normalizar, quitar_cierre, quitar_notch
from datos import cargar_imagenes
from estilo import COL_TIPO, TINTA2, aplicar_estilo, guardar
from preproc import cell_masks, image_mask

PARTE = os.environ.get("PARTE", "train")
N_MUESTRA = int(os.environ.get("N_MUESTRA", 400))
assert PARTE in ("train", "val"), "test no se usa para comparar alternativas"
aplicar_estilo()
FIG = os.path.join(RAIZ, "reports", "figures"); MET = os.path.join(RAIZ, "reports", "metricas")
os.makedirs(MET, exist_ok=True)

part = pd.read_csv(os.path.join(RAIZ, "data", "particion.csv"))
ims = cargar_imagenes(); tipos = part.tipo.values
tr = (part.split == "train").values
T = cell_masks(ims[tr], tipos[tr])

sub = part[part.split == PARTE]
meta = pd.read_csv(os.path.join(RAIZ, "data", "metadatos.csv"))
sub = sub[meta.oscura.values[sub.idx] == 0]                       # las celdas apagadas no tienen busbars visibles
if PARTE == "train" and len(sub) > N_MUESTRA:
    sub = sub.groupby(["tipo", "defectuosa"]).sample(frac=N_MUESTRA / len(sub), random_state=0)

METODOS = {"sin quitar": lambda n, img, m: n, "A · notch Fourier": lambda n, img, m: quitar_notch(n),
           "B · cierre morfológico": quitar_cierre}
filas = []
for _, r in sub.iterrows():
    k = int(r.idx); m = image_mask(ims[k], T[tipos[k]]); n, rel = normalizar(ims[k], m)
    for nombre, f in METODOS.items():
        t0 = time.perf_counter(); out = f(n, ims[k], m); ms = 1000 * (time.perf_counter() - t0)
        filas.append({"idx": k, "tipo": r.tipo, "defectuosa": r.defectuosa, "metodo": nombre, "ms": ms,
                      **metricas(n, out, ims[k], m, rel)})
D = pd.DataFrame(filas)

res = {"parte": PARTE, "n_celdas": int(sub.shape[0]), "metodos": {}}
for nombre, g in D.groupby("metodo", sort=False):
    e = {"contraste_busbar_antes_mediana": float(g.contraste_busbar_antes.median()),
         "contraste_busbar_despues_mediana": float(g.contraste_busbar_despues.median()),
         "cambio_fuera_busbar_mediana": float(g.cambio_fuera_busbar.median()),
         "ms_mediana": float(g.ms.median())}
    for t in ["mono", "poly", "todas"]:
        s = g if t == "todas" else g[g.tipo == t]
        e[f"auc_area_oscura_{t}"] = float(roc_auc_score(s.defectuosa, s.area_oscura_15))
    res["metodos"][nombre] = e
json.dump(res, open(os.path.join(MET, f"comparacion_busbars_{PARTE}.json"), "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print(pd.DataFrame(res["metodos"]).T.round(3).to_string())

# ---------------- figura c1: la comparación en 3 celdas
ej = [int(part[(part.split == "train") & (part.tipo == "mono") & (part.clase4 == 0)].idx.iloc[3]),
      int(part[(part.split == "train") & (part.tipo == "mono") & (part.clase4 == 3)].idx.iloc[12]),
      int(part[(part.split == "train") & (part.tipo == "poly") & (part.clase4 == 3)].idx.iloc[40])]
COLM = {"sin quitar": "#9aa0a6", "A · notch Fourier": "#6250d6", "B · cierre morfológico": "#c2780f"}
fig, axs = plt.subplots(3, 5, figsize=(12.5, 7.4), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.3]})
for i, k in enumerate(ej):
    m = image_mask(ims[k], T[tipos[k]]); n, rel = normalizar(ims[k], m)
    F, Hn, kv, kh = mascara_notch(n); a = quitar_notch(n); b = quitar_cierre(n, ims[k], m)
    A = np.log1p(np.abs(F))[100:200, 100:200]
    paneles = [(n, "Normalizada", "gray"), (None, "Espectro y notches", None),
               (a, "A · notch en Fourier", "gray"), (b, "B · cierre morfológico", "gray")]
    for j, (im, tt, cm) in enumerate(paneles):
        ax = axs[i, j]
        if j == 1:
            ax.imshow(A, cmap="gray"); ax.imshow(np.ma.masked_where(Hn[100:200, 100:200] > .5, Hn[100:200, 100:200]),
                                                 cmap="autumn", alpha=.75)
        else:
            ax.imshow(np.clip(im, .2, 1.25), cmap="gray", vmin=.2, vmax=1.25)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(tt, loc="left", fontsize=9)
    inner = m.copy()
    for im, lab, c, ls in [(n, "normalizada", COLM["sin quitar"], "-"), (a, "A · notch", COLM["A · notch Fourier"], "-"), (b, "B · cierre", COLM["B · cierre morfológico"], "--")]:
        prof = np.array([im[rr, inner[rr]].mean() if inner[rr].sum() > 50 else np.nan for rr in range(300)])
        axs[i, 4].plot(prof, color=c, lw=1.4, ls=ls, label=lab)
    axs[i, 4].set_ylim(.3, 1.2); axs[i, 4].yaxis.tick_right(); axs[i, 4].tick_params(labelsize=7.5)
    if i == 0: axs[i, 4].set_title("Brillo por fila (valles = busbars)", loc="left", fontsize=9); axs[i, 4].legend(frameon=False, fontsize=7.5, loc="lower center")
    if i == 2: axs[i, 4].set_xlabel("fila (px)")
    axs[i, 0].set_ylabel(f"#{k} · {tipos[k]} · P={part.prob[k]:.2f}", fontsize=8.5)
fig.subplots_adjust(wspace=.1, hspace=.1)
guardar(fig, os.path.join(FIG, "c1_notch_vs_cierre_ejemplos.png"))

# ---------------- figura c2: resumen cuantitativo
M = res["metodos"]; nombres = list(M)
cols = [COLM[x] for x in nombres]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
vals = [[M[x]["contraste_busbar_despues_mediana"] for x in nombres], [M[x]["cambio_fuera_busbar_mediana"] for x in nombres]]
tit = ["Busbar que queda (menor = mejor)", "Cambio fuera del busbar (menor = mejor)"]
for ax, v, t in zip(axs[:2], vals, tit):
    ax.barh(range(3), v, color=cols, height=.6)
    for y, x in enumerate(v): ax.text(x, y, f" {x:.3f}", va="center", fontsize=8.5, color=TINTA2)
    ax.set_yticks(range(3), nombres); ax.invert_yaxis(); ax.set_title(t, loc="left"); ax.set_xlim(0, max(v) * 1.35 + 1e-3)
ax = axs[2]; w = .38
for j, t in enumerate(["mono", "poly"]):
    v = [M[x][f"auc_area_oscura_{t}"] for x in nombres]
    ax.barh(np.arange(3) + (j - .5) * w, v, w - .04, color=cols, hatch=None if t == "mono" else "////", edgecolor="white", lw=0)
    for y, x in zip(np.arange(3) + (j - .5) * w, v): ax.text(x, y, f" {x:.2f}", va="center", fontsize=8, color=TINTA2)
ax.set_yticks(range(3), nombres); ax.invert_yaxis(); ax.set_xlim(.5, 1.0)
ax.bar(np.nan, np.nan, color="#9aa0a6", label="mono"); ax.bar(np.nan, np.nan, color="#9aa0a6", hatch="////", edgecolor="white", label="poly")
ax.legend(frameon=False, fontsize=8, loc="center right")
ax.set_title("AUC del área oscura (mayor = mejor)", loc="left")
fig.suptitle(f"Notch en Fourier vs. cierre morfológico · {res['n_celdas']} celdas de {PARTE}", x=.01, ha="left",
             fontsize=10, fontweight="bold")
fig.subplots_adjust(wspace=.75, top=.8)
guardar(fig, os.path.join(FIG, f"c2_notch_vs_cierre_metricas_{PARTE}.png"))
