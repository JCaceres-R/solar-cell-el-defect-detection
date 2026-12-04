"""Sustentación final · Figuras de zoom y paso a paso: qué es cada cosa de la celda y qué le hace cada filtro.

Uso:   python scripts/16_figuras_presentacion.py

Solo usa celdas de entrenamiento y validación (ninguna de prueba) y el sistema congelado tal cual (src/sistema.py, src/busbars.py, src/mapas.py):
no cambia ninguna cifra, solo muestra las etapas por dentro.

Salidas (reports/figures/):
  s1_que_es_cada_cosa.png    dónde están el busbar, los dedos, la grieta, la zona apagada y el grano, con zoom a cada uno
  s2_zoom_busbar.png         el mismo recorte con notch (A-global, A-filas) y con cierre (B), y lo que cambia cada uno
  s3_dedos_zoom.png          el rayado de los dedos antes y después del cierre 1×3, y su efecto en Sato
  s4_deficit_pasos.png       el mapa de zonas apagadas paso a paso, y por qué poly necesita otro umbral
  s5_sato_pasos.png          el mapa de grietas paso a paso, en mono y en poly
  s6_canales_cnn.png         los tres canales que recibe la red
  s7_rejilla_patron.png      los busbars como patrón: franjas a distancias fijas, con 3 o con 2 busbars
  s8_cierre_notch.png        el elemento estructurante del cierre y los agujeros del notch, con sus parámetros
"""
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "src"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import busbars as B
import mapas as Mp
from datos import cargar_imagenes
from estilo import TINTA, TINTA2, aplicar_estilo, guardar
from sistema import etapas, plantillas

aplicar_estilo()
FIG = os.path.join(RAIZ, "reports", "figures")
METAL, DEFECTO, NOCUENTA = "#00a08c", "#e02020", "#8a5a00"   # mismos colores que scripts/06_figuras_anatomia.py
VERDE = "#2fe0b0"

part = pd.read_csv(os.path.join(RAIZ, "data", "particion.csv"))
ims = cargar_imagenes(); tipos = part.tipo.values
T = plantillas(ims, tipos, part.split.values)
CELDAS = [15, 282, 923, 2371, 453, 810, 462, 666, 6]
assert (part.split[CELDAS] != "test").all()   # entrenamiento y validación; nunca prueba
E = {k: etapas(ims[k], tipos[k], T) for k in CELDAS}


def limpio(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bbbbbb")


def cruda(ax, k, rec=None):
    im = ims[k].astype(np.float32)
    lo, hi = np.percentile(im, 1), np.percentile(im, 99.8)
    if rec is not None:
        y0, y1, x0, x1 = rec; im = im[y0:y1, x0:x1]
    ax.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest"); limpio(ax)


def realce_dedos(k):
    """Divide por el fondo y suaviza en vertical: los dedos (líneas verticales finas) quedan a la vista."""
    f = ims[k].astype(np.float32)
    z = f / cv2.GaussianBlur(f, (0, 0), 5)
    return cv2.GaussianBlur(z, (0, 0), sigmaX=.01, sigmaY=4)


# =====================================================================================================================
# s1 · qué es cada cosa y dónde está
# =====================================================================================================================
# (celda, título, (y0, y1, x0, x1), color, qué hacemos, modo)
ZOOM = {
    15: [("BUSBAR", (120, 180, 30, 90), METAL, "metal · se quita", "crudo"),
         ("DEDOS", (70, 130, 120, 180), METAL, "metal · se atenúa", "dedos"),
         ("GRIETA", (66, 126, 214, 274), DEFECTO, "defecto · se busca", "crudo"),
         ("ZONA APAGADA", (0, 60, 44, 104), DEFECTO, "defecto · se busca", "crudo"),
         ("DEDO INTERRUMPIDO", (240, 300, 156, 216), NOCUENTA, "no cuenta en ELPV", "crudo")],
    282: [("BUSBAR", (50, 110, 30, 90), METAL, "metal · se quita", "crudo"),
          ("GRANO", (12, 72, 160, 220), NOCUENTA, "normal en poly · no cuenta", "crudo"),
          ("GRIETA", (100, 160, 110, 170), DEFECTO, "defecto · se busca", "crudo")],
}
fig = plt.figure(figsize=(15, 6.6))
gs = fig.add_gridspec(2, 6, width_ratios=[1.75, 1, 1, 1, 1, 1], wspace=.12, hspace=.38)
for fila, k in enumerate([15, 282]):
    a = fig.add_subplot(gs[fila, 0]); cruda(a, k)
    a.set_title(f"{'mono' if tipos[k] == 'mono' else 'poly'} · #{k} · etiqueta {part.prob[k] * 100:.0f} %", loc="left")
    for i, (nom, (y0, y1, x0, x1), col, que, modo) in enumerate(ZOOM[k]):
        a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=2.2))
        a.text(x0 + 3, y0 + 3, str(i + 1), color="white", fontsize=9, fontweight="bold", va="top",
               bbox=dict(boxstyle="square,pad=.15", fc=col, ec="none"))
        b = fig.add_subplot(gs[fila, i + 1])
        if modo == "dedos":
            z = realce_dedos(k)[y0:y1, x0:x1]
            b.imshow(z, cmap="gray", vmin=.975, vmax=1.025, interpolation="nearest"); limpio(b)
            b.set_xlabel("contraste realzado ×20", fontsize=8, color=TINTA2)
        else:
            cruda(b, k, (y0, y1, x0, x1))
        for s in b.spines.values():
            s.set_color(col); s.set_linewidth(2.4)
        b.set_title(f"{i + 1} · {nom}", loc="left", color=col if col != METAL else "#007a6b")
        b.text(.5, -.04 if modo != "dedos" else -.16, que, transform=b.transAxes, ha="center", va="top", fontsize=8.5,
               color=TINTA)
guardar(fig, os.path.join(FIG, "s1_que_es_cada_cosa.png"))

# =====================================================================================================================
# s2 · zoom al busbar: notch frente a cierre (y una grieta que lo cruza)
# =====================================================================================================================
REC = (20, 125, 150, 296)
fig, axs = plt.subplots(2, 4, figsize=(14, 5.6))
for fila, k in enumerate([15]):
    e = E[k]; In, M, bb = e["In"], e["M"], e["bb"]
    salidas = [("Antes (normalizada)", B.rellenar_fuera(In, M)), ("A-global · notch en toda la celda", B.notch(In, M, bb)),
               ("A-filas · notch solo en la banda", B.notch_filas(In, M, bb)), ("B · cierre vertical 21 px", B.cierre(In, M, bb))]
    y0, y1, x0, x1 = REC
    for j, (t, I) in enumerate(salidas):
        a = axs[0, j]; a.imshow(I[y0:y1, x0:x1], cmap="gray", vmin=.35, vmax=1.15, interpolation="nearest"); limpio(a)
        a.set_title(t, loc="left")
        a = axs[1, j]
        if j == 0:
            banda = B.filas_banda(bb)[y0:y1]
            a.imshow(I[y0:y1, x0:x1], cmap="gray", vmin=.35, vmax=1.15, interpolation="nearest", alpha=.55)
            o = np.zeros((y1 - y0, x1 - x0, 4)); o[banda] = (0, .63, .55, .45); a.imshow(o, interpolation="nearest")
            a.set_title("filas de busbar detectadas (v2)", loc="left", color="#007a6b"); limpio(a)
            continue
        d = (I - salidas[0][1])[y0:y1, x0:x1]
        a.imshow(d, cmap="RdBu_r", vmin=-.3, vmax=.3, interpolation="nearest"); limpio(a)
        fuera = np.abs(I - salidas[0][1])[M & ~B.filas_banda(bb)[:, None]].mean() * 100
        a.set_title(f"cambio · fuera de la banda: {fuera:.1f} %".replace(".", ","), loc="left", fontsize=8.5)
fig.subplots_adjust(wspace=.05, hspace=.22)
guardar(fig, os.path.join(FIG, "s2_zoom_busbar.png"))

# =====================================================================================================================
# s3 · dedos: el rayado antes y después del cierre 1×3
# =====================================================================================================================
k = 2371; e = E[k]
REC = (60, 150, 20, 140)
Ib = np.clip(e["Ib"], 0, 1.3).astype(np.float32); Ib[~e["M"]] = np.median(Ib[e["M"]])
pasos = [("sin busbars, con dedos", Ib), ("cierre 1×3 (el elegido)", B.quitar_dedos(Ib, 3)),
         ("cierre 1×7 (demasiado)", B.quitar_dedos(Ib, 7))]
fig, axs = plt.subplots(2, 4, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
y0, y1, x0, x1 = REC
for j, (t, I) in enumerate(pasos):
    a = axs[0, j]; a.imshow(I[y0:y1, x0:x1], cmap="gray", vmin=.55, vmax=1.1, interpolation="nearest"); limpio(a)
    a.set_title(t, loc="left")
    R = Mp.sato_crestas(I, e["M"]); g, L, _ = Mp.grietas(R, e["interior"])
    a = axs[1, j]; a.imshow(R[y0:y1, x0:x1], cmap="magma", vmin=0, vmax=.08, interpolation="nearest"); limpio(a)
    o = np.zeros((*g.shape, 4)); o[g] = (.18, .88, .69, 1); a.imshow(o[y0:y1, x0:x1], interpolation="nearest")
    a.set_title(f"Sato · {L:.0f} px marcados en la celda", loc="left")
a = axs[0, 3]
for (t, I), c in zip(pasos, ["#888888", "#7a5ad0", "#33278f"]):
    a.plot(np.arange(x0, x1), I[95:115, x0:x1].mean(0), color=c, lw=1.4, label=t.split(" (")[0])
a.set_title("brillo por columna (filas 95-115)", loc="left"); a.set_xlabel("columna (px)", fontsize=8)
a.legend(fontsize=7.5, frameon=False, loc="lower left")
axs[1, 3].axis("off")
axs[1, 3].text(0, .95, "Cada dedo es un valle de 1-2 px.\nEl cierre 1×3 rellena los valles más\nangostos que 3 px: "
               "el rayado fino se va.\nLo ancho se queda: una grieta, o este\ndedo interrumpido, que sigue marcado.\n\n"
               "Con 1×7 se borra todo, también\nlas grietas verticales reales\n(solo el 6 % sigue marcándose).",
               va="top", fontsize=9, color=TINTA)
fig.subplots_adjust(wspace=.08, hspace=.22)
guardar(fig, os.path.join(FIG, "s3_dedos_zoom.png"))

# =====================================================================================================================
# s4 · mapa de zonas apagadas paso a paso
# =====================================================================================================================
fig, axs = plt.subplots(2, 5, figsize=(15, 6.4))
for fila, k in enumerate([453, 810]):
    e = E[k]; Ic, M, n = e["Ic"], e["M"], e["interior"]
    g = cv2.GaussianBlur(Ic, (0, 0), Mp.SIGMA_D); med = np.median(Ic[M]); D = e["D"]
    p = [("1 · celda limpia Ic", Ic, "gray", (.2, 1.2)), (f"2 · suavizada G σ={Mp.SIGMA_D:.0f}", g, "gray", (.2, 1.2)),
         ("3 · ÷ mediana de la celda", np.where(n, g / med, np.nan), "gray", (.2, 1.2)),
         ("4 · déficit D = máx(0, 1 − 3)", np.where(n, D, np.nan), "magma_r", (0, .8))]
    for j, (t, I, cm, (lo, hi)) in enumerate(p):
        a = axs[fila, j]; a.imshow(I, cmap=cm, vmin=lo, vmax=hi); limpio(a); a.set_title(t, loc="left")
    a = axs[fila, 4]; a.imshow(Ic, cmap="gray", vmin=.2, vmax=1.2); limpio(a)
    for u, c in ([(.15, "#e02020")] if tipos[k] == "mono" else [(.15, "#e02020"), (.40, "#1f6fd6")]):
        z = (D > u) & n
        a.contour(z, levels=[.5], colors=[c], linewidths=1.4)
        a.text(5, 290 - (25 if u == .40 else 0), f"D > {u:.2f}: {z[n].mean() * 100:.1f} % de la celda".replace(".", ","),
               color="white", fontsize=8, fontweight="bold", bbox=dict(boxstyle="round,pad=.2", fc=c, ec="none"))
    a.set_title("5 · umbral → zona apagada", loc="left")
    axs[fila, 0].set_ylabel(f"{tipos[k]} #{k}\netiqueta {part.prob[k] * 100:.0f} %", fontsize=9.5)
fig.subplots_adjust(wspace=.05, hspace=.2)
guardar(fig, os.path.join(FIG, "s4_deficit_pasos.png"))

# =====================================================================================================================
# s5 · mapa de grietas paso a paso
# =====================================================================================================================
fig, axs = plt.subplots(2, 5, figsize=(15, 6.4))
for fila, k in enumerate([462, 666]):
    e = E[k]; Ic, R, n = e["Ic"], e["R"], e["interior"]
    v = R[n]; med = np.median(v); mad = np.median(np.abs(v - med)) + 1e-9
    z = ((R - med) / (1.4826 * mad) > Mp.K_MAD) & n
    from skimage import morphology
    z2 = morphology.remove_small_objects(z, max_size=25)
    g, L, _ = Mp.grietas(R, n)
    a = axs[fila, 0]; a.imshow(Ic, cmap="gray", vmin=.2, vmax=1.2); limpio(a); a.set_title("1 · celda limpia Ic", loc="left")
    a = axs[fila, 1]; a.imshow(R, cmap="magma", vmin=0, vmax=.1); limpio(a); a.set_title("2 · respuesta de Sato σ 1-2", loc="left")
    for j, (t, m) in enumerate([(f"3 · > mediana + {Mp.K_MAD:.0f} MAD", z), (f"4 · solo trazos ≥ {Mp.LARGO_MIN} px", g)]):
        a = axs[fila, 2 + j]; a.imshow(m, cmap="gray_r", interpolation="nearest"); limpio(a)
        a.set_title(t, loc="left"); a.set_xlabel(f"{int(m.sum())} px", fontsize=8.5)
    a = axs[fila, 4]; a.imshow(Ic, cmap="gray", vmin=.2, vmax=1.2); limpio(a)
    o = np.zeros((*g.shape, 4)); o[g] = (.18, .88, .69, 1); a.imshow(o, interpolation="nearest")
    a.set_title(f"5 · grietas: largo {L:.0f} px", loc="left")
    axs[fila, 0].set_ylabel(f"{tipos[k]} #{k}\netiqueta {part.prob[k] * 100:.0f} %", fontsize=9.5)
fig.subplots_adjust(wspace=.05, hspace=.22)
guardar(fig, os.path.join(FIG, "s5_sato_pasos.png"))

# =====================================================================================================================
# s6 · los tres canales de la red
# =====================================================================================================================
fig, axs = plt.subplots(3, 4, figsize=(9.6, 7.4))
for fila, k in enumerate([923, 6, 282]):
    X = E[k]["X"]
    cruda(axs[fila, 0], k)
    for j in range(3):
        a = axs[fila, j + 1]; a.imshow(X[j], cmap="gray", vmin=0, vmax=255); limpio(a)
    axs[fila, 0].set_ylabel(f"{tipos[k]} #{k}\n{part.prob[k] * 100:.0f} %", fontsize=9)
for j, t in enumerate(["celda cruda (no entra)", "canal 1 · celda limpia Ic", "canal 2 · déficit D", "canal 3 · crestas (Sato)"]):
    axs[0, j].set_title(t, loc="left", fontsize=9)
fig.subplots_adjust(wspace=.05, hspace=.08)
guardar(fig, os.path.join(FIG, "s6_canales_cnn.png"))

# =====================================================================================================================
# s7 · los busbars son un patrón: franjas oscuras a distancias fijas (3 a ~99 px, o 2 a ~143 px)
# =====================================================================================================================
UD = "#80393d"


def perfil_filas(I, M):
    cols = M[150 - 60:150 + 60].mean(0) > .5
    return B.rellenar_fuera(I, M)[:, cols].mean(1)


E2 = {2493: etapas(ims[2493], tipos[2493], T)}
assert part.split[2493] != "test"
fig, axs = plt.subplots(1, 4, figsize=(13, 4.1), gridspec_kw={"width_ratios": [1, .55, 1, .55]})
for c, k in enumerate([15, 2493]):
    e = E[k] if k in E else E2[k]
    In, M, bb = e["In"], e["M"], e["bb"]
    filas = [b["fila"] for b in bb]
    a = axs[2 * c]; a.imshow(np.where(M, In, np.nan), cmap="gray", vmin=.35, vmax=1.15, interpolation="nearest"); limpio(a)
    xs = np.where(M.any(0))[0]
    for b in bb:
        a.fill_between([xs[0] - .5, xs[-1] + .5], b["y0"] - .5, b["y1"] + .5, color=METAL, alpha=.35, lw=0)
    for f0, f1 in zip(filas[:-1], filas[1:]):
        a.annotate("", xy=(22, f1), xytext=(22, f0), arrowprops=dict(arrowstyle="<->", color=UD, lw=1.6))
        a.text(28, (f0 + f1) / 2, f"{f1 - f0} px", color=UD, fontsize=10, fontweight="bold", va="center",
               bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=.85))
    n = len(bb)
    a.set_title(f"Celda #{k} · {tipos[k]} · {n} busbars", loc="left")
    p = perfil_filas(In, M)
    a = axs[2 * c + 1]; a.plot(p, np.arange(300), color=TINTA, lw=1.2); a.set_ylim(299, 0); a.set_xlim(.3, 1.1)
    for f in filas:
        a.axhline(f, color=METAL, lw=1, ls="--")
    a.set_yticks([]); a.set_xticks([.4, .7, 1.0]); a.set_xlabel("brillo medio\nde cada fila", fontsize=8.5)
    a.set_title("perfil", loc="left")
fig.subplots_adjust(wspace=.08)
guardar(fig, os.path.join(FIG, "s7_rejilla_patron.png"))

# =====================================================================================================================
# s8 · cómo se borran: el elemento estructurante del cierre (B) y los agujeros del notch (A)
# =====================================================================================================================
e = E[15]; In, M, bb = e["In"], e["M"], e["bb"]
f0 = B.rellenar_fuera(In, M); Ib = B.cierre(In, M, bb); Ia = B.notch(In, M, bb)
bc = bb[len(bb) // 2]; fc = bc["fila"]; Pp = B.periodo(bb); v0 = 300 / Pp
cols = M[150 - 60:150 + 60].mean(0) > .5
p0 = f0[:, cols].mean(1)
fondo = np.median(np.r_[p0[fc - 30:fc - 12], p0[fc + 12:fc + 30]])
mitad = p0[fc] + (fondo - p0[fc]) / 2
ancho = int(((p0[fc - 15:fc + 16] < mitad)).sum())          # ancho del valle a media profundidad (px)
fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), gridspec_kw={"width_ratios": [1, 1.25, 1.35]})
# fila 1 · cierre
y0, y1, x0, x1 = fc - 22, fc + 23, 150, 180
a = axs[0, 0]; a.imshow(f0[y0:y1, x0:x1], cmap="gray", vmin=.35, vmax=1.15, interpolation="nearest"); limpio(a)
xc = 14
for r in range(fc - 10, fc + 11):
    a.add_patch(Rectangle((xc - .5, r - y0 - .5), 1, 1, fc=UD, ec="white", lw=.6, alpha=.85))
a.annotate("", xy=(xc + 2.2, fc - 10 - y0 - .5), xytext=(xc + 2.2, fc + 10 - y0 + .5), arrowprops=dict(arrowstyle="<->", color=UD, lw=1.4))
a.text(xc + 3, fc - y0 - 4, "21 px", color=UD, fontsize=10, fontweight="bold", bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none"))
a.text(xc + 3, fc - y0 + 5, f"este busbar\n≈ {ancho} px", color="#007a6b", fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none"))
a.set_title("B · elemento estructurante\n1 × 21 px: una columna", loc="left")
a = axs[0, 1]
r = np.arange(fc - 30, fc + 31)
dil = cv2.dilate(p0.astype(np.float32).reshape(-1, 1), B._lineal_v(21)).ravel()
cie = cv2.erode(dil.reshape(-1, 1), B._lineal_v(21)).ravel()
a.plot(r, p0[r], color="#8b8a85", lw=2, label="antes")
a.plot(r, dil[r], color=UD, lw=1.2, ls=":", label="1 · dilatar: máximo en la ventana")
a.plot(r, cie[r], color=UD, lw=2.4, label="2 · erosionar: mínimo → cierre")
a.annotate("", xy=(fc - 10, .42), xytext=(fc + 10, .42), arrowprops=dict(arrowstyle="<->", color=UD, lw=1.2))
a.text(fc, .44, "ventana de 21 px", color=UD, ha="center", fontsize=8.5)
a.set_ylim(.38, 1.08); a.set_xlabel("fila de la celda"); a.set_ylabel("brillo")
a.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, .1))
a.set_title("Qué hace en una columna: el valle más angosto\nque 21 px se rellena", loc="left")
REC = (20, 125, 150, 296)
yy0, yy1, xx0, xx1 = REC
a = axs[0, 2]; a.imshow(Ib[yy0:yy1, xx0:xx1], cmap="gray", vmin=.35, vmax=1.15, interpolation="nearest"); limpio(a)
a.set_title("Resultado del cierre, solo en las filas\ndel busbar ± 3 px (validación: queda 0,9 %)", loc="left")
# fila 2 · notch
F = np.fft.fftshift(np.fft.fft2(f0 - f0.mean())); S = np.log1p(np.abs(F)); S /= np.percentile(S, 99.9)
c0, c1 = 125, 176
a = axs[1, 0]; a.imshow(np.clip(S[c0:c1, c0:c1], 0, 1), cmap="gray", interpolation="nearest"); limpio(a)
for k in range(1, 9):
    for s in (1, -1):
        v = 150 + s * k * v0
        if c0 <= v < c1:
            a.add_patch(plt.Circle((150 - c0, v - c0), 1.2, fill=False, ec=UD, lw=1.1))
a.set_title(f"A · espectro de Fourier: el patrón deja\npuntos en el eje vertical, cada 300/P = {v0:.1f}".replace(".", ","), loc="left")
Hf = B.filtro_notch(Pp)
a = axs[1, 1]; a.imshow(Hf[c0:c1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest"); limpio(a)
a.set_title(f"Filtro notch: un agujero gaussiano (σ = 1)\nen cada armónico k·{v0:.1f}, k = 1 … 24".replace(".", ","), loc="left")
a = axs[1, 2]; a.imshow(Ia[yy0:yy1, xx0:xx1], cmap="gray", vmin=.35, vmax=1.15, interpolation="nearest"); limpio(a)
a.set_title("Resultado del notch: queda una sombra\n(validación: 5,9 %; cambia 3,4 % el resto)", loc="left")
fig.subplots_adjust(wspace=.3, hspace=.38)
guardar(fig, os.path.join(FIG, "s8_cierre_notch.png"))
print("listo")
