"""Semana 4 · Aplicación de demostración: una celda entra con su tipo y sale el veredicto, cada etapa y los mapas.

Usa el sistema congelado tal cual (src/sistema.py). Por defecto muestra celdas de los paneles de PRUEBA.

Uso (desde la raíz del repo, con requirements.txt + torch):
  python scripts/15_demo.py                              ventana interactiva con celdas de prueba al azar
  python scripts/15_demo.py --celda 2436                 una celda del dataset por su índice (0-2623)
  python scripts/15_demo.py --imagen celda.png --tipo poly   una imagen propia (se lleva a 300 × 300, escala de grises)
  python scripts/15_demo.py --lote 12 --salida reports/demo  guarda 12 láminas sin abrir ventana (respaldo de la demo)

Teclas en la ventana:
  espacio / →  otra celda          m  solo mono       p  solo poly       t  mono y poly
  d  solo defectuosas (ELPV)       e  solo errores del sistema            a  todas otra vez
  g  guardar la lámina en reports/demo/                                    q  salir

Requisitos: haber corrido scripts/14_prueba.py una vez (crea modelos/cnn_v2/normalizacion_B-dedos.json).
"""
import argparse
import os
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "src"))

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--celda", type=int); ap.add_argument("--imagen"); ap.add_argument("--tipo", choices=("mono", "poly"))
ap.add_argument("--lote", type=int); ap.add_argument("--salida", default=os.path.join(RAIZ, "reports", "demo"))
ap.add_argument("--todas", action="store_true", help="elegir al azar entre las 2.624 celdas, no solo las de prueba")
ap.add_argument("--semilla", type=int, default=None)
args = ap.parse_args()

import matplotlib
if args.lote:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sistema as S
from datos import cargar_imagenes
from estilo import COL_TIPO, GRIS, TINTA, TINTA2, aplicar_estilo

aplicar_estilo()
ROJO, VERDE = "#c0392b", "#1b8c60"

print("cargando el sistema congelado…", flush=True)
t0 = time.time()
part = pd.read_csv(os.path.join(RAIZ, "data", "particion.csv"))
ims = cargar_imagenes(); T = S.plantillas(ims, part.tipo.values, part.split.values)
ens = S.Ensamble(); ens.predecir(np.zeros((1, 3, 128, 128), np.uint8))   # calienta la GPU
pred_csv = os.path.join(RAIZ, "reports", "metricas", "semana4_pred_prueba.csv")
PR = pd.read_csv(pred_csv).set_index("idx") if os.path.exists(pred_csv) else None
print(f"listo en {time.time() - t0:.1f} s ({ens.dev})", flush=True)


def analizar(img, tipo):
    e = S.etapas(img, tipo, T)
    t = time.perf_counter(); p, p5 = ens.predecir(e["X"][None]); e["ms"]["cnn_5_semillas"] = 1000 * (time.perf_counter() - t)
    e["p"], e["p5"] = float(p[0]), p5[0]
    return e


def lamina(e, titulo, etiqueta=None, fig=None):
    fig = fig or plt.figure(figsize=(15, 7.6))
    fig.clf()
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.25], wspace=.08, hspace=.22)
    A = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(4)]
    n = e["interior"]

    A[0].imshow(e["img"], cmap="gray"); A[0].set_title("1 · celda cruda", loc="left")
    A[1].imshow(e["In"], cmap="gray", vmin=0, vmax=1.2)
    for b in e["bb"]:
        A[1].axhspan(b["y0"] - .5, b["y1"] + .5, color="#00a3ff", alpha=.35, lw=0)
    A[1].set_title(f"2 · normalizada · {len(e['bb'])} busbars", loc="left")
    A[2].imshow(e["Ib"], cmap="gray", vmin=0, vmax=1.2); A[2].set_title("3 · sin busbars (cierre B)", loc="left")
    A[3].imshow(e["Ic"], cmap="gray", vmin=0, vmax=1.2); A[3].set_title("4 · sin dedos (1×3) = Ic", loc="left")
    A[4].imshow(e["Ic"], cmap="gray", vmin=0, vmax=1.2)
    A[4].imshow(np.ma.masked_less_equal(e["D"], .05), cmap="magma_r", vmin=0, vmax=.8, alpha=.75)
    A[4].contour(e["apagada"], [.5], colors="#00a3ff", linewidths=1.1)
    A[4].set_title(f"5 · déficit · apagada {e['area_apagada'] * 100:.1f} %", loc="left")
    A[5].imshow(e["R"], cmap="magma", vmin=0, vmax=np.percentile(e["R"][n], 99.8))
    A[5].contour(e["grietas"], [.5], colors="#12d6b0", linewidths=1)
    A[5].set_title(f"6 · crestas · grietas {e['largo_grietas']:.0f} px", loc="left")
    A[6].imshow(e["img"], cmap="gray")
    A[6].contour(e["apagada"], [.5], colors="#00a3ff", linewidths=1.2)
    A[6].contour(e["grietas"], [.5], colors="#12d6b0", linewidths=1.2)
    A[6].set_title("7 · mapa sobre la celda", loc="left")
    sep = np.full((128, 6), 255, np.uint8)
    A[7].imshow(np.vstack([np.hstack([e["X"][0], sep, e["X"][1]]), np.full((6, 262), 255, np.uint8),
                           np.hstack([e["X"][2], sep, np.full((128, 128), 255, np.uint8)])]), cmap="gray", vmin=0, vmax=255)
    A[7].text(250, 196, "3 canales\nde 128 px\n\narriba: Ic, D\nabajo: R", fontsize=8, color=TINTA2, ha="right", va="center")
    A[7].set_title("8 · lo que ve la CNN", loc="left")
    for a in A:
        a.set_xticks([]); a.set_yticks([])

    # veredicto
    v = fig.add_subplot(gs[:, 4]); v.set_xlim(0, 1); v.set_ylim(0, 1); v.axis("off")
    defect = e["p"] >= S.UMBRAL
    v.text(.02, .97, titulo, fontsize=10, color=COL_TIPO[e["tipo"]], weight="bold", va="top")
    v.text(.02, .86, "DEFECTUOSA" if defect else "FUNCIONAL", fontsize=26, weight="bold", color=ROJO if defect else VERDE, va="top")
    v.text(.02, .76, f"predicción {e['p']:.2f}  (umbral {S.UMBRAL:g})", fontsize=11, color=TINTA, va="top")
    # barra de probabilidad con las 5 semillas
    y0 = .64
    v.add_patch(plt.Rectangle((.02, y0), .94, .04, color=GRIS, lw=0))
    v.add_patch(plt.Rectangle((.02, y0), .94 * e["p"], .04, color=ROJO if defect else VERDE, lw=0))
    v.plot([.02 + .94 * S.UMBRAL] * 2, [y0 - .015, y0 + .055], color=TINTA, lw=1.2)
    v.scatter(.02 + .94 * e["p5"], [y0 - .03] * 5, s=18, color=TINTA2, marker="|")
    v.text(.02, y0 - .07, "0", fontsize=8, color=TINTA2); v.text(.96, y0 - .07, "1", fontsize=8, color=TINTA2, ha="right")
    v.text(.5, y0 - .07, "rayitas: las 5 semillas", fontsize=8, color=TINTA2, ha="center")
    if etiqueta is not None:
        ok = (etiqueta >= .5) == defect
        v.text(.02, .5, f"ELPV: {etiqueta * 100:.0f} % de defecto → {'defectuosa' if etiqueta >= .5 else 'funcional'}",
               fontsize=10, color=TINTA, va="top")
        v.text(.02, .45, "acierto" if ok else ("falso positivo" if defect else "falso negativo"), fontsize=12, weight="bold",
               color=VERDE if ok else ROJO, va="top")
    lin = [f"{k.replace('_', ' ')}: {ms:.0f} ms" for k, ms in e["ms"].items()]
    v.text(.02, .36, "tiempo por etapa\n" + "\n".join(lin) + f"\ntotal: {sum(e['ms'].values()):.0f} ms",
           fontsize=8.5, color=TINTA2, va="top", family="DejaVu Sans Mono")
    v.text(.02, .02, "Mapas: apoyo visual, no se miden (ELPV no dice dónde está el defecto).\nSolo el veredicto se evalúa.",
           fontsize=7.5, color=TINTA2, va="bottom")
    return fig


def de_celda(i):
    e = analizar(ims[i], part.tipo[i])
    t = f"celda #{i} · {part.tipo[i]} · panel {part.panel_cod[i]} · {part.split[i]}"
    return e, t, float(part.prob[i])


def imprimir(e, titulo, etiqueta):
    s = f"{titulo}: {'DEFECTUOSA' if e['p'] >= S.UMBRAL else 'funcional'} ({e['p']:.2f})"
    if etiqueta is not None:
        s += f" · ELPV {etiqueta * 100:.0f} %"
    print(s, flush=True)


if args.imagen:
    from PIL import Image
    import cv2
    assert args.tipo, "con --imagen hay que decir --tipo mono o --tipo poly"
    img = np.asarray(Image.open(args.imagen).convert("L"))
    if img.shape != (300, 300):
        img = cv2.resize(img, (300, 300), interpolation=cv2.INTER_AREA)
    e = analizar(img, args.tipo); titulo = os.path.basename(args.imagen) + f" · {args.tipo}"
    imprimir(e, titulo, None); fig = lamina(e, titulo)
    os.makedirs(args.salida, exist_ok=True)
    ruta = os.path.join(args.salida, os.path.splitext(os.path.basename(args.imagen))[0] + "_demo.png")
    fig.savefig(ruta, dpi=130, bbox_inches="tight"); print("guardada en", ruta)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    sys.exit()

rng = np.random.default_rng(args.semilla)
base = part if args.todas else part[part.split == "test"]

if args.celda is not None:
    e, t, y = de_celda(args.celda); imprimir(e, t, y); lamina(e, t, y); plt.show(); sys.exit()

if args.lote:
    os.makedirs(args.salida, exist_ok=True)
    # respaldo: mitad aciertos y mitad errores si hay predicciones de prueba; si no, al azar
    if PR is not None and not args.todas:
        err = PR[PR.error.notna() & (PR.error != "")].index.values; ok = PR[PR.error.isna() | (PR.error == "")].index.values
        k = args.lote // 3
        sel = list(rng.choice(ok, args.lote - k, replace=False)) + list(rng.choice(err, k, replace=False))
    else:
        sel = list(rng.choice(base.idx.values, args.lote, replace=False))
    for i in sel:
        e, t, y = de_celda(int(i)); imprimir(e, t, y)
        f = lamina(e, t, y); f.savefig(os.path.join(args.salida, f"demo_{int(i):04d}.png"), dpi=130, bbox_inches="tight"); plt.close(f)
    print(f"{len(sel)} láminas en {args.salida}")
    sys.exit()

# ventana interactiva
estado = {"tipo": None, "filtro": "todas", "actual": None}
fig = plt.figure(figsize=(15, 7.6))
try:
    fig.canvas.manager.set_window_title("Celdas EL · sistema congelado")
except Exception:
    pass


def candidatos():
    q = base
    if estado["tipo"]:
        q = q[q.tipo == estado["tipo"]]
    if estado["filtro"] == "defectuosas":
        q = q[q.prob >= .5]
    elif estado["filtro"] == "errores" and PR is not None:
        q = q[q.idx.isin(PR[PR.error.isin(["FP", "FN"])].index)]
    return q.idx.values


def otra():
    c = candidatos()
    if not len(c):
        print("no hay celdas con ese filtro"); return
    i = int(rng.choice(c)); estado["actual"] = i
    e, t, y = de_celda(i); imprimir(e, t, y)
    lamina(e, t, y, fig)
    fig.text(.01, .005, "espacio: otra · m/p/t: mono/poly/todas · d: defectuosas · e: errores · a: sin filtro · g: guardar · q: salir"
             f"   [filtro: {estado['tipo'] or 'mono y poly'}, {estado['filtro']}]", fontsize=8, color=TINTA2)
    fig.canvas.draw_idle()


def tecla(ev):
    k = ev.key
    if k in (" ", "right", "n"):
        otra()
    elif k in ("m", "p", "t"):
        estado["tipo"] = {"m": "mono", "p": "poly", "t": None}[k]; otra()
    elif k == "d":
        estado["filtro"] = "defectuosas"; otra()
    elif k == "e":
        estado["filtro"] = "errores"; otra()
    elif k == "a":
        estado["filtro"] = "todas"; otra()
    elif k == "g" and estado["actual"] is not None:
        os.makedirs(args.salida, exist_ok=True)
        r = os.path.join(args.salida, f"demo_{estado['actual']:04d}.png"); fig.savefig(r, dpi=130, bbox_inches="tight"); print("guardada en", r)
    elif k == "q":
        plt.close(fig)


for k in ("keymap.save", "keymap.grid", "keymap.pan", "keymap.back", "keymap.forward", "keymap.quit", "keymap.yscale",
          "keymap.xscale", "keymap.home", "keymap.zoom", "keymap.fullscreen"):
    plt.rcParams[k] = []
fig.canvas.mpl_connect("key_press_event", tecla)
otra()
plt.show()
