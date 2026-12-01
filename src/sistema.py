"""Semana 4 · El sistema congelado en el Avance 3 (etiqueta `sistema-congelado`), de la imagen cruda al veredicto.

Lo usan scripts/14_prueba.py (medición única en prueba) y scripts/15_demo.py (aplicación). No cambia nada del sistema:

  1. máscara de la celda (plantilla por tipo, hecha solo con ENTRENAMIENTO) y normalización In (ec. 1)
  2. detección de busbars v2 y cierre vertical (B, ec. 3)
  3. dedos: cierre horizontal 1×3
  4. mapas: déficit D (ec. 5) y crestas de Sato σ 1-2 (ec. 4) -> zonas apagadas y grietas (apoyo visual)
  5. CNN v2 (misma red que scripts/12_cnn.py) sobre [Ic, D, crestas] a 128 × 128, con la imagen y sus dos volteos,
     promedio de las 5 semillas: modelos/cnn_v2/cnn_B-dedos_s{0..4}.pt
  6. veredicto: defectuosa si la predicción media es >= 0,5 (umbral fijo, no se ajustó)
"""
import json
import os
import time

import numpy as np

import busbars as B
import mapas as Mp
from preproc import cell_masks, image_mask

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELOS = os.path.join(RAIZ, "modelos", "cnn_v2")
VARIANTE, SEMILLAS, UMBRAL = "B-dedos", (0, 1, 2, 3, 4), 0.5
NORMALIZACION = os.path.join(MODELOS, "normalizacion_B-dedos.json")   # media y sd por canal de ENTRENAMIENTO


def red_v2():
    """La red v2 de scripts/12_cnn.py, con los mismos nombres de capas para cargar sus pesos."""
    import torch
    import torch.nn as nn

    def bloque(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    class Red(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = nn.Sequential(bloque(3, 32), bloque(32, 64), bloque(64, 128), bloque(128, 192), bloque(192, 256))
            s.h = nn.Sequential(nn.Dropout(.4), nn.Linear(256, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))

        def forward(s, x):
            x = s.f(x); x = torch.amax(x, (2, 3)) * .5 + x.mean((2, 3)) * .5
            return torch.sigmoid(s.h(x)).squeeze(1)

    return Red()


class Ensamble:
    """Las 5 redes del sistema congelado. predecir(X uint8 N×3×128×128) -> (media, por semilla N×5)."""

    def __init__(self, dispositivo=None):
        import torch
        self.torch = torch
        self.dev = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        z = json.load(open(NORMALIZACION))
        self.mu = np.array(z["media"], np.float32).reshape(1, 3, 1, 1)
        self.sd = np.array(z["sd"], np.float32).reshape(1, 3, 1, 1)
        self.redes = []
        for s in SEMILLAS:
            r = red_v2()
            r.load_state_dict(torch.load(os.path.join(MODELOS, f"cnn_{VARIANTE}_s{s}.pt"), map_location=self.dev))
            self.redes.append(r.to(self.dev).eval())

    def predecir(self, X, lote=128):
        torch = self.torch
        Xn = (X.astype(np.float32) / 255.0 - self.mu) / self.sd
        out = []
        with torch.no_grad():
            for i in range(0, len(Xn), lote):
                xb = torch.from_numpy(Xn[i:i + lote]).to(self.dev)
                out.append(np.stack([((r(xb) + r(xb.flip(3)) + r(xb.flip(2))) / 3).cpu().numpy() for r in self.redes], 1))
        P = np.concatenate(out)
        return P.mean(1), P


def plantillas(ims, tipos, split):
    """Máscaras geométricas por tipo, hechas SOLO con las celdas de entrenamiento (como en las semanas 1-3)."""
    tr = np.asarray(split) == "train"
    return cell_masks(ims[tr], np.asarray(tipos)[tr])


def etapas(img, tipo, T):
    """Todas las etapas de una celda, con el tiempo de cada una (ms). No incluye la CNN."""
    t, ms = time.perf_counter(), {}

    def marca(k):
        nonlocal t
        ms[k] = 1000 * (time.perf_counter() - t); t = time.perf_counter()

    m = image_mask(img, T[tipo]); f = img.astype(np.float32)
    In = f / (np.percentile(f[m], 90) + 1e-6); marca("mascara_normalizacion")
    bb = B.detectar(In, m); Ib = np.clip(B.cierre(In, m, bb), 0, 1.3); marca("busbars")
    Ic = Mp.limpiar(In, m, bb, "B", dedos=3); marca("dedos")
    D = Mp.deficit(Ic, m); R = Mp.sato_crestas(Ic, m); n = Mp.interior(m)
    g, L, Lmax = Mp.grietas(R, n); apag = D > Mp.UMBRAL_D[tipo]; apag[~n] = False; marca("mapas")
    X = Mp.entrada_cnn(Ic, D, R); marca("entrada_cnn")
    return {"img": img, "tipo": tipo, "M": m, "In": In, "bb": bb, "Ib": Ib, "Ic": Ic, "D": D, "R": R, "interior": n,
            "grietas": g, "largo_grietas": float(L), "grieta_max": float(Lmax), "apagada": apag,
            "area_apagada": float(apag[n].mean()), "X": X, "ms": ms}
