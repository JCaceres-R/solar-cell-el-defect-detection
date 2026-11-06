"""Comparación de dos alternativas para quitar la estructura regular de la celda (busbars y dedos).

Es la "comparación de dos alternativas en una etapa importante" que pide el curso. Ambas son técnicas
vistas en clase:

  A · Filtro NOTCH en Fourier (lab 9). Los busbars son bandas horizontales que se repiten -> en el
      espectro son picos sobre el eje vertical (kx = 0); los dedos, picos sobre el eje horizontal.
      Se detectan esos picos en cada celda y se atenúan con notches gaussianos estrechos.
  B · CIERRE MORFOLÓGICO (lab 10), la línea base de src/preproc.py: se detectan las filas de busbar
      por el perfil y se cierran con un elemento vertical solo en esa banda; los dedos, con un cierre
      horizontal corto.

Ambas parten de la misma celda normalizada (dividida por su percentil 90), para comparar solo la etapa.
"""
from __future__ import annotations

import cv2
import numpy as np

from preproc import busbar_rows

H = W = 300


def normalizar(img: np.ndarray, mask: np.ndarray):
    f = img.astype(np.float32)
    ref = np.percentile(f[mask], 90) + 1e-6
    n = f / ref
    relleno = float(np.median(n[mask]))
    n_rel = n.copy(); n_rel[~mask] = relleno       # fuera de la celda: valor típico (evita bordes falsos)
    return n_rel, relleno


# ------------------------------------------------------------------ B · cierre morfológico (línea base)
def quitar_cierre(n: np.ndarray, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rows, _ = busbar_rows(img, mask)
    band = cv2.dilate(rows.astype(np.uint8)[:, None].repeat(W, 1), np.ones((9, 1), np.uint8)).astype(bool)
    closed = cv2.morphologyEx(n, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 27)))
    nb = n.copy(); nb[band] = closed[band]
    return cv2.morphologyEx(nb, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))   # dedos


# ------------------------------------------------------------------ A · filtro notch en Fourier
def _picos_eje(perfil_log: np.ndarray, centro: int, k_min: int, umbral: float) -> list[int]:
    """Frecuencias (relativas al centro) donde el log-espectro sobresale `umbral` sobre su mediana local."""
    base = np.array([np.median(perfil_log[max(0, i - 6):i + 7]) for i in range(len(perfil_log))])
    out = []
    for i in range(1, len(perfil_log) - 1):
        k = i - centro
        d = perfil_log[i] - base[i]
        if abs(k) >= k_min and d > umbral and perfil_log[i] >= perfil_log[i - 1] and perfil_log[i] >= perfil_log[i + 1]:
            out.append(k)
    return out


def mascara_notch(f: np.ndarray, sigma_eje: float = 1.2, sigma_ancho: float = 1.5, umbral: float = 0.35,
                  k_min_busbar: int = 2, k_min_dedos: int = 20):
    """Construye H(u,v) con notches gaussianos sobre los picos de ambos ejes del espectro de f.

    Eje vertical (u = 0): armónicos de los busbars (bandas horizontales cada ~100 px -> v = 3, 6, 9, ...).
    Eje horizontal (v = 0): solo frecuencias altas (|u| >= 20), que son los dedos; las bajas son iluminación.
    """
    F = np.fft.fftshift(np.fft.fft2(f - f.mean()))
    A = np.log1p(np.abs(F)); c = H // 2
    perfil_v = A[:, c - 1:c + 2].mean(1)
    perfil_h = A[c - 1:c + 2, :].mean(0)
    kv = _picos_eje(perfil_v, c, k_min_busbar, umbral)
    kh = _picos_eje(perfil_h, c, k_min_dedos, umbral)
    v, u = np.mgrid[-c:H - c, -c:W - c].astype(np.float32)
    Hn = np.ones((H, W), np.float32)
    for k in kv:
        Hn *= 1 - np.exp(-((v - k) ** 2 / (2 * sigma_eje ** 2) + u ** 2 / (2 * sigma_ancho ** 2)))
    for k in kh:
        Hn *= 1 - np.exp(-((u - k) ** 2 / (2 * sigma_eje ** 2) + v ** 2 / (2 * sigma_ancho ** 2)))
    return F, Hn, kv, kh


def quitar_notch(n: np.ndarray, **kw) -> np.ndarray:
    F, Hn, _, _ = mascara_notch(n, **kw)
    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * Hn))) + n.mean()
    return g.astype(np.float32)


# ------------------------------------------------------------------ métricas de la comparación
def metricas(n: np.ndarray, salida: np.ndarray, img: np.ndarray, mask: np.ndarray, relleno: float) -> dict:
    """Tres preguntas: ¿quitó el busbar?, ¿tocó lo que no debía?, ¿conserva las zonas oscuras (defectos)?"""
    rows, peaks = busbar_rows(img, mask)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    prof_in = np.array([n[r, inner[r]].mean() if inner[r].sum() > 50 else np.nan for r in range(H)])
    prof_out = np.array([salida[r, inner[r]].mean() if inner[r].sum() > 50 else np.nan for r in range(H)])

    def contraste(p):  # profundidad media de los valles de busbar respecto a sus vecinos (±12 px)
        vals = []
        for r in peaks:
            vec = np.r_[p[max(0, r - 14):max(0, r - 8)], p[r + 9:r + 15]]
            if np.isfinite(vec).all() and np.isfinite(p[r]) and len(vec):
                vals.append(max(0.0, (vec.mean() - p[r]) / (vec.mean() + 1e-6)))
        return float(np.mean(vals)) if vals else np.nan

    fuera_busbar = inner & ~cv2.dilate(rows.astype(np.uint8)[:, None].repeat(W, 1), np.ones((15, 1), np.uint8)).astype(bool)
    suave = cv2.GaussianBlur(salida, (0, 0), 4)
    deficit = np.clip(1.0 - suave / relleno, 0, 1)
    return {"contraste_busbar_antes": contraste(prof_in), "contraste_busbar_despues": contraste(prof_out),
            "cambio_fuera_busbar": float(np.abs(salida - n)[fuera_busbar].mean()),
            "area_oscura_15": float((deficit[inner] > 0.15).mean())}
