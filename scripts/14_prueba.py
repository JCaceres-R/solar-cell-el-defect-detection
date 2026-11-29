"""Semana 4 · Medición ÚNICA del sistema congelado en el conjunto de PRUEBA, análisis de errores y resumen por panel.
Figuras t1-t6.

Uso:   TEST=1 python scripts/11_tensores_cnn.py     (una vez: agrega la prueba a data/interim/, ~6 min)
       python scripts/14_prueba.py                   (~2 min; la primera vez calcula los mapas de las 2.624 celdas)

Regla fijada ANTES de abrir la prueba (Avance 3, etiqueta `sistema-congelado`; nada de lo que salga aquí cambia el sistema):
  · Sistema: cierre B + dedos 1×3 + mapas de src/mapas.py + CNN v2, pesos modelos/cnn_v2/cnn_B-dedos_s{0..4}.pt (src/sistema.py)
  · Predicción: media de las 5 semillas, cada una con la imagen y sus dos volteos (como scripts/12_cnn.py)
  · Veredicto: defectuosa si la predicción media >= 0,5. Etiqueta real: defectuosa si la probabilidad de ELPV >= 0,5
  · Métricas (tabla 4 de la propuesta): AUC con IC95 bootstrap (2.000 remuestreos por clase), F1 de defectuosa,
    exactitud balanceada y matriz de confusión; todas, mono y poly
  · Comparación: la línea base del Avance 1 (logística sobre características, entrenada solo en train), con y sin el
    brillo crudo, en las mismas 402 celdas
  · Control: antes de medir, la misma inferencia en validación tiene que reproducir el AUC de la semana 3

Análisis de errores (apoyo, no cambia nada): cada error se asigna a la primera etapa que lo explica.
  1. etiqueta dudosa   ELPV le da 33 % o 67 %: ni los expertos estaban seguros
  2. busbars           la celda viene de un panel con rejilla y la detección no encontró busbars
  3. mapas             falso negativo sin nada marcado en los mapas / falso positivo con algo marcado en una celda sana
  4. CNN               los mapas marcan algo y la red dice funcional, o no marcan nada y la red dice defectuosa
  "Marcado" = largo de grietas o área apagada por encima del percentil 95 de las celdas sanas (0 %) de ENTRENAMIENTO
  del mismo tipo, con el pipeline congelado.

Salidas: reports/metricas/semana4_prueba.json, reports/metricas/semana4_pred_prueba.csv, figuras t1-t6,
         modelos/cnn_v2/normalizacion_B-dedos.json (media y sd de entrenamiento, para la demo)
"""
import glob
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
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sistema as S
from datos import cargar_imagenes
from estilo import COL_CLASE4, COL_TIPO, GRIS, NOMBRE_CLASE4, NOMBRE_TIPO, TINTA, TINTA2, aplicar_estilo, guardar

aplicar_estilo()
FIG, MET, INT = (os.path.join(RAIZ, *p) for p in (("reports", "figures"), ("reports", "metricas"), ("data", "interim")))
COL_CNN, COL_LB = "#e05a7a", "#8b8a85"
t0 = time.time()

# ---------------------------------------------------------------- 1. entrada de la CNN y normalización de entrenamiento
F = pd.read_csv(os.path.join(INT, "cnn_indices.csv"))
assert "test" in set(F.split), "falta la prueba: correr antes  TEST=1 python scripts/11_tensores_cnn.py"
X = np.load(os.path.join(INT, f"X_{S.VARIANTE}.npy"))
tr, va, te = (np.where(F.split.values == s)[0] for s in ("train", "val", "test"))
Xtr = X[tr].astype(np.float32) / 255.0
json.dump({"variante": S.VARIANTE, "media": Xtr.mean((0, 2, 3)).tolist(), "sd": (Xtr.std((0, 2, 3)) + 1e-6).tolist(),
           "nota": "media y sd por canal de las celdas de entrenamiento, como en scripts/12_cnn.py"},
          open(S.NORMALIZACION, "w"), indent=1)
del Xtr
ens = S.Ensamble()

# ---------------------------------------------------------------- 2. control en validación
pv, _ = ens.predecir(X[va])
vm = [pd.read_csv(f).set_index("idx").loc[F.idx.values[va], "pred"].values
      for f in sorted(glob.glob(os.path.join(MET, "cnn", f"{S.VARIANTE}_s[0-9]_pred.csv")))]
vm = np.mean(vm, 0); yv = F.prob.values[va] >= .5
control = {"auc_val_ahora": float(roc_auc_score(yv, pv)), "auc_val_semana3": float(roc_auc_score(yv, vm)),
           "dif_max_prediccion": float(np.abs(pv - vm).max()), "dif_media_prediccion": float(np.abs(pv - vm).mean()),
           "dispositivo": ens.dev}
print("control en validación:", control)
assert abs(control["auc_val_ahora"] - control["auc_val_semana3"]) < .01, "la inferencia no reproduce la semana 3"

# ---------------------------------------------------------------- 3. la medición única en prueba
t1 = time.time(); pt, P5 = ens.predecir(X[te]); ms_cnn = 1000 * (time.time() - t1) / len(te)
D = F.iloc[te][["idx", "tipo", "panel_cod", "prob", "clase4"]].reset_index(drop=True)
D["y"] = (D.prob >= .5).astype(int); D["pred"] = pt; D["veredicto"] = (pt >= S.UMBRAL).astype(int)
for k in range(5):
    D[f"pred_s{k}"] = P5[:, k]

# línea base del Avance 1, entrenada solo en train (igual que scripts/02_evaluar_caracteristicas.py)
FT = pd.read_csv(os.path.join(INT, "features.csv")).set_index("idx")
FEAT = ["area_oscura_15", "area_oscura_30", "area_oscura_50", "deficit_medio", "deficit_p99",
        "long_grietas", "grieta_max", "cresta_media", "std_norm", "brillo_ref"]


def lb(feats):
    def Xf(q):
        x = q[feats + ["n_busbars"]].copy(); x["poly"] = (q.tipo == "poly").astype(int); return x
    q = FT[FT.split == "train"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xf(q), q.defectuosa)
    return clf.predict_proba(Xf(FT.loc[D.idx]))[:, 1]


D["linea_base"] = lb(FEAT); D["linea_base_sin_brillo"] = lb([f for f in FEAT if f != "brillo_ref"])

GRUPOS = {"todas": np.ones(len(D), bool), "mono": (D.tipo == "mono").values, "poly": (D.tipo == "poly").values}
y = D.y.values.astype(bool)
rng = np.random.default_rng(0)


def boot(s, reps=2000):
    k_pos, k_neg = np.where(y & s)[0], np.where(~y & s)[0]
    return [np.concatenate([rng.choice(k_pos, len(k_pos)), rng.choice(k_neg, len(k_neg))]) for _ in range(reps)]


BOOT = {g: boot(s) for g, s in GRUPOS.items()}


def metricas(p, s, umbral=.5, g=None):
    yh = p[s] >= umbral; r = {"n": int(s.sum()), "defectuosas": int(y[s].sum()), "auc": float(roc_auc_score(y[s], p[s])),
                              "f1_defectuosa": float(f1_score(y[s], yh)), "exactitud_balanceada": float(balanced_accuracy_score(y[s], yh)),
                              "exactitud": float((yh == y[s]).mean()), "cm_2clases": confusion_matrix(y[s], yh, labels=[0, 1]).tolist()}
    if g is not None:
        a = [roc_auc_score(y[k], p[k]) for k in BOOT[g]]
        r["auc_ic95"] = [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return r


def dif(a, b, g):
    d = [roc_auc_score(y[k], a[k]) - roc_auc_score(y[k], b[k]) for k in BOOT[g]]; s = GRUPOS[g]
    return {"dif": float(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s])),
            "ic95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


val3 = json.load(open(os.path.join(MET, "semana3_cnn.json"), encoding="utf-8"))["sistema_congelado"]
res = {"regla": "B-dedos, media de 5 semillas con volteos, umbral 0,5 (fijado en el Avance 3)", "control_validacion": control,
       "n": {"train": len(tr), "val": len(va), "test": len(te)},
       "sistema": {g: metricas(pt, s, g=g) for g, s in GRUPOS.items()},
       "sistema_por_semilla": {g: [float(roc_auc_score(y[s], P5[s, k])) for k in range(5)] for g, s in GRUPOS.items()},
       "linea_base": {g: metricas(D.linea_base.values, s, g=g) for g, s in GRUPOS.items()},
       "linea_base_sin_brillo": {g: metricas(D.linea_base_sin_brillo.values, s) for g, s in GRUPOS.items()},
       "validacion_semana3": {g: val3[g] for g in GRUPOS},
       "dif_sistema_menos_linea_base": {g: dif(pt, D.linea_base.values, g) for g in GRUPOS},
       "ms_por_celda_cnn_5_semillas": ms_cnn}

# los cuatro niveles de etiqueta: qué fracción marca la red en cada uno
res["por_nivel"] = {t: {NOMBRE_CLASE4[c]: {"n": int(((D.clase4 == c) & s).sum()),
                                           "marcadas_defectuosas": float(D.veredicto[(D.clase4 == c) & s].mean()),
                                           "prediccion_media": float(D.pred[(D.clase4 == c) & s].mean())}
                        for c in range(4) if ((D.clase4 == c) & s).any()} for t, s in GRUPOS.items()}
print(json.dumps({g: {k: round(v, 4) if isinstance(v, float) else v for k, v in res["sistema"][g].items()} for g in GRUPOS}, ensure_ascii=False))

# ---------------------------------------------------------------- 4. mapas de todas las celdas con el pipeline congelado
part = pd.read_csv(os.path.join(RAIZ, "data", "particion.csv"))
ims = cargar_imagenes(); T = S.plantillas(ims, part.tipo.values, part.split.values)
CACHE = os.path.join(INT, "semana4_mapas_por_celda.csv")


def medir(i):
    e = S.etapas(ims[i], part.tipo[i], T)
    return {"idx": int(i), "n_busbars": len(e["bb"]), "largo_grietas": e["largo_grietas"], "area_apagada": e["area_apagada"],
            **{f"ms_{k}": v for k, v in e["ms"].items()}}


if os.path.exists(CACHE):
    MP = pd.read_csv(CACHE)
else:
    MP = pd.DataFrame(Parallel(n_jobs=-1)(delayed(medir)(i) for i in range(len(part))))
    MP.to_csv(CACHE, index=False)
MP = MP.merge(part[["idx", "split", "tipo", "panel_cod", "clase4"]], on="idx")
# referencia: percentil 95 de las celdas sanas de entrenamiento, por tipo
ref = {t: {c: float(MP[(MP.split == "train") & (MP.tipo == t) & (MP.clase4 == 0)][c].quantile(.95))
           for c in ("largo_grietas", "area_apagada")} for t in ("mono", "poly")}
D = D.merge(MP[["idx", "n_busbars", "largo_grietas", "area_apagada"]], on="idx")
D["mapa_grieta"] = [r.largo_grietas > ref[r.tipo]["largo_grietas"] for r in D.itertuples()]
D["mapa_apagada"] = [r.area_apagada > ref[r.tipo]["area_apagada"] for r in D.itertuples()]
D["mapa_marca"] = D.mapa_grieta | D.mapa_apagada
con_rejilla = MP.groupby("panel_cod").n_busbars.apply(lambda s: (s > 0).mean())
D["panel_con_rejilla"] = D.panel_cod.map(con_rejilla) >= .5

D["error"] = np.select([(D.y == 0) & (D.veredicto == 1), (D.y == 1) & (D.veredicto == 0)], ["FP", "FN"], "")


def etapa(r):
    if not r.error:
        return ""
    if r.clase4 in (1, 2):
        return "etiqueta dudosa"
    if r.panel_con_rejilla and r.n_busbars == 0:
        return "busbars"
    if (r.error == "FN" and not r.mapa_marca) or (r.error == "FP" and r.mapa_marca):
        return "mapas"
    return "CNN"


D["etapa"] = [etapa(r) for r in D.itertuples()]
ETAPAS = ["etiqueta dudosa", "busbars", "mapas", "CNN"]
res["errores"] = {"referencia_p95_sanas_train": ref,
                  "por_etapa": {t: {e: {k: int(((D.error == e) & (D.etapa == et) & s).sum()) for k, et in zip(ETAPAS, ETAPAS)}
                                    for e in ("FP", "FN")} for t, s in [("todas", GRUPOS["todas"]), ("mono", D.tipo.eq("mono").values),
                                                                         ("poly", D.tipo.eq("poly").values)]},
                  "mapa_marca_en_aciertos": {"defectuosas_halladas": float(D.mapa_marca[(D.y == 1) & (D.veredicto == 1)].mean()),
                                             "funcionales_bien": float(D.mapa_marca[(D.y == 0) & (D.veredicto == 0)].mean())}}
# los errores sin las etiquetas dudosas: cuánto cambia la medición si solo se cuentan las celdas con 0 % y 100 %
seg = (D.clase4.isin([0, 3])).values
res["solo_etiquetas_seguras"] = {g: {"n": int((s & seg).sum()), "auc": float(roc_auc_score(y[s & seg], pt[s & seg])),
                                     "exactitud_balanceada": float(balanced_accuracy_score(y[s & seg], pt[s & seg] >= .5)),
                                     "f1_defectuosa": float(f1_score(y[s & seg], pt[s & seg] >= .5))} for g, s in GRUPOS.items()}

# resumen por panel: lo que vería un técnico que revisa un módulo
pan = []
for p_, q in D.groupby("panel_cod"):
    pan.append({"panel": p_, "tipo": q.tipo.iloc[0], "n": len(q), "defectuosas_reales": int(q.y.sum()),
                "marcadas": int(q.veredicto.sum()), "aciertos": int((q.y == q.veredicto).sum()),
                "FP": int((q.error == "FP").sum()), "FN": int((q.error == "FN").sum()),
                "auc": float(roc_auc_score(q.y, q.pred)) if q.y.nunique() == 2 else None,
                "con_rejilla": bool(q.panel_con_rejilla.iloc[0]), "busbars_detectados": float((q.n_busbars > 0).mean())})
res["por_panel"] = pan
ms_etapas = {k[3:]: float(MP[k].mean()) for k in MP.columns if k.startswith("ms_")}
res["ms_por_celda_etapas_cpu"] = ms_etapas
D.drop(columns=[c for c in D.columns if c.startswith("pred_s")]).to_csv(os.path.join(MET, "semana4_pred_prueba.csv"), index=False)
json.dump(res, open(os.path.join(MET, "semana4_prueba.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({"errores": res["errores"]["por_etapa"]["todas"], "panel": [(p["panel"], p["defectuosas_reales"], p["marcadas"], p["auc"]) for p in pan]}, ensure_ascii=False))

# ---------------------------------------------------------------- 5. figuras
NOMBRE_G = {"todas": "todas", "mono": NOMBRE_TIPO["mono"], "poly": NOMBRE_TIPO["poly"]}
CMAP = {"todas": "Purples", "mono": "Blues", "poly": "Oranges"}

# t1: matrices de confusión en prueba
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
for ax, g in zip(axs, GRUPOS):
    r = res["sistema"][g]; cm = np.array(r["cm_2clases"])
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap=CMAP[g], vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            fr = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]}\n{fr:.0%}", ha="center", va="center", fontsize=10, color="white" if fr > .55 else "black")
    ax.set_xticks([0, 1], ["funcional", "defectuosa"]); ax.set_yticks([0, 1], ["funcional", "defectuosa"])
    ax.set_xlabel("veredicto del sistema"); ax.set_ylabel("etiqueta ELPV" if g == "todas" else "")
    ax.set_title(f"{NOMBRE_G[g]} · {r['n']} celdas\nAUC {r['auc']:.3f} · F1 {r['f1_defectuosa']:.2f} · exact. bal. {r['exactitud_balanceada']:.0%}",
                 loc="left", fontsize=8.8)
    for s_ in ax.spines.values(): s_.set_visible(False)
fig.subplots_adjust(wspace=.5)
guardar(fig, os.path.join(FIG, "t1_confusion_prueba.png"))

# t2: ROC en prueba frente a validación y a la línea base
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.8))
for ax, g in zip(axs, GRUPOS):
    s = GRUPOS[g]
    fp, tp_, _ = roc_curve(y[s], pt[s]); ax.plot(fp, tp_, color=COL_CNN, lw=2, label=f"sistema · prueba {res['sistema'][g]['auc']:.3f}")
    sv = slice(None) if g == "todas" else (F.tipo.values[va] == g)
    fp, tp_, _ = roc_curve(yv[sv], pv[sv]); ax.plot(fp, tp_, color=COL_CNN, lw=1.2, ls="--", alpha=.7,
                                                     label=f"sistema · validación {roc_auc_score(yv[sv], pv[sv]):.3f}")
    fp, tp_, _ = roc_curve(y[s], D.linea_base.values[s]); ax.plot(fp, tp_, color=COL_LB, lw=1.6,
                                                                  label=f"línea base · prueba {res['linea_base'][g]['auc']:.3f}")
    ax.plot([0, 1], [0, 1], color=GRIS, lw=.8, ls=":"); ax.set_aspect("equal")
    ax.set_xlabel("funcionales marcadas (FPR)"); ax.set_ylabel("defectuosas halladas (TPR)" if g == "todas" else "")
    ax.legend(frameon=False, fontsize=7.3, loc="lower right"); ax.set_title(NOMBRE_G[g], loc="left")
guardar(fig, os.path.join(FIG, "t2_roc_prueba.png"))

# t3: la predicción según los cuatro niveles de etiqueta de ELPV
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, t in zip(axs, ("mono", "poly")):
    for c in range(4):
        q = D[(D.tipo == t) & (D.clase4 == c)]
        if not len(q):
            continue
        xx = c + np.random.default_rng(c).uniform(-.28, .28, len(q))
        ax.scatter(xx, q.pred, s=11, color=COL_CLASE4[c], edgecolor=TINTA2 if c == 0 else "none", lw=.3, alpha=.85)
        ax.text(c, 1.06, f"{q.veredicto.mean():.0%}\nmarcadas", ha="center", fontsize=7.5, color=TINTA2)
    ax.axhline(S.UMBRAL, color=TINTA, lw=.9, ls="--"); ax.axvline(1.5, color=GRIS, lw=.8)
    ax.set_xticks(range(4), [f"{n}\n({(D.tipo.eq(t) & D.clase4.eq(c)).sum()})" for c, n in enumerate(NOMBRE_CLASE4)])
    ax.set_xlabel("probabilidad de defecto según ELPV (celdas)"); ax.set_ylim(-.03, 1.18)
    ax.set_title(f"{NOMBRE_TIPO[t]} · prueba", loc="left", color=COL_TIPO[t])
axs[0].set_ylabel("predicción del sistema (umbral 0,5)")
guardar(fig, os.path.join(FIG, "t3_niveles_prueba.png"))

# t4: resumen por panel
PP = pd.DataFrame(pan)
fig, ax = plt.subplots(figsize=(9, 3.4)); xx = np.arange(len(PP))
ax.bar(xx - .2, PP.defectuosas_reales / PP.n * 100, .38, color=GRIS, label="defectuosas según ELPV")
ax.bar(xx + .2, PP.marcadas / PP.n * 100, .38, color=[COL_TIPO[t] for t in PP.tipo], label="marcadas por el sistema")
for k, r in PP.iterrows():
    ax.text(k, max(r.defectuosas_reales, r.marcadas) / r.n * 100 + 3, f"AUC {r.auc:.2f}\nFP {r.FP} · FN {r.FN}", ha="center", fontsize=7.3, color=TINTA2)
ax.set_xticks(xx, [f"{r.panel}\n{r.tipo} · {r.n}" + ("" if r.con_rejilla else "\nsin rejilla") for r in PP.itertuples()])
ax.set_ylabel("% de las celdas del panel"); ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_title("Los 7 paneles de prueba: cuántas celdas marca el sistema frente a ELPV", loc="left")
guardar(fig, os.path.join(FIG, "t4_paneles_prueba.png"))

# t5: los errores más seguros de cada tipo, con sus mapas
EJ = []
for t in ("mono", "poly"):
    q = D[D.tipo == t]
    EJ += [(r.idx, "FN") for r in q[q.error == "FN"].nsmallest(2, "pred").itertuples()]
    EJ += [(r.idx, "FP") for r in q[q.error == "FP"].nlargest(2, "pred").itertuples()]
fig, axs = plt.subplots(3, len(EJ), figsize=(2.05 * len(EJ), 7.4))
for j, (i, err) in enumerate(EJ):
    e = S.etapas(ims[i], part.tipo[i], T); r = D[D.idx == i].iloc[0]
    axs[0, j].imshow(ims[i], cmap="gray")
    axs[0, j].set_title(f"#{i} · {r.tipo} · {'falso neg.' if err == 'FN' else 'falso pos.'}\nELPV {r.prob * 100:.0f} % · sistema {r.pred:.2f}\n"
                        f"etapa: {r.etapa}", loc="left", fontsize=7.6, color=COL_TIPO[r.tipo])
    axs[1, j].imshow(e["Ic"], cmap="gray", vmin=0, vmax=1.2)
    axs[1, j].imshow(np.ma.masked_less_equal(e["D"], .05), cmap="magma_r", vmin=0, vmax=.8, alpha=.7)
    axs[1, j].contour(e["apagada"], [.5], colors="#00a3ff", linewidths=1)
    axs[1, j].set_title(f"apagada {e['area_apagada'] * 100:.1f} %", loc="left", fontsize=7.6)
    axs[2, j].imshow(e["R"], cmap="magma", vmin=0, vmax=np.percentile(e["R"][e["interior"]], 99.8))
    axs[2, j].contour(e["grietas"], [.5], colors="#12d6b0", linewidths=.9)
    axs[2, j].set_title(f"grietas {e['largo_grietas']:.0f} px", loc="left", fontsize=7.6)
    for a in axs[:, j]: a.set_xticks([]); a.set_yticks([])
axs[0, 0].set_ylabel("celda cruda", fontsize=8.5); axs[1, 0].set_ylabel("Ic + déficit\nazul: zona apagada", fontsize=8.5)
axs[2, 0].set_ylabel("crestas (Sato)\nverde: grieta", fontsize=8.5)
fig.subplots_adjust(wspace=.05, hspace=.3)
guardar(fig, os.path.join(FIG, "t5_errores_prueba.png"))

# t6: en qué etapa se explica cada error
fig, axs = plt.subplots(1, 2, figsize=(10, 2.9), sharex=True)
COL_ETAPA = {"etiqueta dudosa": "#cfc9f3", "busbars": "#b97a00", "mapas": "#00846f", "CNN": "#e05a7a"}
for ax, t in zip(axs, ("mono", "poly")):
    E = res["errores"]["por_etapa"][t]
    for k, e in enumerate(("FN", "FP")):
        x0 = 0
        for et in ETAPAS:
            v = E[e][et]
            ax.barh(k, v, left=x0, color=COL_ETAPA[et], edgecolor="white", label=et if (t == "mono" and k == 0) else None)
            if v: ax.text(x0 + v / 2, k, str(v), ha="center", va="center", fontsize=8.5)
            x0 += v
    ax.set_yticks([0, 1], ["falsos neg.", "falsos pos."]); ax.invert_yaxis()
    ax.set_title(f"{NOMBRE_TIPO[t]} · errores en prueba", loc="left", color=COL_TIPO[t]); ax.set_xlabel("celdas")
fig.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.2), fontsize=8)
guardar(fig, os.path.join(FIG, "t6_errores_por_etapa.png"))
print(f"listo en {time.time() - t0:.0f} s")
