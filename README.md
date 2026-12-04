# solar-cell-el-defect-detection

**Detección de celdas solares defectuosas en imágenes de electroluminiscencia (EL)**

Proyecto final · Procesamiento Digital de Imágenes · 2026-2

**Equipo:** Johan Sebastián Cáceres Rodríguez · Hosman Javier Nieto Cruz · Joel Eduardo Reyes Barrios

## Reglas del curso

Todo lo que pide el docente (propuesta, aprobación, desarrollo y validación, entrega final y sustentación) está en **[`docs/00_reglas_entrega.md`](docs/00_reglas_entrega.md)**, con un checklist.

## Qué hace

Recibe la imagen de **electroluminiscencia (EL)** de una celda solar, una especie de "radiografía" del panel donde las grietas y las zonas desconectadas se ven oscuras. Con eso:

1. limpia y normaliza la imagen: corrige el brillo, quita los busbars y los dedos;
2. realza los defectos (grietas y zonas apagadas) y genera un **mapa de defectos**;
3. una CNN pequeña, el único bloque de red del sistema, clasifica la celda como **FUNCIONAL o DEFECTUOSA**.

El procesamiento de imagen hace el trabajo pesado; la red es la última etapa. Datos: el dataset público **ELPV** (2.624 celdas de 44 paneles).

**Resultado final** (medición única en prueba: 402 celdas de 7 paneles nunca vistos, [`entregas/avance_4/`](entregas/avance_4/)):

| | AUC (IC95) | F1 defectuosa | Exactitud balanceada |
|---|---|---|---|
| todas | **0,844** (0,80 – 0,88) | 0,695 | 76,8 % |
| mono | **0,958** (0,93 – 0,98) | 0,870 | 88,8 % |
| poly | **0,740** (0,66 – 0,81) | 0,573 | 68,4 % |
| línea base (logística), todas | 0,804 | 0,625 | 71,5 % |

El preprocesamiento (mapas de déficit y crestas) le aporta +0,115 de AUC a la CNN frente a la celda cruda. Informe final: [`entregas/final/informe.pdf`](entregas/final/informe.pdf).

## Estado

| Fase | Estado |
|---|---|
| Propuesta para el docente (6 días) | ✅ aprobada: [`docs/propuesta/propuesta.pdf`](docs/propuesta/propuesta.pdf) + presentación |
| F0 · Repositorio, entorno, dataset | ✅ |
| F1 · EDA y partición train/val/test por panel | ✅ congelada en `data/particion.csv` |
| F2 · Preprocesamiento (máscara, normalización, busbars, dedos) | ✅ cierre morfológico (B) para los busbars y cierre 1×3 para los dedos, elegidos por el AUC de la CNN (semana 3, [`entregas/avance_3/`](entregas/avance_3/)) |
| F3 · Mapa de defectos + características | ✅ zonas apagadas (déficit) y grietas (Sato σ 1-2), `src/mapas.py`; línea base (logística) en validación: AUC 0,78 |
| F4 · CNN | ✅ red v2, 6 variantes × 5 semillas entrenadas en una VM ([`docs/ENTRENAR_CNN_EN_VM.md`](docs/ENTRENAR_CNN_EN_VM.md)); **sistema congelado**: AUC 0,859 en validación, pesos en `modelos/cnn_v2/` |
| F5 · Evaluación en test, errores, informe, demo | ✅ medición única en prueba (`scripts/14_prueba.py`), análisis de errores, demo (`scripts/15_demo.py`), informe y presentación finales ([`entregas/final/`](entregas/final/)) |

- Propuesta aprobada: [`Informe_Propuesta_Celdas_EL.pdf`](Informe_Propuesta_Celdas_EL.pdf).
- Plan por semanas y formato de los avances: [`docs/plan_semanal.md`](docs/plan_semanal.md) · hoja de ruta visual: [`docs/Hoja_de_ruta_Celdas_EL.pdf`](docs/Hoja_de_ruta_Celdas_EL.pdf).
- Avances entregados: [`entregas/`](entregas/) (informe y presentación de cada semana) · **entrega final:** [`entregas/final/`](entregas/final/).

## Estructura

```
├── data/
│   ├── metadatos.csv          una fila por celda: etiquetas, tipo, panel reconstruido, grupo, brillo
│   ├── particion.csv          ★ partición congelada (train / val / test)
│   ├── particion_resumen.csv  conteos por parte
│   ├── particion_info.json    semilla y verificación de fuga
│   └── interim/               (no versionado) características y tensores que generan los scripts
├── docs/
│   ├── 00_reglas_entrega.md   ★ reglas del docente (propuesta, aprobación, validación, entrega) y cómo las cumplimos
│   ├── 01_dataset.md          ficha del dataset: origen, licencia, etiquetas, paneles, calidad, diccionario
│   ├── 02_eda.md              hallazgos del EDA → decisiones
│   ├── 03_particion.md        método de partición, resultado y verificación de fuga
│   ├── 04_comparacion_preprocesamiento.md  notch en Fourier (lab 9) vs. cierre morfológico (lab 10), primera comparación
│   ├── plan_semanal.md        plan de 5 semanas y formato de los avances
│   ├── hoja_de_ruta/          fuente HTML de la hoja de ruta (→ Hoja_de_ruta_Celdas_EL.pdf)
│   ├── propuesta/             propuesta de una página y diapositivas (LaTeX/Beamer + PDF)
│   └── enunciado/             fotos de las diapositivas del docente
├── entregas/
│   ├── comun/                 logos y portada compartidos
│   ├── avance_N/              informe.tex/.pdf (XeLaTeX) y presentacion.tex/.pdf (Beamer) de cada semana
│   └── final/                 informe final (reúne los 4 avances) y presentación de la sustentación
├── notebooks/
│   └── 01_EDA.ipynb           análisis exploratorio completo (ejecutado, con salidas)
├── reports/
│   ├── figures/               e* EDA · p* partición · f* pipeline · n* máscara · b* busbars · m* mapas · c* CNN · t* prueba
│   ├── metricas/              JSON con métricas (semanaN_*.json), predicciones de prueba y cnn/ (una por corrida)
│   ├── demo/                  láminas de la demo (respaldo para la sustentación)
│   └── vm_cnn/                registro de la corrida de la CNN en la VM
├── modelos/cnn_v2/            pesos del sistema congelado (B y B + dedos, 5 semillas) y normalización de entrenamiento
├── scripts/                   se corren en orden desde la raíz del repo
│   ├── 00_crear_particion.py      metadatos + partición + figuras p*
│   ├── 01_preprocesar_todo.py     pipeline sobre todas las celdas → data/interim/
│   ├── 02_evaluar_caracteristicas.py  AUC por característica + logística (train → val)
│   ├── 03_figuras_pipeline.py     figura paso a paso + errores en val
│   ├── 04_entrenar_cnn.py         CNN (en máquina con GPU / Colab)
│   ├── 05_comparar_busbars.py     primera comparación notch vs. cierre (usa src/busbars_v1.py)
│   ├── 05_medir_mascara_normalizacion.py  semana 1: máscara v1, normalización y atajo de exposición (figuras n*)
│   ├── 06 … 09                    semana 2: anatomía de la celda, busbars (notch y cierre), página web, dedos (figuras b*)
│   ├── 10_mapas.py                semana 3: mapas de grietas y zonas apagadas (figuras m*)
│   ├── 11_tensores_cnn.py         entrada de la CNN por variante → data/interim/
│   ├── 12_cnn.py                  CNN v2, una variante y una semilla (o `todas`)
│   ├── 13_comparar_cnn.py         regla de decisión (criterio 3), figuras c* y semana3_cnn.json
│   ├── 14_prueba.py               semana 4: medición única en prueba, errores y paneles (figuras t*)
│   ├── 15_demo.py                 aplicación: celda + tipo → veredicto, etapas y mapas
│   └── vm/run_cnn_vm.sh           corrida completa de la semana 3 en la VM Linux (solo CPU)
├── src/
│   ├── datos.py               carga, metadatos, reconstrucción de paneles, gemelos
│   ├── particion.py           partición por grupos, similitud entre celdas/paneles, fuga
│   ├── preproc.py             pipeline de preprocesamiento (línea base)
│   ├── busbars.py             detección v2 de busbars, notch y cierre
│   ├── busbars_v1.py          primera versión de las dos alternativas (solo para 05_comparar_busbars.py)
│   ├── mapas.py               mapas de la semana 3 y entrada de la CNN
│   ├── sistema.py             el sistema congelado de punta a punta (lo usan 14 y 15)
│   └── estilo.py              colores y estilo común de figuras
├── requirements.txt           dependencias (versiones exactas probadas)
├── requirements-cnn.txt       + torch/torchvision para la fase 4
└── requirements-vm.txt        entorno de la VM Linux (Python 3.10, solo CPU)
```

## Cómo reproducir

Requiere Python 3.13 o 3.14 (probado con 3.13.14 y 3.14.7).

```bash
git clone https://github.com/JCaceres-R/solar-cell-el-defect-detection.git && cd solar-cell-el-defect-detection
python -m venv .venv
# Windows: .venv\Scripts\activate     ·     Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt        # instala también el dataset (~93 MB)

python scripts/00_crear_particion.py   # ~4 min · debe reproducir data/particion.csv sin cambios (git diff vacío)
python -m nbconvert --to notebook --execute --inplace notebooks/01_EDA.ipynb   # ~3 min
python scripts/01_preprocesar_todo.py  # ~3-5 min · LIMITE=40 para una prueba rápida
python scripts/02_evaluar_caracteristicas.py
python scripts/03_figuras_pipeline.py
python scripts/05_medir_mascara_normalizacion.py   # ~1 min · solo train y val
```

Semana 3: `python scripts/10_mapas.py` (~4 min). Las 30 corridas de la CNN (unas 37 h en CPU) se corren con
`bash scripts/vm/run_cnn_vm.sh` en Linux; la guía está en [`docs/ENTRENAR_CNN_EN_VM.md`](docs/ENTRENAR_CNN_EN_VM.md). Con sus
resultados, `python scripts/13_comparar_cnn.py` repite la decisión.

Semana 4 (necesita `torch`, ver abajo; los pesos ya están en `modelos/cnn_v2/`, no hay que reentrenar):

```bash
TEST=1 python scripts/11_tensores_cnn.py   # ~6 min · agrega la prueba a data/interim/
python scripts/14_prueba.py               # ~3 min la primera vez · semana4_prueba.json y figuras t*
python scripts/15_demo.py                 # demo interactiva con celdas de prueba (espacio: otra celda · q: salir)
python scripts/15_demo.py --celda 2436    # una celda concreta
python scripts/15_demo.py --imagen celda.png --tipo poly   # una imagen propia
python scripts/15_demo.py --lote 12       # láminas de respaldo en reports/demo/
python scripts/16_figuras_presentacion.py # ~1 min · figuras s1-s6 de la sustentación (zoom y paso a paso; sin celdas de prueba)
```

En PowerShell, la primera línea es `$env:TEST="1"; python scripts/11_tensores_cnn.py`. Los documentos se compilan desde su carpeta con
`latexmk -xelatex informe.tex` y `latexmk -pdf presentacion.tex`.

Plantilla original de la fase 4, en la máquina con GPU o en Colab:

```bash
pip install -r requirements-cnn.txt    # instalar torch según la CUDA de esa máquina
# probado: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130  (GTX 1650, Windows)
python scripts/01_preprocesar_todo.py  # data/interim/ no se versiona: hay que generarlo allí
python scripts/04_entrenar_cnn.py pre 0
```

## Datos y partición, en una tabla

| | Paneles | Celdas | FUNCIONAL | DEFECTUOSA | % def. |
|---|---|---|---|---|---|
| train | 30 | 1.790 | 1.262 | 528 | 29,5 |
| val | 7 | 432 | 277 | 155 | 35,9 |
| test | 7 | 402 | 264 | 138 | 34,3 |
| **total** | **44** | **2.624** | **1.803** | **821** | **31,3** |

- La partición es **por panel**, con los paneles gemelos juntos. Ningún par de celdas casi idénticas (r > 0,95) queda repartido entre partes; con una partición al azar quedarían 498. Detalle en [`docs/03_particion.md`](docs/03_particion.md).
- **test** se usó una sola vez, en la semana 4, con el sistema ya congelado (`scripts/14_prueba.py`).

## Flujo de trabajo con git

- `main` siempre debe correr. Cada quien trabaja en una rama: `git checkout -b preproc-notch`, y luego hace un pull request (o merge) a `main`.
- Commits pequeños con mensajes que digan qué cambió y por qué ("busbars: notch en Fourier en vez de cierre morfológico").
- **No se versionan:** imágenes del dataset, `data/interim/`, modelos (`*.pt`, `*.onnx`), `.venv/`. Ver `.gitignore`.
- **Sí se versionan:** código, `data/*.csv` (son pequeños y definen la partición), figuras de `reports/` y docs.
- Si un cambio altera `data/particion.csv`, **no se sube**: la partición es fija.

## Licencias y citas

- Imágenes ELPV: **CC BY-NC-SA 4.0** (uso académico, citando). El repo no las redistribuye; se descargan con `pip`.
- Citar: Buerhop-Lutz et al., EU PVSEC 2018, y Deitsch et al., *Solar Energy* 185 (2019) 455–468. Referencias completas en [`docs/01_dataset.md`](docs/01_dataset.md).
