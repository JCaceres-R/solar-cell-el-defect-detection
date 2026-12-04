# 00 · Reglas de entrega del proyecto final

> Transcripción de las diapositivas del docente (fotos en [`docs/enunciado/`](enunciado/)) y **cómo las cumple este repositorio**.
> Si el docente cambia o agrega algo, se actualiza aquí primero.

## Calendario

| Hito | Qué se entrega | Estado |
|---|---|---|
| **Propuesta inicial** | Una propuesta breve por grupo, de **aproximadamente una página**, en **6 días** | Lista: [`docs/propuesta/propuesta.pdf`](propuesta/propuesta.pdf) y presentación |
| **Revisión y aprobación** | El docente la aprueba o pide ajustes. **La aprobación es requisito para continuar con el desarrollo** | Pendiente |
| **Desarrollo y validación** | Con la propuesta aprobada, el grupo desarrolla y valida la aplicación | Pendiente |
| **Entrega final y sustentación** | Demostración, código y datos, informe breve y sustentación | Pendiente |

## 1. Propuesta inicial en 6 días (diapositiva 08)

"Una propuesta breve por grupo, de aproximadamente una página." Debe tener 6 partes:

| # | Parte | Lo que pide | Dónde está en nuestra propuesta |
|---|---|---|---|
| 01 | Problema y utilidad | Situación que atenderán y relación con su contexto | Inspección EL de celdas solares; calidad en electrónica y producción |
| 02 | Objetivo y resultado | Qué medirán, detectarán o clasificarán | Veredicto FUNCIONAL/DEFECTUOSA + mapa de defectos + medidas |
| 03 | Imágenes o video | Origen de los datos y acceso a ellos | Dataset público ELPV, `pip install elpv-dataset` ([`01_dataset.md`](01_dataset.md)) |
| 04 | Métodos de procesamiento | Descripción breve de los métodos del curso que aplicarán y para qué | Tabla etapa → método → tema del curso |
| 05 | Forma de evaluación | Referencia y medida de desempeño que utilizarán | Etiqueta del experto; partición por panel; métricas balanceadas |
| 06 | Alcance y recursos | Qué entregarán y qué necesitan para lograrlo | Entregables, recursos y lo que queda fuera de alcance |

Diapositiva 03: "La propuesta debe precisar **qué detectará o medirá y con qué imágenes lo comprobará**." Los ejemplos que da el docente son de electrónica y producción: inspección de PCB, lectura de instrumentos e inspección de productos. El proyecto encaja como **inspección de productos (celdas fotovoltaicas)**.

## 2. Revisión y aprobación (diapositiva 09)

- **La aprobación del docente es requisito para continuar con el desarrollo del proyecto.**
- **Aspectos de revisión:** pertinencia del problema, acceso a imágenes, métodos propuestos y viabilidad del alcance.
- **Ajustes:** si el docente solicita cambios, el grupo los incorpora y presenta la propuesta para una nueva revisión.

| Aspecto que revisa | Nuestro argumento |
|---|---|
| Pertinencia del problema | Inspección de calidad real en la industria solar; los defectos no se ven a simple vista |
| Acceso a imágenes | Dataset público, ya descargado y analizado (EDA completo en el repo) |
| Métodos propuestos | Todos del curso: procesamiento por píxel, binarias, Fourier, morfología, bordes, descripción; una sola CNN al final |
| Viabilidad del alcance | Las celdas ya vienen recortadas; la partición ya está hecha; hay una línea base que funciona |

## 3. Desarrollo y validación (diapositiva 10)

| Requisito | Lo que pide | Cómo lo cumplimos | Dónde |
|---|---|---|---|
| **Etapas visibles** | Mostrar la imagen original, los resultados intermedios relevantes y la salida final | Figura paso a paso: original → máscara → busbars → normalizada → crestas → mapa de defectos | `scripts/03_figuras_pipeline.py`, `reports/figures/f2_pipeline_pasos.png` |
| **Comparación** | Evaluar dos alternativas en una etapa importante de la solución | **Quitar busbars y dedos: filtro notch en Fourier (lab 9) vs. cierre morfológico (lab 10)** | [`04_comparacion_preprocesamiento.md`](04_comparacion_preprocesamiento.md), `scripts/05_comparar_busbars.py` |
| **Prueba con datos nuevos** | Separar las imágenes de ajuste de las imágenes utilizadas para evaluar | Partición por panel: train para ajustar, val para comparar, test (7 paneles nunca vistos) para evaluar una sola vez | [`03_particion.md`](03_particion.md), `data/particion.csv` |
| **Resultados y errores** | Cuantificar el desempeño y explicar los casos en que el sistema falla | Exactitud balanceada, F1, AUC y matriz de confusión, por mono y poly; revisión de falsos positivos y negativos | `scripts/02_…`, `scripts/04_…`, `reports/metricas/` |

## 4. Redes neuronales y tarjeta Hailo (diapositiva 11)

Es un recurso **opcional**: "la tarjeta Hailo permite ejecutar inferencia con modelos de redes neuronales ya entrenados".

- **Preparación del modelo:** revisar la compatibilidad con la tarjeta y prepararlo para su ejecución.
- **Aporte al proyecto:** explicar qué tarea resuelve la red y cómo se integra con el procesamiento de imágenes.
- **El entrenamiento o ajuste del modelo se realiza previamente. La tarjeta se usa solo para la inferencia.**

Plan, si hay tiempo:
1. Entrenar la CNN en la máquina con GPU (`scripts/04_entrenar_cnn.py`).
2. Exportarla a ONNX.
3. Revisar la compatibilidad de capas y compilarla con las herramientas de Hailo.
4. Correr la inferencia en la tarjeta sobre la salida del preprocesamiento.

Qué tarea resuelve la red: decide FUNCIONAL o DEFECTUOSA a partir de los 3 canales que produce el preprocesamiento (celda limpia, déficit de brillo, crestas).

## 5. Entrega final y sustentación (diapositiva 12)

| Entregable | Lo que pide | Cómo lo cumplimos |
|---|---|---|
| **Demostración funcional** | Aplicación con imágenes nuevas y resultados intermedios visibles | App (Gradio o Streamlit) que carga celdas de **prueba** y muestra cada etapa, el mapa de defectos y el veredicto |
| **Código y datos de prueba** | Archivos organizados e indicaciones para reproducir la ejecución | Este repo: `README.md` con pasos, `requirements.txt` con versiones, scripts numerados, `data/particion.csv` |
| **Informe breve** | Problema, métodos, comparación, resultados y limitaciones | Pendiente; la base está en `docs/01–04` y en las figuras de `reports/figures/` |
| **Sustentación del grupo** | Cada integrante explica decisiones técnicas y analiza los resultados | Cada integrante es dueño de una parte: preprocesamiento, mapa de defectos, red y demo (ver cronograma en el README) |

## Checklist antes de entregar

- [ ] La propuesta cabe en una página y tiene las 6 partes.
- [ ] La propuesta fue aprobada; si pidió ajustes, están incorporados.
- [ ] Hay figuras con la imagen original, las etapas intermedias y la salida final.
- [ ] La comparación de dos alternativas está medida en **validación** y explicada.
- [ ] La evaluación final se hizo **una sola vez** en prueba, con paneles no vistos.
- [ ] Las métricas están cuantificadas y los errores explicados con ejemplos.
- [ ] La demo funciona con celdas de prueba y muestra las etapas intermedias.
- [ ] El repo se puede reproducir desde cero siguiendo el README.
- [ ] El informe breve cubre problema, métodos, comparación, resultados y limitaciones.
- [ ] Cada integrante puede explicar su parte y las decisiones técnicas.
- [ ] (Opcional) La CNN corre la inferencia en la tarjeta Hailo.
