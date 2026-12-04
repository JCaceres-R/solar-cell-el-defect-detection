# 04 · Comparación de alternativas: cómo quitar los busbars y los dedos

> Requisito del curso (diapositiva 10): **"Evaluar dos alternativas en una etapa importante de la solución."**
> Las dos alternativas son técnicas **vistas en clase**: filtro notch en Fourier (laboratorio 9) y cierre morfológico (laboratorio 10).
> Código: [`src/busbars.py`](../src/busbars.py) · Ejecución: [`scripts/05_comparar_busbars.py`](../scripts/05_comparar_busbars.py).

## 1. Por qué esta etapa

En una imagen EL, los **busbars** (3 cintas metálicas horizontales; 2 en algunas poly) y los **dedos** (líneas verticales finas) son oscuros, como los defectos. Si no se quitan:

- el mapa de zonas apagadas marca los busbars como "zona oscura";
- el filtro de crestas los confunde con grietas horizontales;
- la red aprende la posición de los busbars en vez del defecto.

Es la etapa que más condiciona todo lo que viene después, y tiene dos soluciones naturales con lo visto en el curso.

## 2. Las dos alternativas

| | **A · Filtro notch en Fourier** (lab 9) | **B · Cierre morfológico** (lab 10) |
|---|---|---|
| Idea | Los busbars se repiten cada ~100 px, así que en el espectro son **picos sobre el eje vertical** (v = 3, 6, 9…). Los dedos son picos de alta frecuencia sobre el eje horizontal. Se atenúan con notches gaussianos estrechos. | Un busbar es un valle oscuro de ~10 px de alto. Un **cierre** (dilatación y luego erosión) con un elemento vertical más alto que el busbar lo rellena con el brillo de arriba y de abajo. Los dedos se quitan con un cierre horizontal corto. |
| Necesita detectar los busbars | No: los picos se buscan en el espectro de cada celda | Sí: las filas se ubican con el perfil de brillo por fila, y solo se cierra esa banda |
| Riesgo | *Ringing* (ondulaciones) en toda la imagen; restos donde el busbar no es perfectamente periódico (bordes, busbars segmentados) | Si la detección falla (una mancha oscura grande), se "cierra" donde no debe; deja bloques en la textura poly |
| Parámetros | Umbral de pico (0,35 en log-magnitud), ancho del notch (σ = 1,2 × 1,5) | Alto del elemento (27 px), banda (±4 px), cierre de dedos (1 × 5) |

Las dos parten de **la misma celda normalizada** (dividida por su percentil 90), así que se compara solo esta etapa.

## 3. Cómo se mide

Para cada celda se responden tres preguntas, más el tiempo:

| Métrica | Pregunta | Mejor |
|---|---|---|
| `contraste_busbar_despues` | ¿Cuánto valle de busbar queda? Profundidad relativa del valle frente a sus vecinos; antes ≈ 0,45 | menor |
| `cambio_fuera_busbar` | ¿Cuánto se alteró la celda **lejos** de los busbars, donde están los defectos? | menor |
| AUC del área oscura | Después de quitar la estructura, ¿qué tan bien separa el área oscura (déficit > 15 %) las celdas defectuosas de las funcionales? | mayor |
| ms por celda | Costo | menor |

## 4. Resultado preliminar (400 celdas de entrenamiento, estratificadas)

| Método | Busbar que queda ↓ | Cambio fuera del busbar ↓ | AUC área oscura mono ↑ | AUC área oscura poly ↑ | ms/celda |
|---|---|---|---|---|---|
| sin quitar (referencia) | 0,455 | 0 | 0,737 | 0,697 | — |
| A · notch en Fourier | 0,137 | 0,031 | 0,727 | 0,742 | 60 |
| **B · cierre morfológico** | **0,003** | **0,004** | **0,741** | **0,760** | **20** |

![Ejemplos](../reports/figures/c1_notch_vs_cierre_ejemplos.png)
![Métricas](../reports/figures/c2_notch_vs_cierre_metricas_train.png)

### Lectura

- **El cierre quita el busbar casi por completo** (queda 0,6 % del contraste); **el notch deja ~30 %**. En la figura se ven los restos del notch en los extremos de cada busbar y una ondulación en el perfil por fila.
- **El cierre toca 8 veces menos el resto de la celda** (0,004 frente a 0,031). El *ringing* del notch se reparte por toda la imagen, justo donde están las grietas.
- **En poly, quitar los busbars ayuda** a separar defectuosas de funcionales: el AUC pasa de 0,70 a 0,74 con el notch y a 0,76 con el cierre. En mono casi no cambia, porque allí los defectos ya resaltan sobre un fondo liso.
- **El cierre es 3 veces más rápido.**
- **Dónde falla el cierre:** cuando una mancha oscura grande se detecta como busbar (celda #6 en `f2_pipeline_pasos.png`) y en la textura poly, donde deja bloques. Ahí el notch, que no depende de la detección, es más robusto.

### Decisión (provisional)

**Se adopta el cierre morfológico (B)** como método principal para quitar los busbars. Para mejorarlo se propone:
1. hacer más estricta la detección del busbar: que sea fino y abarque todo el ancho;
2. probar el notch **solo para los dedos** (alta frecuencia horizontal), donde no compite con la detección.

## 5. Lo que falta para que sea la comparación oficial

- Este resultado usa **entrenamiento** y sirve para justificar la propuesta. La comparación del informe se repite en **validación** con el pipeline completo: `PARTE=val python scripts/05_comparar_busbars.py`.
- Además se entrena la CNN con la entrada preprocesada con A y con B y se comparan exactitud balanceada, F1 y AUC en validación. Esa es la medida que importa al final.
- **Prueba no se usa** para elegir entre alternativas.

## 6. Otras comparaciones posibles con técnicas del curso

Si sobra tiempo, o si el docente pide otra etapa:

| Etapa | Alternativa 1 | Alternativa 2 |
|---|---|---|
| Realce de grietas | Top-hat negro (*bottom-hat*) morfológico (lab 10) | Filtro de crestas Hessiano/Sato (fuera del curso; línea base actual) o Canny (lab 11) |
| Normalización de brillo | Ecualización de histograma global (procesamiento por píxel) | División por el percentil 90 de la celda (línea base) o CLAHE |
| Zonas apagadas | Umbral fijo sobre el déficit | Umbral de Otsu por celda (imágenes binarias) |
