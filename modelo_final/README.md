# Modelo final: EXP-059

**PetFinder Adoption Prediction · Laboratorio de Implementación II · Maestría en Ciencia de Datos, Universidad Austral**

**Equipo:** Norberto Chiacchio, Andres Rodriguez, Marcos Maceo, Ulises Catalano

| | CV agrupado (5 folds) | Private LB |
|---|---|---|
| Baseline de la cátedra (`mdm-2026.ipynb`) | | 0.30074 |
| Mejor LightGBM simple (EXP-032) | 0.4391 | 0.44273 |
| Stack de 50 modelos (EXP-058) | 0.4976 | 0.49016 |
| **Modelo final (EXP-059)** | **0.5002 ± 0.0222** | **0.49070** |

## Qué es

El motor de árboles del PR #2 (`orquestador/kernels/sota_engine.py`) con la configuración exacta de su EXP-052, más las fotos de CLIP-L/14 y DINOv2-S del PR #3. Agregar esas dos fuentes de imagen mejoró los 5 folds y los 6 modelos por separado (+0.0044 de CV), y con un solo kernel supera al stack de 50 modelos.

En resumen, el modelo:
1. Junta ~400 columnas: tabulares (edad, tarifa, razas, colores, perfil del rescatista contado dentro de cada dataset), datos de cada estado de Malasia, los JSON de Google Vision y Natural Language, las 7 emociones de la descripción, estadísticas de fotos y texto.
2. Para cada embedding (4 modelos de imagen, 3 de texto) agrega un SVD y sondas lineales (Ridge) entrenadas solo con el train de cada fold, anidadas por `RescuerID` para no filtrar el objetivo. Suma TF-IDF de la descripción y de los JSON.
3. Entrena 6 modelos de árboles × 2 seeds (LightGBM en regresión, regresión profunda, Huber y multiclase con valor esperado; XGBoost; CatBoost) y los mezcla.
4. Corta la predicción en clases 0 a 4 con cortes por cuantiles (EXP-009): cada clase recibe su proporción del train.

Validación: `StratifiedGroupKFold(5, shuffle=True, random_state=42)` agrupada por `RescuerID`. El detalle del experimento está en `experiments/EXP-059/` y su historia en `docs/LEDGER.md`.

## Las 8 notebooks

Cada carpeta tiene la notebook y su `kernel-metadata.json` para Kaggle.

| Etapa | Notebook | Qué calcula | Hardware |
|---|---|---|---|
| 1 | `examen-lab-ii-preprocesado-texto` | Las 7 emociones de la descripción (el preprocesamiento de la cátedra) | GPU |
| 1 | `examen-lab-ii-preprocesado-stats-v2` | Calidad de todas las fotos, 29 estadísticas del texto, JSON de Google Vision y Natural Language | CPU |
| 1 | `examen-lab-ii-preprocesado-dinov2-l` | DINOv2-Large, todas las fotos | GPU |
| 1 | `examen-lab-ii-preprocesado-siglip-so400m` | SigLIP-SO400M, hasta 8 fotos, 12 preguntas visuales, similitud foto-texto | GPU |
| 1 | `examen-lab-ii-preprocesado-texto-sota` | BGE-M3 (descripción y perfil completo) y multilingual-e5-large | GPU |
| 1 | `examen-lab-ii-preprocesado-clip-l14` | CLIP ViT-L/14, foto 1 y promedio de todas las fotos | GPU |
| 1 | `examen-lab-ii-preprocesado-dinov2-s` | DINOv2-Small, foto 1 y promedio de todas las fotos | GPU |
| 2 | `examen-lab-ii-modelo-final` | El modelo: lee las salidas de los 7 preprocesamientos | CPU, sin internet |

## Cómo correrlo en Kaggle

Las 8 notebooks son públicas en la cuenta `rodriguezandresed`. Para cualquiera de las dos opciones hay que haber aceptado las reglas de la competencia (si no, Kaggle no da acceso a los datos).

**Solo el modelo (alrededor de una hora, CPU, sin internet):**
1. Abrir [`examen-lab-ii-modelo-final`](https://www.kaggle.com/code/rodriguezandresed/examen-lab-ii-modelo-final) y hacer **Copy & Edit**. La copia mantiene adjuntas como entrada las salidas de los 7 preprocesamientos del equipo, así que no hace falta recalcular nada.
2. **Save Version → Save & Run All**.
3. Para enviarla: en la versión terminada, pestaña **Output**, **Submit** con `submission.csv`.

**Todo desde cero (varias horas):**
1. Hacer **Copy & Edit** y correr cada una de las 7 notebooks `examen-lab-ii-preprocesado-*`. Seis usan GPU e internet (para bajar los modelos desde Hugging Face): necesitan una cuenta verificada con teléfono y gastan unas 3 a 4 horas de la cuota semanal de GPU. `stats-v2` corre en CPU.
2. En la copia del modelo, panel **Input**, sacar las 7 entradas del equipo y agregar las 7 copias propias. El código busca cada archivo por nombre, así que funciona con cualquier copia.
3. **Save Version → Save & Run All**.

## Cómo publicarlo en Kaggle

Desde la raíz del lab, con `~/.kaggle/kaggle.json` configurado:

```
python modelo_final/publicar.py --subir preprocesamiento   # 1) los 7 preprocesamientos
python modelo_final/publicar.py --subir modelo             # 2) cuando los 7 terminaron: el modelo y su submission
```

Kaggle no encadena notebooks: el modelo solo puede subirse cuando sus 7 entradas terminaron. Kaggle además deja correr 2 notebooks con GPU a la vez, así que el paso 1 sube los dos más largos primero y espera lugar para los demás. Los dos comandos se pueden repetir: lo que ya está corriendo o terminó no se vuelve a subir.

`python modelo_final/publicar.py` sin opciones vuelve a generar las notebooks a partir del código de `orquestador/kernels/` y de la configuración de `experiments/EXP-059/correr.py`.

## Origen

- Motor, preprocesamientos de DINOv2-L, SigLIP, texto y estadísticas: PR #2 (`orquestador/kernels/`, configuración en `orquestador/configs_exp058.json`).
- Fotos CLIP-L/14 y DINOv2-S: PR #3 (EXP-049) y la línea de un solo modelo (EXP-040), con `orquestador/kernels/prep.py`.
- Emociones de la descripción: el preprocesamiento de la cátedra, en la copia del equipo (`preprocesado/texto/`, ahora `orquestador/kernels/prep_emociones.py`).
- Cortes por cuantiles: EXP-009.

### Ideas tomadas de soluciones publicadas

Algunas columnas del motor siguen ideas que los participantes de la competencia original (2019) publicaron al terminar:
la interacción entre descripción en malayo y perro (13.º puesto), los tramos de cantidad de publicaciones del rescatista
(5.º puesto), los promedios por grupo con diferencias y cocientes, y la mezcla por rankings (1.º puesto). Los cortes por
cuantiles también aparecen en esas soluciones; en este proyecto se probaron por separado en EXP-009.
