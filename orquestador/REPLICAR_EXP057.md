# Cómo replicar `EXP-057` (`lab2-stack-final`, Private LB `0.49016`)

Esta guía documenta **exactamente** todos los `CONFIG = {...}`, los nombres (`slug`) de los kernels de preprocesamiento y los `kernel_sources` que alimentan tanto el stack final (`EXP-057`, `0.49016`) como el mejor kernel individual (`EXP-055`, `0.4971` CV).

Todo el DAG también está en formato máquina en [`configs_exp057.json`](configs_exp057.json) y se puede exportar a notebooks `.ipynb` listas para subir manualmente a Kaggle (con `CONFIG = {...}` inyectado en la celda 1 + código completo en la celda 2 + `kernel-metadata.json`) con un solo comando:

```bash
python3 orquestador/replicar_exp057.py --exportar ./notebooks_exp057 --usuario TU_USUARIO_KAGGLE
```

> **Importante sobre los nombres de inputs:** en Kaggle todos los kernels propios usan tu `<USER>/<slug>` (por ejemplo `rodriguezandresed/lab2-prep-dinov2-l`). El único kernel externo es el público de la cátedra: **`nickel/examen-lab-ii-preprocesado-texto`** (no hace falta re-correrlo, solo adjuntarlo como input).
> Además, **todos los kernels deben tener adjunta la competencia `petfinder-adoption-prediction`**.

---

## Opción rápida: replicar 1 sola notebook de modelado (sin stacking L2)

Si querés mandar **una sola notebook completa** sin correr los 10 modelos Level-1 + stacker, ya están exportadas en `experiments/EXP-057/`:

- **Mejor kernel individual (`EXP-055` / `lab2-exp-041-giant`, CV `0.4971 ± 0.0235`, RMSE `1.0064`):**
  [`experiments/EXP-057/exp-055-giant-solo.ipynb`](../experiments/EXP-057/exp-055-giant-solo.ipynb)
  - Solo requiere haber corrido los **6 kernels de Etapa 1** (preprocesamiento) y adjuntar `nickel/examen-lab-ii-preprocesado-texto` + esos 6 kernels como inputs.
- **Stacker final (`EXP-057` / `lab2-stack-final`, CV `0.4976 ± 0.0210`, Private LB `0.49016`):**
  [`experiments/EXP-057/exp-057-stack-final.ipynb`](../experiments/EXP-057/exp-057-stack-final.ipynb)
  - Requiere los **10 kernels de Etapa 2** adjuntos como inputs.

---

## Etapa 1 · Kernels de Preprocesamiento (6 kernels propios)

Cada kernel de preprocesamiento solo requiere la competencia `petfinder-adoption-prediction` como input (ningún `kernel_source`). Para armar la notebook a mano, copiás el `CONFIG = {...}` en la primera celda y el archivo de `orquestador/kernels/` en la segunda celda.

| # | Slug en Kaggle | Script (`orquestador/kernels/`) | GPU | Internet | `CONFIG` exacto |
|---|---|---|---|---|---|
| 1 | `lab2-prep-stats-v2` | `prep_stats_v2.py` | No (CPU) | No | `CONFIG = {}` |
| 2 | `lab2-prep-dinov2-l` | `prep_vision.py` | **T4** | **Sí** | `CONFIG = {"modelo": "dinov2-l", "max_fotos": 0}` |
| 3 | `lab2-prep-siglip-so400m` | `prep_vision.py` | **T4** | **Sí** | `CONFIG = {"modelo": "siglip-so400m", "max_fotos": 8}` |
| 4 | `lab2-prep-convnext-l` | `prep_vision.py` | **T4** | **Sí** | `CONFIG = {"modelo": "convnext-l", "max_fotos": 0}` |
| 5 | `lab2-prep-dinov2-g` | `prep_vision.py` | **T4** | **Sí** | `CONFIG = {"modelo": "dinov2-g", "max_fotos": 8}` |
| 6 | `lab2-prep-text-sota` | `prep_text.py` | **T4** | **Sí** | `CONFIG = {}` |

> Kaggle permite hasta **2 sesiones GPU en paralelo**, así que conviene lanzar los 5 GPU de a pares (o con `orquestador/lanzar.py`).

### Comandos exactos Etapa 1 (`orquestador/lanzar.py`)

```bash
python3 orquestador/lanzar.py --slug lab2-prep-stats-v2 --codigo prep_stats_v2.py
python3 orquestador/lanzar.py --slug lab2-prep-dinov2-l --codigo prep_vision.py --config '{"modelo":"dinov2-l","max_fotos":0}' --gpu --internet
python3 orquestador/lanzar.py --slug lab2-prep-text-sota --codigo prep_text.py --gpu --internet
python3 orquestador/lanzar.py --slug lab2-prep-siglip-so400m --codigo prep_vision.py --config '{"modelo":"siglip-so400m","max_fotos":8}' --gpu --internet
python3 orquestador/lanzar.py --slug lab2-prep-convnext-l --codigo prep_vision.py --config '{"modelo":"convnext-l","max_fotos":0}' --gpu --internet
python3 orquestador/lanzar.py --slug lab2-prep-dinov2-g --codigo prep_vision.py --config '{"modelo":"dinov2-g","max_fotos":8}' --gpu --internet
```

---

## Etapa 2 · Los 10 Kernels Level-1 (50 modelos en total)

Todos usan exactamente `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` por `RescuerID` y guardan sus parquets `oof` y `test` en `/kaggle/working/`.

### 2A. Modelos End-to-End (GPU T4 + Internet · sin `kernel_sources`, solo competencia)

1. **`lab2-ft-deberta`** (`orquestador/kernels/ft_deberta.py`) — CV `0.3770`:
   ```python
   CONFIG = {
       "model_name": "microsoft/deberta-v3-base",
       "tag": "deberta_v3_base",
       "epochs": 3,
       "lr": 2e-5,
       "max_len": 256,
   }
   ```

2. **`lab2-ft-vision-e2e`** (`orquestador/kernels/ft_vision_e2e.py`) — CV `0.3715`:
   ```python
   CONFIG = {
       "backbone": "convnext_small.fb_in22k_ft_in1k_384",
       "tag": "e2e_convnext_s",
       "img_size": 256,
       "epochs": 4,
       "batch_size": 32,
       "lr_backbone": 5e-5,
       "lr_head": 5e-4,
       "seed": 42,
   }
   ```

### 2B. Kernels GBDT (`orquestador/kernels/sota_engine.py`, CPU · sin Internet)

3. **`lab2-exp-037`** (`EXP-051`, CV `0.4964`, Private LB `0.48549`)
   - **Inputs (`kernel_sources`):** `nickel/examen-lab-ii-preprocesado-texto`, `lab2-prep-stats-v2`, `lab2-prep-dinov2-l`, `lab2-prep-siglip-so400m`, `lab2-prep-text-sota`
   ```python
   CONFIG = {
       "exp": "EXP-037",
       "vision_models": ["dinov2-l", "siglip-so400m"],
       "text_embs": ["bgem3", "bgem3_full", "e5l"],
       "use_tfidf": True,
       "use_tabular_sota": True,
       "use_stats_v2": True,
       "use_meta_sent": True,
       "use_siglip_zs": True,
       "use_deberta": [],
       "models": ["lgbm_rmse", "lgbm_deep", "lgbm_huber", "lgbm_cls", "xgb_rmse", "catboost_rmse"],
       "n_svd_img": 24,
       "n_svd_txt": 12,
       "n_folds_sub": 5,
       "seeds": [42, 100],
       "keep_rescuer_id": False,
   }
   ```

4. **`lab2-exp-038`** (`EXP-052`, CV `0.4967`, RMSE `1.0064`)
   - **Inputs (`kernel_sources`):** mismos que `lab2-exp-037`
   ```python
   CONFIG = {
       "exp": "EXP-038",
       "vision_models": ["dinov2-l", "siglip-so400m"],
       "text_embs": ["bgem3", "bgem3_full", "e5l"],
       "use_tfidf": True,
       "use_tabular_sota": True,
       "use_stats_v2": True,
       "use_meta_sent": True,
       "use_siglip_zs": True,
       "use_deberta": [],
       "models": ["lgbm_cls", "lgbm_ordinal", "catboost_cls", "xgb_cls", "lgbm_deep", "catboost_rmse"],
       "n_svd_img": 24,
       "n_svd_txt": 12,
       "n_folds_sub": 5,
       "seeds": [42],
       "keep_rescuer_id": False,
   }
   ```

5. **`lab2-exp-039`** (`EXP-053`, CV `0.4937`)
   - **Inputs (`kernel_sources`):** `nickel/examen-lab-ii-preprocesado-texto`, `lab2-prep-stats-v2`, `lab2-prep-dinov2-l`, `lab2-prep-siglip-so400m`, `lab2-prep-convnext-l`, `lab2-prep-text-sota`, `lab2-ft-deberta`
   ```python
   CONFIG = {
       "exp": "EXP-039",
       "vision_models": ["dinov2-l", "siglip-so400m", "convnext-l"],
       "text_embs": ["bgem3", "bgem3_full", "e5l"],
       "use_tfidf": True,
       "use_tabular_sota": True,
       "use_stats_v2": True,
       "use_meta_sent": True,
       "use_siglip_zs": True,
       "use_deberta": ["deberta_v3_base"],
       "models": ["lgbm_rmse", "lgbm_deep", "lgbm_huber", "lgbm_cls", "lgbm_ordinal", "catboost_rmse", "catboost_cls", "xgb_rmse", "xgb_cls"],
       "n_svd_img": 24,
       "n_svd_txt": 12,
       "n_folds_sub": 5,
       "seeds": [42, 100],
       "keep_rescuer_id": False,
   }
   ```

6. **`lab2-exp-040-knn`** (`EXP-054`, CV `0.4950`)
   - **Inputs (`kernel_sources`):** mismos que `lab2-exp-039`
   ```python
   CONFIG = {
       "exp": "EXP-040-knn",
       "vision_models": ["dinov2-l", "siglip-so400m", "convnext-l"],
       "text_embs": ["bgem3", "bgem3_full", "e5l"],
       "use_tfidf": True,
       "use_tabular_sota": True,
       "use_stats_v2": True,
       "use_meta_sent": True,
       "use_siglip_zs": True,
       "use_knn": True,
       "use_deberta": ["deberta_v3_base"],
       "models": ["lgbm_rmse", "lgbm_deep", "lgbm_cls", "lgbm_ordinal", "xgb_rmse", "xgb_cls"],
       "n_svd_img": 24,
       "n_svd_txt": 12,
       "n_folds_sub": 5,
       "seeds": [42, 100],
       "keep_rescuer_id": False,
   }
   ```

7. **`lab2-exp-041-giant`** (`EXP-055`, **mejor kernel individual**: CV `0.4971 ± 0.0235`, RMSE `1.0064`)
   - **Inputs (`kernel_sources`):** `nickel/examen-lab-ii-preprocesado-texto`, `lab2-prep-stats-v2`, `lab2-prep-dinov2-g`, `lab2-prep-dinov2-l`, `lab2-prep-siglip-so400m`, `lab2-prep-convnext-l`, `lab2-prep-text-sota`
   ```python
   CONFIG = {
       "exp": "EXP-041-giant",
       "vision_models": ["dinov2-g", "siglip-so400m", "convnext-l", "dinov2-l"],
       "text_embs": ["bgem3", "bgem3_full", "e5l"],
       "use_tfidf": True,
       "use_tabular_sota": True,
       "use_stats_v2": True,
       "use_meta_sent": True,
       "use_siglip_zs": True,
       "use_knn": False,
       "use_deberta": [],
       "models": ["lgbm_ordinal", "lgbm_cls", "lgbm_deep", "lgbm_rmse", "xgb_ordinal", "xgb_cls", "catboost_rmse"],
       "n_svd_img": 24,
       "n_svd_txt": 12,
       "n_folds_sub": 5,
       "seeds": [42, 100],
       "keep_rescuer_id": False,
   }
   ```

### 2C. Redes Neuronales PyTorch (GPU T4 · sin Internet)

8. **`lab2-ft-mm-nn`** (`orquestador/kernels/ft_multimodal_nn.py`) — CV 5f `0.4309`, 10f `0.4387`:
   - **Inputs (`kernel_sources`):** `nickel/examen-lab-ii-preprocesado-texto`, `lab2-prep-stats-v2`, `lab2-prep-dinov2-l`, `lab2-prep-siglip-so400m`, `lab2-prep-text-sota`
   ```python
   CONFIG = {
       "tag": "mm_nn_v1",
       "vision_models": ["dinov2-l", "siglip-so400m"],
       "text_embs": ["bgem3", "bgem3_full", "e5l"],
       "seeds": [42, 100, 2024, 777, 1337],
       "epochs": 28,
       "batch_size": 256,
       "lr": 1.2e-3,
       "wd": 3e-2,
       "n_folds_extra": 10,
   }
   ```

9. **`lab2-ft-mm-nn-giant`** (`orquestador/kernels/ft_multimodal_nn.py`) — CV 5f `0.4500`, 10f `0.4527`:
   - **Inputs (`kernel_sources`):** `nickel/examen-lab-ii-preprocesado-texto`, `lab2-prep-stats-v2`, `lab2-prep-dinov2-g`, `lab2-prep-dinov2-l`, `lab2-prep-siglip-so400m`, `lab2-prep-convnext-l`, `lab2-prep-text-sota`
   ```python
   CONFIG = {
       "tag": "mm_nn_giant",
       "vision_models": ["dinov2-g", "siglip-so400m", "convnext-l", "dinov2-l"],
       "text_embs": ["bgem3", "bgem3_full", "e5l"],
       "seeds": [42, 100, 2024, 777, 1337],
       "epochs": 16,
       "batch_size": 256,
       "lr": 8e-4,
       "wd": 5e-2,
       "n_folds_extra": 10,
   }
   ```

10. **`lab2-ft-nn-v3`** (`orquestador/kernels/ft_nn_v2.py`) — CV `0.4736` (cabeza ordinal `0.4741`):
    - **Inputs (`kernel_sources`):** mismos que `lab2-ft-mm-nn-giant`
    ```python
    CONFIG = {
        "tag": "mm_nn_v3",
        "vision_models": ["dinov2-g", "siglip-so400m", "convnext-l", "dinov2-l"],
        "text_embs": ["bgem3", "bgem3_full", "e5l"],
        "use_deberta": [],
        "seeds": [42, 100, 2024, 777, 1337],
        "epochs": 18,
        "batch_size": 256,
        "lr": 8e-4,
        "wd": 5e-2,
    }
    ```

---

## Etapa 3 · Meta-Stacker Level-2 (`EXP-057`, Private LB `0.49016`)

- **Slug:** `lab2-stack-final`
- **Script:** `orquestador/kernels/stack_final.py` (CPU · sin Internet)
- **Notebook lista para subir:** [`experiments/EXP-057/exp-057-stack-final.ipynb`](../experiments/EXP-057/exp-057-stack-final.ipynb)
- **`CONFIG` exacto:**
  ```python
  CONFIG = {"exp": "EXP-STACK-FINAL"}
  ```
- **Inputs (`kernel_sources` — los 10 kernels de Etapa 2):**
  1. `lab2-exp-041-giant`
  2. `lab2-exp-039`
  3. `lab2-exp-038`
  4. `lab2-exp-037`
  5. `lab2-exp-040-knn`
  6. `lab2-ft-nn-v3`
  7. `lab2-ft-mm-nn-giant`
  8. `lab2-ft-mm-nn`
  9. `lab2-ft-vision-e2e`
  10. `lab2-ft-deberta`

`stack_final.py` descubre automáticamente todos los `oof_preds.parquet` / `*_oof.parquet` montados en `/kaggle/input/`, evalúa 6 meta-modelos sin leakage en los 5 folds agrupados y genera `/kaggle/working/submission.csv` con el mejor (`meta_nnls`, CV `0.4976 ± 0.0210`, Private LB `0.49016`).

---

## Notas de determinismo al replicar

- Todos los seeds (`42`, `100`, `2024`, `777`, `1337`) y folds (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`) están fijados.
- En CPU (`sota_engine.py` y `stack_final.py`) los resultados replican prácticamente al cuarto decimal.
- En GPU (`ft_multimodal_nn.py`, `ft_nn_v2.py`, `ft_deberta.py`, `ft_vision_e2e.py`) puede haber una variación mínima (±0.0005–0.001) por operaciones no deterministas de CUDA / versiones de `transformers` en Kaggle, sin afectar el nivel global del ensamble (~`0.490` Private LB).
