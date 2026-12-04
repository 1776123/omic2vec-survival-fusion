# Omic2Vec survival fusion

Two CPU-runnable elastic-net Cox models for collection-relative overall survival in CPTAC. Both fuse clinical history, frozen proteomics OmicsFM, and frozen OmicsFM applied to parent-gene phosphosite medians. One adds pathological stage and histologic grade.

| Model | Macro within-cancer Harrell C |
|---|---:|
| Stage and grade excluded | 0.6091 |
| Stage and grade included | 0.6531 |

The six holdouts comprise 620 patients and 187 deaths. Each target cancer is held out from all downstream fitting and selection. The five source-cancer holdouts choose the Cox penalty and modality weights. The frozen checkpoint's pretraining overlap is unverified. Pathology availability at specimen collection is also unverified.

## Layout

| Path | Purpose |
|---|---|
| `fusion/setup_data.py` | Import and checksum the required local artifacts |
| `fusion/data.py` | Validate the exact endpoint, patient alignment, and frozen contexts |
| `fusion/clinical.py` | Define the panels and encode clinical fields using source-only fitting |
| `fusion/model.py` | Standardize the blocks and fit CoxNet |
| `fusion/evaluate.py` | Tune, fit, and score both panels across cancer holdouts |
| `fusion/predict.py` | Score a cached case and report contributions by clinical field and modality |
| `data/cache/` | Local clinical CSV, patient manifests, and frozen contexts |
| `data/generated_embeddings/` | Local fitted artifacts and evaluation outputs |

## Run from an existing research checkout

Use Python 3.11 or 3.12 with the packages in `requirements.txt`. The data setup command copies artifacts from the original research workspace. It expects the exact-endpoint patient population, the clinical source CSV, and both frozen eight-context NumPy arrays with their row manifests. The input mapping is in `fusion/setup_data.py`.

```bash
python -m fusion.setup_data --source /path/to/omic2vec_survival
python -m fusion.evaluate --output data/generated_embeddings/reproduction
```

The evaluation writes one model per cancer and panel, along with inner scores, held-out predictions, summary metrics, and a manifest. Use a new output directory for each run. Local inputs and fitted weights stay in ignored directories.

To score a single case from the cache, use its cancer's trusted local fitted artifact.

```bash
python -m fusion.predict \
  --model data/generated_embeddings/reproduction/stage-grade/luad.joblib \
  --cancer luad --patient YOUR_CACHED_PATIENT_ID
```

The output is a Cox log-risk score and additive contributions relative to the training-standardized design. The original research checkout contains the separate token-level integrated-gradients and MedRAG prototype.
