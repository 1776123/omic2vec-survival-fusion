"""Local inputs, exact overall-survival schema, and frozen-cache alignment."""
from pathlib import Path

import numpy as np
import pandas as pd

EVENT = "Survival status (1, dead; 0, alive)"
TIME = "Overall survival from collection, days"
KEYS = ["Cancer_Type", "Patient_ID"]
CANCERS = ("ccrcc", "gbm", "hnscc", "lscc", "luad", "ucec")


def check_cancers(values) -> np.ndarray:
    values = np.asarray(values, dtype=str)
    values = np.char.lower(values)
    if "pdac" in values: raise ValueError("PDAC is prohibited in development")
    if not set(values) <= set(CANCERS): raise ValueError("Non-development cancer present")
    return values


def block_pdac_paths(path: Path) -> None:
    if "pdac" in path.name.lower() or (path.is_dir() and any("pdac" in p.name.lower() for p in path.rglob("*"))):
        raise ValueError(f"PDAC artifact present: {path}")


def validate_labels(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame.copy()
    if not set(KEYS + [EVENT, TIME]) <= set(d): raise ValueError("Missing exact OS columns or patient keys")
    if d[KEYS].isna().any().any(): raise ValueError("Missing patient/cancer keys")
    d["Cancer_Type"] = check_cancers(d.Cancer_Type)
    d["Patient_ID"] = d.Patient_ID.astype(str)
    if d.Patient_ID.str.strip().eq("").any() or d.duplicated(KEYS).any(): raise ValueError("Empty/duplicate patient keys")
    for col in [EVENT, TIME]: d[col] = pd.to_numeric(d[col], errors="raise")
    if not d[EVENT].isin([0, 1]).all() or not np.isfinite(d[TIME]).all() or (d[TIME] <= 0).any():
        raise ValueError("Patients must have valid binary event and positive finite exact OS")
    return d.reset_index(drop=True)


def keys(frame):
    return list(map(tuple, frame[KEYS].to_numpy()))


def survival(frame):
    d = validate_labels(frame)
    y = np.empty(len(d), dtype=[("event", "?"), ("time", "f8")])
    y["event"], y["time"] = d[EVENT].astype(bool), d[TIME]
    return y


def load_cache(cache):
    """Read local frozen contexts in the exact benchmark patient order."""
    cache = Path(cache)
    block_pdac_paths(cache)
    labels = validate_labels(pd.read_csv(cache / 'patients.csv', dtype={'Patient_ID': str}))
    if set(labels.Cancer_Type) != set(CANCERS):
        raise ValueError('The benchmark requires all six development cancers')
    embeddings = []
    for modality in ('proteomics', 'phosphoproteomics'):
        directory = cache / modality
        manifest = validate_labels(pd.read_csv(directory / 'patients.csv', dtype={'Patient_ID': str}))
        pd.testing.assert_frame_equal(labels, manifest[labels.columns])
        contexts = np.load(directory / 'fm_contexts.npy', allow_pickle=False)
        if contexts.shape != (len(labels), 8, 256) or not np.isfinite(contexts).all():
            raise ValueError(f'Invalid frozen {modality} contexts')
        embeddings.append(contexts.mean(axis=1))
    return labels, *embeddings
