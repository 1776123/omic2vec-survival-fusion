"""Frozen tokenization and encoder loading for molecular attribution."""
import hashlib
import importlib.util
import warnings

import numpy as np
import pandas as pd
import torch


def stable_seed(seed, value):
    return int.from_bytes(hashlib.sha256(f'{seed}:{value}'.encode()).digest()[:4], 'little')


def rank_tokens(values, token_ids, seed, key, contexts=8):
    """Sample-local only; patient identity makes results independent of row order."""
    observed = np.flatnonzero(np.isfinite(values))
    if not len(observed): raise ValueError('No mapped observed proteins')
    rng = np.random.default_rng(stable_seed(seed, key))
    ranks = np.empty(len(observed), dtype=int)
    ranks[np.lexsort((rng.random(len(observed)), values[observed]))] = np.arange(1, len(observed) + 1)
    bins = np.ceil(ranks / len(observed) * 10).astype('int64')
    out = []
    for _ in range(contexts):
        chosen = rng.permutation(len(observed))[:1024]
        out.append((token_ids[observed[chosen]], bins[chosen]))
    return out


def load_fm(features, assets):
    ckpt = torch.load(assets / 'best_model.ckpt', map_location='cpu', weights_only=True)
    vocab = ckpt['feature_names']; tokens = {s: i + 1 for i, s in enumerate(vocab)}
    mapping = pd.read_csv(assets / 'gene_mapping.csv').fillna('')
    lookup = dict(zip(mapping.gene, zip(mapping.n_accessions, mapping.accessions)))
    keep, ids = [], []
    for i, f in enumerate(features):
        n, accession = lookup.get(f.split('::', 1)[-1], (0, ''))
        if n == 1:
            keep.append(i); ids.append(tokens[accession])
    if len(ids) != len(set(ids)): raise ValueError('Multiple CPTAC genes mapped to same token')
    spec = importlib.util.spec_from_file_location('frozen_omicsfm_reference', assets / 'architecture.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    cfg = {k: ckpt['config']['model'][k] for k in ('d_model', 'n_heads', 'n_layers', 'd_ff', 'dropout', 'use_esmc')}
    cfg.update(num_features=len(vocab), num_bins=10)
    model = module.ProtGPT(cfg)
    model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()}, strict=True)
    model.eval()
    return model, np.asarray(keep), np.asarray(ids)


def aggregate_sites(X, features):
    genes = [f.split('::',1)[-1].split('|',1)[0] for f in features]
    groups = {}
    for i,g in enumerate(genes): groups.setdefault(g,[]).append(i)
    values=[]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
        for indices in groups.values(): values.append(np.nanmedian(X[:,indices],axis=1))
    return np.stack(values,axis=1), ['phospho_parent::'+g for g in groups]
