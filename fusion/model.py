"""Source-fitted preprocessing and elastic-net Cox fusion."""
import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

from .clinical import ClinicalEncoder, TYPES

ALPHAS = np.logspace(1, -3, 9).tolist()
PROTEIN_WEIGHTS = (0.25, 1, 4)
PHOSPHO_WEIGHTS = (0.1, 0.5, 1)


def fit_preprocessing(clinical, protein, phospho):
    encoder = ClinicalEncoder({field: TYPES[field] for field in clinical}).fit(clinical)
    protein_scaler = StandardScaler().fit(protein)
    phospho_scaler = StandardScaler().fit(phospho)
    blocks = (encoder.transform(clinical), protein_scaler.transform(protein),
              phospho_scaler.transform(phospho))
    norms = [max(float(np.sqrt(np.var(block, axis=0).sum())), 1e-12) for block in blocks]
    return dict(encoder=encoder, protein_scaler=protein_scaler, phospho_scaler=phospho_scaler,
                norms=norms)


def transform(prep, clinical, protein, phospho):
    blocks = (prep['encoder'].transform(clinical), prep['protein_scaler'].transform(protein),
              prep['phospho_scaler'].transform(phospho))
    return tuple(block / norm for block, norm in zip(blocks, prep['norms']))


def combine(blocks, protein_weight, phospho_weight):
    clinical, protein, phospho = blocks
    return np.column_stack((clinical, protein*np.sqrt(protein_weight), phospho*np.sqrt(phospho_weight)))


def fit_cox(alpha, matrix, endpoint):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = CoxnetSurvivalAnalysis(l1_ratio=.5, alphas=[alpha], max_iter=100000, tol=1e-7)
        model.fit(matrix, endpoint)
    messages = [str(warning.message) for warning in caught]
    if any('converge' in message.lower() for message in messages):
        raise RuntimeError('; '.join(messages))
    return model, messages


def concordance(endpoint, risk):
    if not np.isfinite(risk).all():
        raise ValueError('Nonfinite predicted risks')
    return float(concordance_index_censored(endpoint['event'], endpoint['time'], risk)[0])
