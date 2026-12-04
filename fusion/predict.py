"""Score a cached CPTAC case with its cancer-held-out model."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .clinical import features, load_grade
from .data import CANCERS, load_cache
from .model import combine, transform


def explain_score(fit, clinical, protein, phospho):
    prep = fit['prep']
    blocks = transform(prep, clinical, protein, phospho)
    design = combine(blocks, fit['protein_weight'], fit['phospho_weight'])
    model = fit['model']
    risk = float(model.predict(design)[0])
    contributions = design[0] * model.coef_[:, 0]
    split = np.cumsum([block.shape[1] for block in blocks[:-1]])
    clinical_terms, protein_terms, phospho_terms = np.split(contributions, split)
    encoder = prep['encoder']
    fields = encoder.numeric_ * 2
    for name, categories in zip(encoder.categorical_, encoder.onehot_.categories_):
        fields.extend([name] * len(categories))
    names = np.array(fields)
    return dict(target=fit['target'], log_risk=risk,
                clinical={name: float(clinical_terms[names == name].sum()) for name in fit['fields']},
                proteomics=float(protein_terms.sum()), phosphoproteomics=float(phospho_terms.sum()),
                reference='zero in the training-standardized fusion design')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data/cache'))
    parser.add_argument('--model', type=Path, required=True, help='Trusted local fitted joblib artifact')
    parser.add_argument('--cancer', choices=CANCERS, required=True)
    parser.add_argument('--patient', required=True)
    args = parser.parse_args()
    labels, protein, phospho = load_cache(args.cache)
    rows = np.flatnonzero(labels.Cancer_Type.eq(args.cancer) & labels.Patient_ID.eq(args.patient))
    if len(rows) != 1:
        parser.error('Patient must identify one cached row in the supplied cancer')
    fit = joblib.load(args.model)
    if fit['target'] != args.cancer:
        parser.error('The fitted model must hold out the supplied cancer')
    clinical = features(labels, args.cache / 'clinical.csv')
    if 'grade' in fit['fields']:
        clinical['grade'] = load_grade(labels, args.cache / 'clinical.csv')
    packet = explain_score(fit, clinical[fit['fields']].iloc[rows], protein[rows], phospho[rows])
    print(json.dumps(packet, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
