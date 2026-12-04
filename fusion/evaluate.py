"""Fit and evaluate the two frozen-OmicsFM fusion panels on six cancer holdouts."""
import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .clinical import PANELS, features, load_grade
from .data import CANCERS, load_cache, survival
from .model import (ALPHAS, PHOSPHO_WEIGHTS, PROTEIN_WEIGHTS, combine, concordance,
                    fit_cox, fit_preprocessing, transform)


def split_inputs(clinical, protein, phospho, train, test):
    train_inputs = (clinical.iloc[train], protein[train], phospho[train])
    test_inputs = (clinical.iloc[test], protein[test], phospho[test])
    prep = fit_preprocessing(*train_inputs)
    return prep, transform(prep, *train_inputs), transform(prep, *test_inputs)


def evaluate_target(clinical, protein, phospho, endpoint, cancers, target, directory):
    source = cancers != target
    folds = []
    for validation in CANCERS:
        if validation == target:
            continue
        train = np.flatnonzero(source & (cancers != validation))
        test = np.flatnonzero(cancers == validation)
        _, a, b = split_inputs(clinical, protein, phospho, train, test)
        folds.append((validation, train, test, a, b))

    candidates, inner = [], []
    for protein_weight, phospho_weight in product(PROTEIN_WEIGHTS, PHOSPHO_WEIGHTS):
        matrices = [(val, train, test, combine(a, protein_weight, phospho_weight),
                     combine(b, protein_weight, phospho_weight)) for val, train, test, a, b in folds]
        for alpha in ALPHAS:
            values = []
            for val, train, test, a, b in matrices:
                error, warnings = '', []
                try:
                    model, warnings = fit_cox(alpha, a, endpoint[train])
                    value = concordance(endpoint[test], model.predict(b))
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    value, error = np.nan, str(exc)
                values.append(value)
                inner.append(dict(validation=val, alpha=alpha, protein=protein_weight,
                                  phospho=phospho_weight, c_index=value, error=error,
                                  warnings='; '.join(warnings)))
            if np.isfinite(values).all():
                candidates.append((float(np.mean(values)), alpha, -phospho_weight, -protein_weight))
    pd.DataFrame(inner).to_csv(directory / f'{target}_inner_scores.csv', index=False)

    train, test = np.flatnonzero(source), np.flatnonzero(~source)
    prep, a, b = split_inputs(clinical, protein, phospho, train, test)
    failures = []
    for inner_c, alpha, neg_phospho, neg_protein in sorted(candidates, reverse=True):
        protein_weight, phospho_weight = -neg_protein, -neg_phospho
        try:
            model, warnings = fit_cox(alpha, combine(a, protein_weight, phospho_weight), endpoint[train])
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            failures.append(dict(alpha=alpha, protein=protein_weight, phospho=phospho_weight, error=str(exc)))
            pd.DataFrame(failures).to_csv(directory / f'{target}_refit_failures.csv', index=False)
            continue
        break
    else:
        raise RuntimeError(f'No usable candidate for {target}')
    risk = model.predict(combine(b, protein_weight, phospho_weight))
    joblib.dump(dict(model=model, prep=prep, protein_weight=protein_weight, phospho_weight=phospho_weight,
                     target=target, fields=list(clinical)), directory / f'{target}.joblib')
    result = dict(target=target, c_index=concordance(endpoint[test], risk), inner_macro=inner_c,
                  alpha=alpha, protein=protein_weight, phospho=phospho_weight,
                  n=len(test), events=int(endpoint[test]['event'].sum()), warnings='; '.join(warnings))
    return test, risk, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data/cache'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--panel', choices=(*PANELS, 'both'), default='both')
    args = parser.parse_args()
    labels, protein, phospho = load_cache(args.cache)
    clinical = features(labels, args.cache / 'clinical.csv')
    panels = PANELS if args.panel == 'both' else (args.panel,)
    if 'stage-grade' in panels:
        clinical['grade'] = load_grade(labels, args.cache / 'clinical.csv')
    endpoint = survival(labels)
    cancers = labels.Cancer_Type.to_numpy()

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(panels={panel: PANELS[panel] for panel in panels}, seed=20261023,
                    alphas=ALPHAS, protein_weights=PROTEIN_WEIGHTS, phospho_weights=PHOSPHO_WEIGHTS,
                    endpoint='overall survival from collection', evaluation='nested cancer holdouts',
                    source_cache=str(args.cache.resolve()))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    for panel in panels:
        directory = args.output / panel
        directory.mkdir()
        results, risk = [], np.empty(len(labels))
        for target in CANCERS:
            test, risk_target, result = evaluate_target(clinical[list(PANELS[panel])], protein, phospho,
                                                        endpoint, cancers, target, directory)
            results.append(result)
            risk[test] = risk_target
            print(f'{panel} {target}: C={result["c_index"]:.4f}', flush=True)
        metrics = pd.DataFrame(results)
        metrics.to_csv(directory / 'per_cancer.csv', index=False)
        labels.assign(risk=risk).to_csv(directory / 'predictions.csv', index=False)
        summary = dict(macro_within_c=metrics.c_index.mean(), pooled_c_diagnostic=concordance(endpoint, risk))
        (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        print(f'{panel}: macro C={summary["macro_within_c"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
