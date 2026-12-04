"""Copy the required inputs from an existing research checkout to a local cache."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .clinical import features, load_grade
from .data import block_pdac_paths, load_cache

CLINICAL = 'data/clinical/cptac_mssm_v1/clinical_six_cancers.csv'
PROTEOMICS = 'data/generated_embeddings/fusion_loco_v1/seed_20261023'
PHOSPHO = 'data/generated_embeddings/within_cohort_fusion_v1/phospho_fm'
INPUTS = {
    'patients.csv': 'research_agent_results/phase0c_v1/population_e4560cecb055_patients.csv',
    'clinical.csv': CLINICAL,
    'proteomics/patients.csv': f'{PROTEOMICS}/patients.csv',
    'proteomics/fm_contexts.npy': f'{PROTEOMICS}/fm_contexts.npy',
    'proteomics/fm_manifest.json': f'{PROTEOMICS}/fm_manifest.json',
    'phosphoproteomics/patients.csv': f'{PHOSPHO}/patients.csv',
    'phosphoproteomics/fm_contexts.npy': f'{PHOSPHO}/fm_contexts.npy',
    'phosphoproteomics/manifest.json': f'{PHOSPHO}/manifest.json',
}

BENCHMARK = 'data/benchmark_cache/phase0c_v1'
OMICSFM = 'research_agent_results/omicsfm_initial_v1'
ATTRIBUTION_INPUTS = {
    'architecture.py': f'{OMICSFM}/reference/architecture.py',
    'best_model.ckpt': f'{OMICSFM}/reference/best_model.ckpt',
    'gene_mapping.csv': f'{OMICSFM}/gene_mapping.csv',
    **{f'{modality}{suffix}': f'{BENCHMARK}/{modality}{suffix}'
       for modality in ('proteomics', 'phosphoproteomics')
       for suffix in ('.npy', '_keys.csv', '_features.json')},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('data/cache'))
    parser.add_argument('--attribution-only', action='store_true',
                        help='Add integrated-gradients inputs to an existing cache')
    args = parser.parse_args()
    block_pdac_paths(args.source / 'data')
    inputs = ATTRIBUTION_INPUTS if args.attribution_only else INPUTS
    destination = args.cache / 'attribution' if args.attribution_only else args.cache
    if args.attribution_only and not (args.cache / 'manifest.json').is_file():
        parser.error('Set up the base cache before adding attribution inputs')
    for original in inputs.values():
        if not (args.source / original).is_file():
            parser.error(f'Missing source artifact {original}')
    if destination.exists():
        parser.error(f'Cache already exists: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        staging = Path(scratch) / 'cache'
        staging.mkdir()
        manifest = {}
        for relative, original in inputs.items():
            target = staging / relative
            target.parent.mkdir(exist_ok=True)
            copyfile(args.source / original, target)
            with target.open('rb') as stream:
                manifest[relative] = dict(source=original, sha256=hashlib.file_digest(stream, 'sha256').hexdigest())
        if not args.attribution_only:
            labels, *_ = load_cache(staging)
            features(labels, staging / 'clinical.csv')
            load_grade(labels, staging / 'clinical.csv')
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        staging.rename(destination)


if __name__ == '__main__':
    main()
