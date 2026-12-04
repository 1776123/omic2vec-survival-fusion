"""Integrated gradients over observed OmicsFM rank embeddings."""
from collections import defaultdict

import numpy as np
import torch

from .omicsfm import load_fm, rank_tokens


def molecular_ig(data, row, reference, slopes, steps, top, assets):
    """Integrate on observed rank embeddings, holding token IDs and contexts fixed."""
    encoder, keep, token_ids = load_fm(data.features, assets)
    encoder.requires_grad_(False)
    sample = data.labels.iloc[row]
    contexts = rank_tokens(data.X[row, keep], token_ids, 20261023,
                                f'{sample.Cancer_Type}/{sample.Patient_ID}')
    names = dict(zip(token_ids, (data.features[i].split('::', 1)[-1] for i in keep)))
    weights = torch.tensor(np.column_stack(slopes), dtype=torch.float32)
    nodes, quadrature = np.polynomial.legendre.leggauss(steps)
    by_token = defaultdict(lambda: np.zeros(len(slopes)))
    differences = np.zeros(len(slopes))
    for index, (ids, bins) in enumerate(contexts):
        batch = dict(role=torch.ones((1, len(ids)+1), dtype=torch.long),
                     feature_ids=torch.tensor(np.r_[0, ids])[None, :, None],
                     bin_values=torch.tensor(np.r_[0, bins])[None, :])
        ref_bins = torch.full_like(batch['bin_values'], 5)
        ref_bins[:, 0] = 0
        observed = encoder.bin_emb(batch['bin_values'])
        baseline = encoder.bin_emb(ref_bins)
        delta = observed - baseline

        def forward(value):
            hook = encoder.bin_emb.register_forward_hook(lambda module, args, output: value)
            try:
                return encoder(batch)['sst_emb']
            finally:
                hook.remove()

        with torch.no_grad():
            actual = forward(observed)
            np.testing.assert_allclose(actual[0].numpy(), reference[index], atol=8e-5, rtol=3e-4)
            differences += ((actual - forward(baseline)) @ weights)[0].numpy() / len(contexts)
        integral = torch.zeros((*delta.shape, len(slopes)))
        for node, weight in zip(nodes, quadrature):
            point = (baseline + ((node+1)/2)*delta).requires_grad_(True)
            projected = forward(point) @ weights
            for column in range(len(slopes)):
                grad, = torch.autograd.grad(projected[0, column], point,
                                            retain_graph=column+1 < len(slopes))
                integral[..., column] += (weight/2)*grad
        contributions = (delta[..., None]*integral).sum(dim=2)[0, 1:].numpy()
        for token, contribution in zip(ids, contributions):
            by_token[token] += contribution / len(contexts)
        print(f'Integrated gradients context {index+1}/{len(contexts)}', flush=True)

    results = []
    for column, difference in enumerate(differences):
        ranked = sorted(((names[token], float(value[column])) for token, value in by_token.items()),
                        key=lambda item: (-abs(item[1]), item[0]))
        total = sum(value for _, value in ranked)
        leading = [dict(gene=gene, delta_log_risk=value)
                   for gene, value in ranked[:top] if value != 0]
        accepted = abs(total-difference) <= .001 + .01*abs(difference)
        results.append(dict(delta_log_risk=float(difference), integrated_sum=total,
                            completeness_residual=float(difference-total),
                            completeness_pass=bool(accepted),
                            top_genes=leading if accepted else []))
    return results
