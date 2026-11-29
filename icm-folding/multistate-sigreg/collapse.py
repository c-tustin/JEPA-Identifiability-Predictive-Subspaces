"""Exploratory (not pre-registered): effective dimensionality of each embedding over the uniform state grid.

Participation ratio PR = (sum λ)^2 / sum λ^2 of the code covariance over the 41 × 25 (log d, b) grid; PR ranges from 1
(a line) to D. Also reports seed-median downstream values and paired ordinary-vs-weighted planning counts, since seed 3
dominates some skew-db means. Writes output/exploratory_collapse.json.
From the workspace root: python3 icm-folding/multistate-sigreg/collapse.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('multistate_run', HERE/'run.py')
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def main():
    dg = torch.exp(torch.linspace(0, np.log(16), 41, dtype=torch.float64))
    bg = torch.linspace(-M.BMAX, M.BMAX, 25, dtype=torch.float64)
    D_, B_ = torch.meshgrid(dg, bg, indexing='ij')
    x = M.sensor(D_.flatten(), B_.flatten())
    cells = json.loads((M.OUT/'summary.json').read_text())['cells']
    out = {}
    for c in M.CONDITIONS:
        for a in M.ARMS:
            for d in M.DIMS:
                prs = []
                for s in M.SEEDS:
                    model = M.MD.EncoderD(d)
                    model.load_state_dict(M.trials.load(M.OUT/'runs'/f'{c}-{a}-d{d}-{s}.pt')['model'])
                    with torch.no_grad():
                        f = model.double()(x)
                    lam = torch.linalg.eigvalsh(torch.cov(f.T).reshape(d, d)).clamp_min(0).numpy()
                    prs.append(float(lam.sum()**2/max((lam**2).sum(), 1e-300)))
                rows = [cells[f'{c}/{a}/d{d}/{s}'] for s in M.SEEDS]
                out[f'{c}/{a}/d{d}'] = dict(participation_ratio=prs, pr_median=float(np.median(prs)),
                                            **{f'median_{k}': float(np.median([r[k] for r in rows]))
                                               for k in ('aliased_native_mass', 'next_obs', 'standard_shared', 'near_shared')})
    paired = {}
    for c in M.CONDITIONS:
        for d in M.DIMS:
            for k in ('standard_shared', 'near_shared', 'next_obs'):
                o = [cells[f'{c}/ordinary/d{d}/{s}'][k] for s in M.SEEDS]
                w = [cells[f'{c}/weighted/d{d}/{s}'][k] for s in M.SEEDS]
                paired[f'{c}/d{d}/{k}'] = int(sum(b < a for a, b in zip(o, w)))
    out['paired_weighted_better_of_5'] = paired
    (M.OUT/'exploratory_collapse.json').write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if k != 'paired_weighted_better_of_5':
            print(k, 'PR', [round(p, 2) for p in v['participation_ratio']], {kk: round(vv, 4) for kk, vv in v.items() if kk.startswith('median')})


if __name__ == '__main__':
    main()
