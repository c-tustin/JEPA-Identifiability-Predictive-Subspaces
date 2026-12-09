"""Training-only feasibility audit; no JEPA training or real-weather causal claim.

Axes: present pollution P, present weather W, future pollution R, future weather V.
Preserve (P,W,V) and (P,R,V), and change only how W and R couple given (P,V).
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from data import fetch, prepare, read_rows


def marginal(table, axes):
    return table.sum(axis=tuple(i for i in range(table.ndim) if i not in axes))


def entropy(table):
    positive = np.asarray(table)[np.asarray(table) > 0]
    return float(-np.sum(positive * np.log2(positive)))


def mi(table, left, right):
    return entropy(marginal(table, left)) + entropy(marginal(table, right)) - entropy(table)


def metrics(table):
    return dict(
        pollution_self_mi=mi(marginal(table, (0, 2)), (0,), (1,)),
        weather_self_mi=mi(marginal(table, (1, 3)), (0,), (1,)),
        joint_predictive_mi=mi(table, (0, 1), (2, 3)),
        weather_to_pollution_given_current_pollution=(
            entropy(marginal(table, (0, 1))) + entropy(marginal(table, (0, 2)))
            - entropy(marginal(table, (0,))) - entropy(marginal(table, (0, 1, 2)))),
        weather_to_pollution_given_current_pollution_and_future_weather=(
            entropy(marginal(table, (0, 1, 3))) + entropy(marginal(table, (0, 2, 3)))
            - entropy(marginal(table, (0, 3))) - entropy(table)),
        pollution_to_weather_given_current_weather=(
            entropy(marginal(table, (0, 1))) + entropy(marginal(table, (1, 3)))
            - entropy(marginal(table, (1,))) - entropy(marginal(table, (0, 1, 3)))),
        current_joint_entropy=entropy(marginal(table, (0, 1))))


def couple(table, reverse=False):
    """Independent and rank-aligned couplings within each fixed (P,V) stratum."""
    neutral, linked = np.zeros_like(table), np.zeros_like(table)
    for p in range(table.shape[0]):
        for v in range(table.shape[3]):
            original = table[p, :, :, v]
            rows, cols = original.sum(1), original.sum(0)
            mass = rows.sum()
            if mass == 0:
                continue
            neutral[p, :, :, v] = np.outer(rows, cols) / mass
            rows, cols = rows.copy(), cols.copy()
            for w in range(len(rows)):
                for r in (range(len(cols)-1, -1, -1) if reverse else range(len(cols))):
                    amount = min(rows[w], cols[r])
                    linked[p, w, r, v] += amount
                    rows[w] -= amount
                    cols[r] -= amount
    return neutral, linked


def purity(table):
    """Bayes-optimal next-one-hot-code squared-error purity, current rows first."""
    current = table.sum(1)
    return float(np.sum(table**2 / np.maximum(current[:, None], 1e-30)))


def competitor(temperature, neutral, linked):
    """Fix an independent temperature competitor using training-table MI only."""
    temp_pair = marginal(temperature, (1, 3))
    independent = np.outer(temp_pair.sum(1), temp_pair.sum(0))
    pollution_pair = marginal(neutral, (0, 2))
    p_information = mi(pollution_pair, (0,), (1,))
    target = (metrics(neutral)['joint_predictive_mi'] + metrics(linked)['joint_predictive_mi']) / 2
    target_c = target - p_information
    if not 0 < target_c < mi(temp_pair, (0,), (1,)):
        raise ValueError('Temperature cannot provide an intermediate competitor')
    low, high = 0., 1.
    for _ in range(60):
        alpha = (low + high) / 2
        candidate = (1-alpha)*independent + alpha*temp_pair
        if mi(candidate, (0,), (1,)) < target_c:
            low = alpha
        else:
            high = alpha
    alpha = (low + high) / 2
    pair = (1-alpha)*independent + alpha*temp_pair
    rows = []
    for q in [0., .25, .5, .75, 1.]:
        t = (1-q)*neutral + q*linked
        rows.append(dict(q=q, pw_information=metrics(t)['joint_predictive_mi'],
                         pc_information=p_information+mi(pair, (0,), (1,)),
                         wc_information=metrics(t)['weather_self_mi']+mi(pair, (0,), (1,)),
                         pw_onehot_bayes_mse=1-purity(t.reshape(16, 16)),
                         pc_onehot_bayes_mse=1-purity(pollution_pair)*purity(pair)))
    return pair, dict(temperature_empirical_weight=alpha, target_pc_information=target,
                      note='Independent temperature copy; fixed across q. Whole-pair code references, not trained models or SIGReg losses.',
                      pair_references=rows)


def main():
    raw, times = read_rows(fetch(ROOT.parent / 'data/beijing.csv'))
    split, metadata = prepare(raw, times, 6)
    # Inspect only training endpoints; no validation/test response or feature choice.
    a, b = split['train']['indices'], split['train']['end_indices']
    cuts_p = np.quantile(raw[a, 0], [.25, .5, .75])
    p = np.digitize(raw[:, 0], cuts_p)
    candidates = {'dewpoint': 1, 'temperature': 2, 'pressure': 3, 'cumulative_wind': 4,
                  'wind_direction': None}
    report = dict(status='training-only distribution feasibility; no neural runs',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  csv_sha256=metadata['csv_sha256'], horizon_hours=6,
                  train_pairs=len(a), pollution_bin_cuts=cuts_p.tolist(), candidates={})
    arrays = {}
    for name, column in candidates.items():
        if column is None:
            w = raw[:, 7:].argmax(1)
            cuts = None
        else:
            cuts = np.quantile(raw[a, column], [.25, .5, .75])
            w = np.digitize(raw[:, column], cuts)
        table = np.zeros((4, 4, 4, 4))
        np.add.at(table, (p[a], w[a], p[b], w[b]), 1 / len(a))
        entry = dict(weather_bin_cuts=None if cuts is None else cuts.tolist(),
                     empirical=metrics(table), orientations={})
        for direction, reverse in [('aligned', False), ('reversed', True)]:
            neutral, linked = couple(table, reverse)
            doses = []
            for q in [0., .25, .5, .75, 1.]:
                mixed = (1-q) * neutral + q * linked
                error = max(np.abs(marginal(mixed, axes) - marginal(table, axes)).max()
                            for axes in [(0, 1, 3), (0, 2, 3)])
                if error > 1e-12:
                    raise AssertionError((name, q, error))
                m = metrics(mixed)
                # Exact identity: joint MI gain equals the introduced conditional link.
                delta = m['joint_predictive_mi'] - metrics(neutral)['joint_predictive_mi']
                np.testing.assert_allclose(delta,
                    m['weather_to_pollution_given_current_pollution_and_future_weather'], atol=1e-12)
                doses.append(dict(q=q, max_fixed_margin_error=float(error), **m))
            entry['orientations'][direction] = doses
            arrays[f'{name}_{direction}_neutral'] = neutral
            arrays[f'{name}_{direction}_linked'] = linked
        report['candidates'][name] = entry
        doses = entry['orientations']['aligned']
        print(name, 'self MI',round(doses[0]['weather_self_mi'],3),
              'joint MI',*[round(doses[i]['joint_predictive_mi'],3) for i in [0,-1]],
              'forward CMI',*[round(doses[i]['weather_to_pollution_given_current_pollution'],3) for i in [0,-1]])
    pair, report['fixed_competitor'] = competitor(
        arrays['temperature_aligned_neutral'], arrays['wind_direction_aligned_neutral'],
        arrays['wind_direction_aligned_linked'])
    arrays['fixed_temperature_competitor'] = pair
    # Numeric evidence rather than trained-model checkpoints; intentionally tracked.
    (ROOT / 'feasibility.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(ROOT / 'couplings.npz', **arrays)


if __name__ == '__main__':
    main()
