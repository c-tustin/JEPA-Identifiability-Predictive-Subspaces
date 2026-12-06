"""Reopen every selected forecast checkpoint and independently replay its metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_readouts import (FEATURES, STUDY, JEPA, Forecaster, encode, fetch, metrics, predict,
                          prepare, probe, read_rows, sha, save_json)


def audit(directory, pilot_override=None, data_override=None):
    result = json.loads((directory / 'metrics.json').read_text())
    pilot_path = pilot_override or Path(result['config']['pilot'])
    pilot = json.loads((pilot_path / 'metrics.json').read_text())
    if sha(pilot_path / 'metrics.json') != result['pilot_metrics_sha256']:
        raise ValueError('Pilot metrics changed')
    for name, expected in pilot['source_sha256'].items():
        if sha(pilot_path / 'source' / name) != expected:
            raise ValueError(f'Pilot source snapshot changed: {name}')
    for name, expected in result['source_sha256'].items():
        if sha(directory / 'source' / name) != expected:
            raise ValueError(f'Source snapshot changed: {name}')
    split, metadata = prepare(*read_rows(fetch(data_override or STUDY / 'data/beijing.csv')), pilot['config']['horizon'])
    if metadata != result['data']:
        raise ValueError('Preprocessing changed')
    torch.set_num_threads(2)
    predictions = np.load(directory / 'predictions.npz')
    np.testing.assert_array_equal(predictions['truth'], split['test']['pm_next'])
    np.testing.assert_array_equal(predictions['times'], split['test']['times'])
    for row in result['runs']:
        path = directory / (row['tag'] + '.pt')
        if sha(path) != row['checkpoint_sha256']:
            raise ValueError(f'Forecast checkpoint changed: {path}')
        saved = torch.load(path, map_location='cpu', weights_only=False)
        assert saved['selected'] == row['selected']
        state = saved['state']
        encoder = None
        features = {k: v['x'].astype(float) for k, v in split.items()}
        if row['kind'] in ['random', 'supervised', 'frozen']:
            torch.manual_seed(row['seed'])
            base = JEPA(len(FEATURES), row['dim'], len(FEATURES) - 1).eval()
            if row['kind'] == 'frozen':
                provenance = row['pilot_checkpoint']
                original = pilot_path / Path(provenance['path']).name
                if sha(original) != provenance['sha256']:
                    raise ValueError(f'Pilot checkpoint changed: {original}')
                base.load_state_dict(torch.load(original, map_location='cpu', weights_only=False)['model'])
            if row['kind'] == 'supervised':
                encoder = base.encoder
            else:
                features = encode(base, split)
            if row['kind'] == 'frozen':
                ridge, ridge_predictions = probe(features, {k: v['pm_next'] for k, v in split.items()})
                np.testing.assert_allclose(ridge_predictions[:, 0], predictions[row['tag'] + '_ridge'],
                                           rtol=1e-10, atol=1e-10)
                for name in ['rmse', 'mae', 'r2', 'alpha']:
                    np.testing.assert_allclose(ridge[name], row['pilot_checkpoint']['ridge'][name],
                                               rtol=1e-10, atol=1e-10)
        model = Forecaster(len(state['mean']), state['mean'], state['scale'], state['target_mean'],
                           state['target_scale'], row['seed'], encoder)
        model.load_state_dict(state)
        scores = {k: predict(model, value) for k, value in features.items()}
        np.testing.assert_array_equal(scores['test'], predictions[row['tag'] + '_mlp'])
        for key in split:
            reproduced = metrics(split[key]['pm_next'], scores[key])
            for metric, value in reproduced.items():
                np.testing.assert_allclose(value, row['metrics'][key][metric], rtol=1e-10, atol=1e-10)
        candidates = [(point['mse'], curve['lr'], curve['weight_decay'], point['step'])
                      for curve in row['validation_curves'] for point in curve['validation']]
        best = min(candidates, key=lambda item: item[0])
        selected = row['selected']
        assert best == (selected['val_mse'], selected['lr'], selected['weight_decay'], selected['step'])
        np.testing.assert_allclose(selected['val_mse'], row['metrics']['val']['rmse']**2, rtol=1e-10)
    report = dict(checkpoints_verified=len(result['runs']), prediction_replay='exact',
                  split_metrics_replayed=True, validation_minima_verified=True,
                  source_hashes_verified=True, pilot_hashes_verified=True,
                  ridge_predictions_replayed=sum(r['kind'] == 'frozen' for r in result['runs']),
                  audit_source_sha256=sha(__file__),
                  metrics_sha256=sha(directory / 'metrics.json'),
                  predictions_sha256=sha(directory / 'predictions.npz'))
    save_json(directory / 'VALIDATION.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--data', type=Path)
    args = parser.parse_args()
    audit(args.output, args.pilot, args.data)
