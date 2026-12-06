"""Validation-selected nonlinear forecast readers; see PROTOCOL.md."""
import argparse
import ast
import copy
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
sys.path.insert(0, str(STUDY))
from data import FEATURES, fetch, prepare, read_rows
from models import JEPA
from run import encode, probe


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Forecaster(nn.Module):
    def __init__(self, dimension, mean, scale, target_mean, target_scale, seed, encoder=None):
        super().__init__()
        self.encoder = nn.Identity() if encoder is None else encoder
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer('target_mean', torch.tensor(float(target_mean), dtype=torch.float32))
        self.register_buffer('target_scale', torch.tensor(float(target_scale), dtype=torch.float32))
        torch.manual_seed(seed + 30000)
        self.head = nn.Sequential(nn.Linear(dimension, 64), nn.GELU(), nn.Linear(64, 64),
                                  nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.head((self.encoder(x) - self.mean) / self.scale).squeeze(-1)

    def physical(self, x):
        return self(x) * self.target_scale + self.target_mean


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model.physical(part) for part in
                      torch.as_tensor(x, dtype=torch.float32).split(2048)]).numpy().astype(float)


def metrics(truth, prediction):
    error = prediction - truth
    return dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))),
                r2=float(1 - np.mean(error**2) / max(np.var(truth), 1e-12)))


def select_model(features, targets, seed, *, steps=1500, interval=250, batch=256,
                 rates=(.001, .0003), decays=(0., .01), encoder=None):
    """Only train/val arrays enter optimization and selection; test stays outside."""
    train_x = torch.as_tensor(features['train'], dtype=torch.float32)
    with torch.no_grad():
        initial = train_x if encoder is None else encoder(train_x)
    mean = initial.mean(0).numpy()
    scale = np.maximum(initial.std(0, unbiased=False).numpy(), 1e-6)
    ym, ys = targets['train'].mean(), max(targets['train'].std(), 1e-6)
    y = torch.as_tensor((targets['train'] - ym) / ys, dtype=torch.float32)
    best_error, best_model, selected, curves = float('inf'), None, None, []
    for lr in rates:
        for decay in decays:
            model = Forecaster(len(mean), mean, scale, ym, ys, seed, copy.deepcopy(encoder))
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
            generator = torch.Generator().manual_seed(seed + 10000)
            curve = dict(lr=lr, weight_decay=decay, validation=[])
            for step in range(1, steps + 1):
                model.train()
                indices = torch.randint(len(train_x), (batch,), generator=generator)
                loss = (model(train_x[indices]) - y[indices]).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite reader loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                if step == 1 or step % interval == 0 or step == steps:
                    error = float(np.mean((predict(model, features['val']) - targets['val'])**2))
                    curve['validation'].append(dict(step=step, mse=error))
                    if error < best_error:
                        best_error, best_model = error, copy.deepcopy(model)
                        selected = dict(lr=lr, weight_decay=decay, step=step, val_mse=error)
            curves.append(curve)
    return best_model, selected, curves


def block_interval(times, a, b, days=7, repeats=2000):
    """RMSE(a)-RMSE(b), paired calendar-block bootstrap of seed-mean errors."""
    dates = np.asarray(times, dtype='datetime64[D]').astype(int)
    _, groups = np.unique((dates - dates.min()) // days, return_inverse=True)
    counts = np.bincount(groups)
    sums_a = np.bincount(groups, weights=np.asarray(a))
    sums_b = np.bincount(groups, weights=np.asarray(b))
    draws = np.random.default_rng(9107).integers(len(counts), size=(repeats, len(counts)))
    n = counts[draws].sum(1)
    delta = np.sqrt(sums_a[draws].sum(1) / n) - np.sqrt(sums_b[draws].sum(1) / n)
    return dict(days=days, blocks=len(counts), repeats=repeats,
                rmse_gain=float(np.sqrt(np.mean(a)) - np.sqrt(np.mean(b))),
                interval95=np.quantile(delta, [.025, .975]).tolist())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=STUDY / 'output-pilot')
    parser.add_argument('--data', type=Path, default=STUDY / 'data/beijing.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'output-full')
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--interval', type=int, default=250)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    if args.steps < 1 or args.interval < 1 or not set(args.seeds) <= {0, 1, 2}:
        parser.error('Invalid steps, interval or seeds')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    pilot = json.loads((args.pilot / 'metrics.json').read_text())
    for name, expected in pilot['source_sha256'].items():
        if sha(args.pilot / 'source' / name) != expected:
            raise ValueError(f'Pilot source mismatch: {name}')
    # Do not silently apply an altered local encoder/data definition to old weights.
    for name in ['data.py', 'models.py']:
        if sha(STUDY / name) != pilot['source_sha256'][name]:
            raise ValueError(f'Pilot evaluation source changed: {name}')
    # The pilot runner later acquired source archiving and dynamic plot labels.
    # Check the actual evaluation functions, allowing those unrelated additions.
    def functions(path):
        return {node.name: ast.dump(node, include_attributes=False)
                for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)}
    original = functions(args.pilot / 'source/run.py')
    current = functions(STUDY / 'run.py')
    for name in ['encode', 'probe', 'ridge_fit', 'ridge_predict']:
        if current[name] != original[name]:
            raise ValueError(f'Pilot evaluation function changed: {name}')
    split, metadata = prepare(*read_rows(fetch(args.data)), pilot['config']['horizon'])
    if metadata != pilot['data']:
        raise ValueError('Pilot preprocessing/data mismatch')
    targets = {k: v['pm_next'] for k, v in split.items()}
    result = dict(config=dict(steps=args.steps, interval=args.interval, seeds=args.seeds,
                              batch=256, rates=[.001, .0003], decays=[0., .01], threads=2,
                              pilot=str(args.pilot.resolve()), data_path=str(args.data.resolve())), data=metadata,
                  exploratory=True, pilot_metrics_sha256=sha(args.pilot / 'metrics.json'),
                  protocol_sha256=sha(ROOT / 'PROTOCOL.md'), source_sha256={}, runs=[], comparisons=[],
                  runtime=dict(python=platform.python_version(), torch=torch.__version__,
                               numpy=np.__version__, platform=platform.platform()))
    source = args.output / 'source'
    source.mkdir()
    for path in [*ROOT.glob('*.py'), ROOT / 'PROTOCOL.md', STUDY / 'data.py', STUDY / 'models.py', STUDY / 'run.py']:
        (source / path.name).write_bytes(path.read_bytes())
        result['source_sha256'][path.name] = sha(path)
    save_json(args.output / 'protocol.json', {k: v for k, v in result.items() if k not in ['runs', 'comparisons']})
    predictions = dict(truth=targets['test'], times=split['test']['times'])
    raw = {k: v['x'].astype(float) for k, v in split.items()}
    jobs = []
    for seed in args.seeds:
        jobs.append((f'full_input_seed{seed}', 'full_input', None, seed, raw, None, None, None))
        for dim in pilot['config']['latent_dims']:
            torch.manual_seed(seed)
            base = JEPA(len(FEATURES), dim, len(FEATURES) - 1).eval()
            jobs.append((f'supervised_k{dim}_seed{seed}', 'supervised', dim, seed, raw,
                         copy.deepcopy(base.encoder), None, None))
            jobs.append((f'random_k{dim}_seed{seed}', 'random', dim, seed, encode(base, split), None, None, None))
    for row in pilot['runs']:
        if row['seed'] not in args.seeds:
            continue
        path = args.pilot / (row['tag'] + '.pt')
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        base = JEPA(len(FEATURES), row['latent_dim'], len(FEATURES) - 1).eval()
        base.load_state_dict(checkpoint['model'])
        features = encode(base, split)
        ridge, prediction = probe(features, targets)
        for name in ['rmse', 'mae', 'r2', 'alpha']:
            np.testing.assert_allclose(ridge[name], row['forecast'][name], rtol=1e-7, atol=1e-8)
        predictions[row['tag'] + '_ridge'] = prediction[:, 0]
        jobs.append((row['tag'], 'frozen', row['latent_dim'], row['seed'], features, None,
                     dict(path=str(path.resolve()), sha256=sha(path), ridge=ridge), row['mode']))
    # Training/selection is structurally isolated from all test arrays and labels.
    for tag, kind, dim, seed, features, encoder, provenance, mode in jobs:
        started = time.perf_counter()
        model, selected, curves = select_model(
            {k: features[k] for k in ['train', 'val']},
            {k: targets[k] for k in ['train', 'val']}, seed,
            steps=args.steps, interval=args.interval, encoder=encoder)
        model.eval()
        forecasts = {k: predict(model, features[k]) for k in split}
        state_path = args.output / (tag + '.pt')
        # Explicit affine buffers and optional supervised encoder are part of state.
        torch.save(dict(state=model.state_dict(), kind=kind, dim=dim, seed=seed,
                        input_dim=features['train'].shape[1], selected=selected,
                        pilot_checkpoint=provenance), state_path)
        saved = torch.load(state_path, map_location='cpu', weights_only=False)
        reopened = Forecaster(len(model.mean), model.mean, model.scale,
                              model.target_mean, model.target_scale, seed, copy.deepcopy(encoder))
        reopened.load_state_dict(saved['state'])
        np.testing.assert_array_equal(predict(reopened, features['test']), forecasts['test'])
        predictions[tag + '_mlp'] = forecasts['test']
        monthly = split['test']['times'].astype('datetime64[M]').astype(str)
        entry = dict(tag=tag, kind=kind, dim=dim, seed=seed, mode=mode, selected=selected,
                     validation_curves=curves, pilot_checkpoint=provenance,
                     checkpoint_sha256=sha(state_path),
                     metrics={k: metrics(targets[k], forecasts[k]) for k in split},
                     monthly_rmse={m: metrics(targets['test'][monthly == m], forecasts['test'][monthly == m])['rmse']
                                   for m in np.unique(monthly)},
                     parameters=sum(p.numel() for p in model.parameters()),
                     elapsed_seconds=time.perf_counter() - started)
        result['runs'].append(entry)
        save_json(args.output / 'metrics.json', result)
        print(json.dumps(dict(tag=tag, selected=selected, test=entry['metrics']['test'],
                              elapsed=entry['elapsed_seconds'])), flush=True)
    np.savez_compressed(args.output / 'predictions.npz', **predictions)
    truth = targets['test']
    for dim in pilot['config']['latent_dims']:
        for mode in pilot['config']['modes']:
            tags = [f'k{dim}_{mode}_seed{s}' for s in args.seeds]
            frozen = np.mean([(predictions[t + '_mlp'] - truth)**2 for t in tags], axis=0)
            ridge = np.mean([(predictions[t + '_ridge'] - truth)**2 for t in tags], axis=0)
            supervised = np.mean([(predictions[f'supervised_k{dim}_seed{s}_mlp'] - truth)**2
                                  for s in args.seeds], axis=0)
            for label, a, b in [('ridge_minus_frozen_mlp', ridge, frozen),
                                ('frozen_mlp_minus_supervised', frozen, supervised)]:
                result['comparisons'].append(dict(dim=dim, mode=mode, contrast=label,
                    blocks=[block_interval(split['test']['times'], a, b, days=d) for d in [1, 7, 28]]))
    save_json(args.output / 'metrics.json', result)
    write_summary(result, args.output)


def write_summary(result, directory):
    rows = result['runs']
    lines = ['# Nonlinear frozen readers and matched supervised forecasts', '',
             'Exploratory reuse of the inspected 2014 test year. RMSE in μg/m³; mean ± sample SD across paired seeds.', '',
             '| Model | k | Condition | Test RMSE | Validation RMSE |',
             '| --- | ---: | --- | ---: | ---: |']
    groups = dict.fromkeys((r['kind'], r['dim'], r['mode']) for r in rows)
    for kind, dim, mode in groups:
        group = [r for r in rows if (r['kind'], r['dim'], r['mode']) == (kind, dim, mode)]
        test = [r['metrics']['test']['rmse'] for r in group]
        val = [r['metrics']['val']['rmse'] for r in group]
        lines.append(f'| {kind} | {dim or "—"} | {mode or "—"} | {np.mean(test):.2f} ± {np.std(test, ddof=1) if len(test)>1 else 0:.2f} | {np.mean(val):.2f} |')
    lines += ['', 'Positive gain favors the nonlinear reader / supervised model respectively.', '',
              '| k | Condition | Contrast | RMSE gain | 7-day block 95% interval |',
              '| ---: | --- | --- | ---: | --- |']
    for row in result['comparisons']:
        block = row['blocks'][1]
        lo, hi = block['interval95']
        lines.append(f'| {row["dim"]} | {row["mode"]} | {row["contrast"]} | {block["rmse_gain"]:.2f} | [{lo:.2f}, {hi:.2f}] |')
    lines += ['', 'Block intervals resample seed-averaged squared errors, conditional on fitted models and 2014. '
              'They exclude training uncertainty and other years/stations. See metrics.json for 1/28-day sensitivity, '
              'all validation curves, selected checkpoints, monthly errors and hashes.', '',
              'The supervised controls optimize the encoder with forecast labels; frozen JEPA encoders do not. '
              'Remaining gaps do not prove information loss or verify the predictive-closure theorem.']
    (directory / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
