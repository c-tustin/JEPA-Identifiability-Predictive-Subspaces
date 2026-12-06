"""Independent final-state and frozen-layer checks for block_response.py."""
import json
from pathlib import Path
import block_response as A
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R, B, torch, np = A.R, A.B, A.torch, A.np


def main():
    torch.set_num_threads(1)
    setup = A.K.D.setup(); ds, c = setup[:2]; x, d = A.K.atoms(ds)
    lock = json.loads((A.OUT/'PREDICTIONS.json').read_text())
    assert lock['dependencies'] == A.dependencies()
    rows, hashes, initial_curves = [], {}, {}
    grid = torch.linspace(0, np.log(16.), 20001, dtype=torch.float64)
    gx = B.sensor(grid.exp(), c)
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex=True)
    for li, law in enumerate(A.Q.LAWS):
        _, _, measure = A.prepare(law, setup, x)
        for si, seed in enumerate(A.INITS):
            initial = A.G.initial(c, seed)
            for arm in A.ARMS:
                path = A.OUT/'runs'/f'{law}-{arm}-i{seed}.pt'
                saved = R.trials.load(path); identity = saved['identity']
                assert identity['dependencies'] == A.dependencies()
                assert identity['predictions_hash'] == R.digest((A.OUT/'PREDICTIONS.json').read_bytes())
                assert identity['initial_hash'] == R.state_hash(initial) == R.state_hash(saved['initial'])
                assert all(identity[k] == v for k, v in measure.items())
                assert [f['step'] for f in saved['frames']] == list(A.SNAPSHOTS)
                assert R.state_hash(saved['frames'][0]['model']) == R.state_hash(initial)
                assert R.state_hash(saved['frames'][-1]['model']) == R.state_hash(saved['model'])
                trainable = [k for k in initial if int(k.split('.')[1]) in A.ARMS[arm]]
                assert identity['trainable'] == trainable
                frozen_error = max([float((saved['model'][k]-v).abs().max()) for k, v in initial.items()
                                    if k not in trainable] or [0.])
                assert frozen_error == 0.
                for frame in saved['frames']:
                    assert all(torch.equal(frame['model'][k], v) for k, v in initial.items() if k not in trainable)
                model = B.Encoder(); model.load_state_dict(saved['model'])
                geometry = R.geometry(model, c, 20001)
                assert geometry == saved['geometry']
                if arm == 'all':
                    reference = R.trials.load(A.Q.OUT/'runs'/f'{law}-both-i{seed}.pt')
                    assert R.state_hash(saved['model']) == R.state_hash(reference['model'])
                model = model.double()
                with torch.no_grad():
                    yy = model(gx).numpy()
                    model.load_state_dict(initial)
                    start = model(gx).numpy()
                if seed in initial_curves: assert np.array_equal(start, initial_curves[seed])
                else: initial_curves[seed] = start
                axes[li, si].plot(grid.exp().numpy(), yy, label=arm)
                axes[li, si].set_title(f'{law}, initialization {seed}')
                rows.append(dict(law=law, init=seed, arm=arm, **geometry,
                                 junction_fold=geometry['backward_fraction'] > .1,
                                 frozen_parameter_max_error=frozen_error))
                hashes[path.name] = R.digest(path.read_bytes())
    groups = []
    for arm in A.ARMS:
        rs = [r for r in rows if r['arm'] == arm]
        groups.append(dict(arm=arm, cases=len(rs), any_turn=sum(r['folded'] for r in rs),
                           material=sum(r['material_fold'] for r in rs),
                           junction=sum(r['junction_fold'] for r in rs)))
    predictions = dict(readout=next(g['junction'] for g in groups if g['arm']=='readout') >= 5,
                       hidden=next(g['junction'] for g in groups if g['arm']=='hidden') <= 1)
    summary = dict(completed=len(rows), groups=groups, predictions_held=predictions, rows=rows)
    R.trials.atomic_json(A.OUT/'summary.json', summary)
    R.trials.atomic_json(A.OUT/'verification.json', dict(passed=True, checkpoints=len(rows),
        dense_reload_exact=True, frozen_parameters_exact=True, all_six_baseline_replays_bit_exact=True,
        initial_functions_identical_across_arms=True, final_hashes=hashes,
        source_hashes={str(s): v['source_hash'] for s, v in ds.items()},
        report_hash=R.digest(Path(__file__).read_bytes())))
    axes[0, 0].legend(fontsize=8)
    for ax in axes.flat: ax.set_xscale('log'); ax.set_xlabel('distance'); ax.set_ylabel('scalar code')
    fig.tight_layout(); fig.savefig(A.OUT/'layer_freezing.png', dpi=160); plt.close(fig)
    lines = ['# Layer freezing under block-level SIGReg pressure', '',
             'December 6, 2026. All 42 fits passed dense reload and provenance checks. The six all-parameter controls reproduce the previous both-rigid checkpoints bit for bit. All frozen parameters remain exactly at their initial values in every saved intermediate and final state. The starting function is identical across arms.', '',
             '| Trainable parameters | Any turn / 6 | Material (>0.001) / 6 | Junction (>0.1) / 6 |',
             '| --- | ---: | ---: | ---: |']
    for g in groups:
        lines.append(f"| {g['arm']} | {g['any_turn']} | {g['material']} | {g['junction']} |")
    lines += ['', f"Predeclared readout-only prediction held: **{predictions['readout']}**. Hidden-only prediction held: **{predictions['hidden']}**.", '',
              'Layer freezing changes the trainable parameters for both SIGReg and alignment. These interventions establish sufficiency or failure within the tested architecture and 4,000-update budget; they do not prove a unique cause, a global impossibility, or injectivity between grid points. Small turns and large junction folds are reported separately. The input laws are historical pooled-source interventions.', '',
              '[Measurements](summary.json) · [Audit](verification.json) · [Curves](layer_freezing.png)', '']
    (A.OUT/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(dict(groups=groups, predictions_held=predictions), indent=2))


if __name__ == '__main__': main()
