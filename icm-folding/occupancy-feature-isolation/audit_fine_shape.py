"""Reload/provenance/corner audits of the previously completed fine-shape tests."""
import itertools
import json
from pathlib import Path
import deep_shape as E
import shoulder as H

R, torch = E.R, E.torch


def main():
    torch.set_num_threads(1)
    ds, c, initial, ix, u, *_ = E.F.setup()
    for module, proto in [(E, 'DEEP_SHAPE_PROTOCOL.md'), (H, 'SHOULDER_PROTOCOL.md')]:
        rows, hashes = [], {}
        for bits in itertools.product((0, 1), repeat=3):
            name = ''.join(map(str, bits)); path = module.OUT/'runs'/f'{name}.pt'
            saved = R.trials.load(path); identity = saved['identity']
            x, ids, spec = module.distribution(bits, ds, u)
            assert identity['initial_hash'] == R.state_hash(initial) == R.state_hash(saved['initial'])
            assert identity['index_hash'] == R.digest(ids.numpy().tobytes())
            assert identity['code_hash'] == R.digest(Path(module.__file__).read_bytes())
            assert identity['protocol_hash'] == R.digest((E.S.HERE/proto).read_bytes())
            assert identity['dependencies'] == E.D.dependencies()
            assert identity['training_helper_hash'] == R.digest(Path(E.T.__file__).read_bytes())
            assert all(json.dumps(identity[k]) == json.dumps(v) for k, v in spec.items())
            assert all(identity['source_hashes'][s] == ds[s]['source_hash'] for s in (131, 9104, 9109))
            assert abs(sum(spec['weights'])-1) < 1e-12 and spec['weights'][0] == .5
            model = E.D.B.Encoder(); model.load_state_dict(saved['model'])
            geometry = R.geometry(model, c, 20001)
            lo, hi = saved['support']
            assert [lo, hi] == [float((1/x[:, 1]).min()), float((1/x[:, 1]).max())]
            geometry['roots_in_source_support'] = [r for r in geometry['roots'] if lo <= r <= hi]
            assert geometry == saved['geometry']
            corner_error = None
            if bits in [(0, 0, 0), (1, 1, 1)]:
                refpath = (E.G.OUT/'runs'/f'9104-9109-p0q0s{bits[0]}.pt' if module is E
                           else E.OUT/'runs'/('000.pt' if bits[0] == 0 else '100.pt'))
                ref = R.trials.load(refpath)
                corner_error = max(float((v-ref['model'][k]).abs().max()) for k, v in saved['model'].items())
                assert corner_error == 0.
            rows.append(dict(**spec, **geometry, corner_error=corner_error))
            hashes[path.name] = R.digest(path.read_bytes())
        R.trials.atomic_json(module.OUT/'summary.json', dict(completed=8, rows=rows))
        R.trials.atomic_json(module.OUT/'verification.json', dict(passed=True, checkpoints=8,
            dense_reload_exact=True, provenance_checks=True, native_corner_replays_bit_exact=True,
            checkpoint_hashes=hashes, report_hash=R.digest(Path(__file__).read_bytes())))
        lines = ['# Fine-shape intervention audit', '', 'December 6, 2026: all eight previously completed fits passed final-state dense reload, source/plan/protocol/code checks and both exact corner replays.', '',
                 '| Bits | Material fold (>0.001) | Backward variation fraction | Roots |', '| --- | --- | ---: | --- |']
        for r in rows:
            lines.append(f"| {''.join(map(str, r['bits']))} | {r['material_fold']} | {r['backward_fraction']:.6f} | {r['roots']} |")
        lines += ['', 'The result is local to the source-9104/source-9109 fixed-50%-near comparison. It is not a general distribution criterion. See the linked study protocol for the meaning of each bit.', '', '[Measurements](summary.json) · [Audit](verification.json)', '']
        (module.OUT/'RESULTS.md').write_text('\n'.join(lines))
        print(module.OUT.name, 'passed', sum(r['material_fold'] for r in rows), '/8 material folds', flush=True)


if __name__ == '__main__': main()
