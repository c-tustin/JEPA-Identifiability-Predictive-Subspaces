"""Layer freezing from an identical start under both-rigid SIGReg gradients."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import rigid as Q

G, K, R, B, torch, np = Q.G, Q.K, Q.R, Q.B, Q.torch, Q.np
HERE = Path(__file__).resolve().parent
OUT = K.S.OUT / 'block-response'
PROTOCOL = HERE / 'BLOCK_RESPONSE_PROTOCOL.md'
ARMS = {'all': (0, 2, 4), 'readout': (4,), 'hidden': (0, 2), 'first': (0,),
        'second': (2,), 'freeze_first': (2, 4), 'freeze_second': (0, 4)}
INITS = (131, 133)
SNAPSHOTS = (0, 100, 200, 300, 500, 1000, 2000, 4000)


def dependencies():
    paths = [Path(__file__), PROTOCOL, HERE/'rigid.py', HERE/'geometry.py',
             HERE/'skew.py', HERE/'dose.py', HERE/'run.py',
             Path(R.__file__), R.LEGACY/'run_trials.py',
             R.LEGACY.parent/'identifiability/reproduce.py',
             R.LEGACY.parent/'identifiability/sigreg.py']
    return {str(p.relative_to(HERE.parent.parent)): R.digest(p.read_bytes()) for p in paths}


def design():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = dict(dependencies=dependencies(), arms=ARMS, laws=Q.LAWS, initializations=INITS,
                predictions={'readout': 'junction folds >= 5/6', 'hidden': 'junction folds <= 1/6'})
    path = OUT/'PREDICTIONS.json'
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(lock))
    else:
        R.trials.atomic_json(path, lock)
    print('Design locked; 42 fits.', flush=True)


def prepare(law, setup, x):
    w = torch.from_numpy(np.load(G.OUT/'laws'/f'{law}.npy'))
    u = torch.rand((4000, 1024), dtype=torch.float64, generator=torch.Generator().manual_seed(9600131))
    cdf = w.cumsum(0); cdf[-1] = 1.
    ids = torch.searchsorted(cdf, u.contiguous()).clamp_max(len(w)-1)
    return w, ids, dict(law_hash=R.digest(w.numpy().tobytes()), atoms_hash=R.digest(x.numpy().tobytes()),
                       index_hash=R.digest(ids.numpy().tobytes()),
                       alignment_plan_hash=R.digest(setup[3].numpy().tobytes()))


def fit(law, arm, seed, setup, x, d, prepared):
    w, ids, measure = prepared
    ds, c, _, ix, *_ = setup
    initial = G.initial(c, seed)
    m = B.Encoder(); m.load_state_dict(initial)
    trainable = []
    for name, p in m.named_parameters():
        p.requires_grad_(int(name.split('.')[1]) in ARMS[arm])
        if p.requires_grad: trainable.append(name)
    identity = dict(law=law, arm=arm, init=seed, **measure, trainable=trainable,
                    initial_hash=R.state_hash(initial), dependencies=dependencies(),
                    predictions_hash=R.digest((OUT/'PREDICTIONS.json').read_bytes()))
    path = OUT/'runs'/f'{law}-{arm}-i{seed}.pt'
    if path.exists():
        assert R.trials.load(path)['identity'] == identity
        return
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=.001)
    reg = B.SIGReg1D(); data = ds[131]['data']; near = torch.from_numpy(d < 2)
    frames = [dict(step=0, model=copy.deepcopy(m.state_dict()))]
    for step in range(4000):
        opt.param_groups[0]['lr'] = R.trials.study.controls.learning_rate(step, 4000)
        idx = ids[step]; code = m(x[idx])
        ya = m(torch.cat([data['x'][ix[step]], data['xp'][ix[step]]]))
        loss = .9*(ya[:512]-ya[512:]).square().mean() + .1*reg(Q.project(code, near[idx], 'both'))
        assert torch.isfinite(loss)
        opt.zero_grad(); loss.backward(); opt.step()
        if step+1 in SNAPSHOTS:
            frames.append(dict(step=step+1, model=copy.deepcopy(m.state_dict())))
    if arm == 'all':
        ref = R.trials.load(Q.OUT/'runs'/f'{law}-both-i{seed}.pt')
        assert R.state_hash(m.state_dict()) == R.state_hash(ref['model']), 'baseline replay failed'
    saved = dict(identity=identity, initial=initial, model=m.state_dict(), optimizer=opt.state_dict(),
                 frames=frames, config=vars(c), geometry=R.geometry(m, c, 20001))
    R.trials.save_torch(path, saved)
    R.trials.atomic_json(OUT/'cells'/f'{path.stem}.json', dict(**identity, **saved['geometry']))
    print(law, arm, seed, saved['geometry']['backward_fraction'], flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--design', action='store_true')
    p.add_argument('--shard', type=int, default=0); p.add_argument('--shards', type=int, default=1)
    a = p.parse_args(); torch.set_num_threads(1)
    if a.design: return design()
    assert json.loads((OUT/'PREDICTIONS.json').read_text())['dependencies'] == dependencies()
    setup = K.D.setup(); x, d = K.atoms(setup[0]); cache = {}
    for j, (law, arm, seed) in enumerate(itertools.product(Q.LAWS, ARMS, INITS)):
        if j % a.shards != a.shard: continue
        if law not in cache: cache[law] = prepare(law, setup, x)
        fit(law, arm, seed, setup, x, d, cache[law])


if __name__ == '__main__': main()
