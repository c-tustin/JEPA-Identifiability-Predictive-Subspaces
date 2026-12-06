"""Four-switch SIGReg code-gradient intervention, same starts and forward losses."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import block_response as A

Q, R, B, torch, np = A.Q, A.R, A.B, A.torch, A.np
HERE = A.HERE
OUT = A.K.S.OUT/'pressure-factorial'
PROTOCOL = HERE/'PRESSURE_FACTORIAL_PROTOCOL.md'
LAWS = ('m0.75', 'm0.875')
MASKS = tuple(''.join(map(str, b)) for b in itertools.product((0, 1), repeat=4))


def dependencies():
    return dict(**A.dependencies(), **{str(p.relative_to(HERE.parent.parent)): R.digest(p.read_bytes())
                                      for p in (Path(__file__), PROTOCOL)})


def project(y, near, mask):
    for group, bits in ((near, mask[:2]), (~near, mask[2:])):
        if bits == '11': y = Q.rigid(y, group)
        elif bits == '10': y = Q.part(y, group, 'shift')
        elif bits == '01': y = Q.part(y, group, 'scale')
        else:
            out = y.clone(); out[group] = y[group].detach(); y = out
    return y


def design():
    OUT.mkdir(parents=True, exist_ok=True)
    y = torch.linspace(-2, 2, 64, requires_grad=True); near = torch.arange(64) < 39
    torch.manual_seed(701); force = torch.randn(64)
    gradients = {}
    for mask in MASKS:
        code = project(y, near, mask); assert torch.equal(code, y)
        gradients[mask] = torch.autograd.grad((code*force).sum(), y)[0]
    assert torch.equal(gradients['0000'], torch.zeros_like(y))
    assert torch.allclose(sum(gradients[m] for m in ('1000','0100','0010','0001')),
                          gradients['1111'], atol=2e-7, rtol=2e-6)
    lock = dict(dependencies=dependencies(), laws=LAWS, initializations=A.INITS, masks=MASKS,
                forward_identity_checked=True, gradient_additivity_checked=True,
                predictions={'0110': 'junction >=3/4', '1011': 'junction <=1/4', '1101': 'junction <=1/4'})
    path = OUT/'PREDICTIONS.json'
    if path.exists(): assert json.loads(path.read_text()) == json.loads(json.dumps(lock))
    else: R.trials.atomic_json(path, lock)
    print('Locked 64 cells; forward identity and gradient decomposition passed.', flush=True)


def fit(law, mask, seed, setup, x, d, prepared):
    w, ids, measure = prepared; ds, c, _, ix, *_ = setup
    initial = A.G.initial(c, seed); model = B.Encoder(); model.load_state_dict(initial)
    identity = dict(law=law, mask=mask, init=seed, **measure, initial_hash=R.state_hash(initial),
                    source_hashes={str(s): ds[s]['source_hash'] for s in (130,131,136)},
                    dependencies=dependencies(), predictions_hash=R.digest((OUT/'PREDICTIONS.json').read_bytes()))
    path = OUT/'runs'/f'{law}-{mask}-i{seed}.pt'
    if path.exists():
        assert R.trials.load(path)['identity'] == identity
        return
    opt = torch.optim.Adam(model.parameters(), lr=.001); reg = B.SIGReg1D()
    data = ds[131]['data']; near = torch.from_numpy(d < 2)
    frames = [dict(step=0, model=copy.deepcopy(model.state_dict()))]
    for step in range(4000):
        opt.param_groups[0]['lr'] = R.trials.study.controls.learning_rate(step,4000)
        idx = ids[step]; code = model(x[idx]); code = project(code, near[idx], mask)
        ya = model(torch.cat([data['x'][ix[step]], data['xp'][ix[step]]]))
        loss = .9*(ya[:512]-ya[512:]).square().mean() + .1*reg(code)
        assert torch.isfinite(loss); opt.zero_grad(); loss.backward(); opt.step()
        if step+1 in A.SNAPSHOTS: frames.append(dict(step=step+1, model=copy.deepcopy(model.state_dict())))
    if mask in ('1111', '1010', '0101'):
        group = {'1111':'both', '1010':'shift', '0101':'scale'}[mask]
        reference = R.trials.load(Q.OUT/'runs'/f'{law}-{group}-i{seed}.pt')
        assert R.state_hash(reference['model']) == R.state_hash(model.state_dict()), 'control replay failed'
    saved = dict(identity=identity, initial=initial, model=model.state_dict(), optimizer=opt.state_dict(),
                 frames=frames, config=vars(c), geometry=R.geometry(model,c,20001))
    R.trials.save_torch(path, saved)
    R.trials.atomic_json(OUT/'cells'/f'{path.stem}.json', dict(**identity, **saved['geometry']))
    print(law, mask, seed, saved['geometry']['backward_fraction'], flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--design',action='store_true')
    p.add_argument('--shard',type=int,default=0); p.add_argument('--shards',type=int,default=1)
    a=p.parse_args(); torch.set_num_threads(1)
    if a.design: return design()
    assert json.loads((OUT/'PREDICTIONS.json').read_text())['dependencies'] == dependencies()
    setup=A.K.D.setup(); x,d=A.K.atoms(setup[0]); cache={}
    for k,(law,mask,seed) in enumerate(itertools.product(LAWS,MASKS,A.INITS)):
        if k%a.shards != a.shard: continue
        if law not in cache: cache[law]=A.prepare(law,setup,x)
        fit(law,mask,seed,setup,x,d,cache[law])


if __name__=='__main__': main()
