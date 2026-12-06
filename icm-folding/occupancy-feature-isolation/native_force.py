"""Remove one block-force component, retaining the unprojected residual."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import block_response as A
import fresh_fit as F

R, B, torch, np = A.R, A.B, A.torch, A.np
HERE=A.HERE; OUT=A.K.S.OUT/'native-force'; PROTOCOL=HERE/'NATIVE_FORCE_PROTOCOL.md'
SOURCES=(131,136,139,9109)
ARMS=('original','no_near_shift','no_near_scale','no_far_shift','no_far_scale')


def dependencies():
    return dict(**A.dependencies(), **{str(p.relative_to(HERE.parent.parent)):R.digest(p.read_bytes())
                                      for p in (Path(__file__),PROTOCOL,Path(F.__file__))})


def remove(code,near,arm):
    if arm=='original': return code
    _,group,component=arm.split('_'); mask=near if group=='near' else ~near
    y=code[mask]
    if len(y)<2: return code
    mu=y.mean(); out=code.clone()
    if component=='shift': out[mask]=y-(mu-mu.detach())
    else:
        sd=y.std(unbiased=False)
        out[mask]=y-(y-mu).detach()*(sd/sd.detach()-1)
    return out


def design():
    OUT.mkdir(parents=True,exist_ok=True); torch.manual_seed(803)
    y=torch.randn(64,dtype=torch.float64,requires_grad=True); near=torch.arange(64)<41; g=torch.randn_like(y)
    errors={}
    for arm in ARMS:
        v=remove(y,near,arm); assert torch.equal(v,y)
        actual=torch.autograd.grad((v*g).sum(),y)[0]; expected=g.clone()
        if arm!='original':
            _,group,component=arm.split('_'); mask=near if group=='near' else ~near
            z=y[mask]-y[mask].mean()
            removed=g[mask].mean() if component=='shift' else z*(z*g[mask]).sum()/z.square().sum()
            expected[mask]-=removed
        error=float((actual-expected).abs().max()); assert error<1e-12; errors[arm]=error
    lock=dict(dependencies=dependencies(),sources=SOURCES,initializations=A.INITS,arms=ARMS,
              identity_forward_checked=True,projection_removal_errors=errors,
              predictions={'original':'junction >=7/8','no_far_shift':'junction <=1/8','no_near_scale':'junction >=6/8'})
    path=OUT/'PREDICTIONS.json'
    if path.exists(): assert json.loads(path.read_text())==json.loads(json.dumps(lock))
    else: R.trials.atomic_json(path,lock)
    print('Locked 40 native-source fits; exact forward/gradient checks passed.',flush=True)


def prepare(source,setup):
    ds=setup[0]; u=setup[4]; s=ds[source]; x=torch.cat([s['near'],s['far']])
    ids=F.S.indices(s['mass'],len(s['near']),len(s['far']),u)
    return x,ids,dict(source_hash=s['source_hash'],native_near_mass=s['mass'],
        atoms_hash=R.digest(x.numpy().tobytes()),index_hash=R.digest(ids.numpy().tobytes()),
        alignment_source_hash=ds[131]['source_hash'],alignment_plan_hash=R.digest(setup[3].numpy().tobytes()))


def fit(source,arm,seed,setup,prepared):
    ds,c,_,ix,*_=setup; x,ids,measure=prepared; initial=A.G.initial(c,seed)
    model=B.Encoder(); model.load_state_dict(initial)
    identity=dict(source=source,arm=arm,init=seed,**measure,initial_hash=R.state_hash(initial),
                  dependencies=dependencies(),predictions_hash=R.digest((OUT/'PREDICTIONS.json').read_bytes()))
    path=OUT/'runs'/f's{source}-{arm}-i{seed}.pt'
    if path.exists():
        assert R.trials.load(path)['identity']==identity
        return
    opt=torch.optim.Adam(model.parameters(),lr=.001); reg=B.SIGReg1D(); data=ds[131]['data']; near=(1/x[:,1])<2
    frames=[dict(step=0,model=copy.deepcopy(model.state_dict()))]
    for step in range(4000):
        opt.param_groups[0]['lr']=R.trials.study.controls.learning_rate(step,4000)
        idx=ids[step]; code=remove(model(x[idx]),near[idx],arm)
        ya=model(torch.cat([data['x'][ix[step]],data['xp'][ix[step]]]))
        loss=.9*(ya[:512]-ya[512:]).square().mean()+.1*reg(code)
        assert torch.isfinite(loss); opt.zero_grad(); loss.backward(); opt.step()
        if step+1 in A.SNAPSHOTS: frames.append(dict(step=step+1,model=copy.deepcopy(model.state_dict())))
    if source==9109 and seed==131 and arm=='original':
        p=F.OUT/'runs'/f'n9109-f9109-a{ds[9109]["mass"]:g}-sigreg.pt'
        assert R.state_hash(R.trials.load(p)['model'])==R.state_hash(model.state_dict())
    saved=dict(identity=identity,initial=initial,model=model.state_dict(),optimizer=opt.state_dict(),
               frames=frames,config=vars(c),geometry=R.geometry(model,c,20001))
    R.trials.save_torch(path,saved)
    R.trials.atomic_json(OUT/'cells'/f'{path.stem}.json',dict(**identity,**saved['geometry']))
    print(source,arm,seed,saved['geometry']['backward_fraction'],saved['geometry']['std'],flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--design',action='store_true')
    p.add_argument('--shard',type=int,default=0); p.add_argument('--shards',type=int,default=1)
    a=p.parse_args(); torch.set_num_threads(1)
    if a.design: return design()
    assert json.loads((OUT/'PREDICTIONS.json').read_text())['dependencies']==dependencies()
    setup=F.setup(); cache={}
    for k,(source,arm,seed) in enumerate(itertools.product(SOURCES,ARMS,A.INITS)):
        if k%a.shards!=a.shard: continue
        if source not in cache: cache[source]=prepare(source,setup)
        fit(source,arm,seed,setup,cache[source])


if __name__=='__main__': main()
