"""Scoped replication of far-shift removal on the remaining original folded sources."""
import argparse
import itertools
import json
from pathlib import Path
import native_force as F

R,torch,B,np=F.R,F.torch,F.B,F.np
OUT=F.A.K.S.OUT/'native-force-confirm'
PROTOCOL=F.HERE/'NATIVE_CONFIRM_PROTOCOL.md'
SOURCES=(132,133); ARMS=('original','no_far_shift')


def lock():
    return dict(dependencies=F.dependencies(),wrapper_hash=R.digest(Path(__file__).read_bytes()),
                protocol_hash=R.digest(PROTOCOL.read_bytes()),sources=SOURCES,arms=ARMS,initializations=F.A.INITS,
                predictions={'original':'junction >=3/4','no_far_shift':'junction <=1/4'})


def audit():
    setup=F.F.setup(); ds,c=setup[:2]; rows=[]; hashes={}; expected=json.loads(json.dumps(lock()))
    assert json.loads((OUT/'PREDICTIONS.json').read_text())==expected
    for source in SOURCES:
        x,_,measure=F.prepare(source,setup)
        for arm,seed in itertools.product(ARMS,F.A.INITS):
            path=OUT/'runs'/f's{source}-{arm}-i{seed}.pt'; s=R.trials.load(path); identity=s['identity']
            assert identity['dependencies']==F.dependencies()
            assert identity['predictions_hash']==R.digest((OUT/'PREDICTIONS.json').read_bytes())
            assert all(identity[k]==v for k,v in measure.items())
            assert identity['initial_hash']==R.state_hash(F.A.G.initial(c,seed))==R.state_hash(s['initial'])
            assert R.state_hash(s['frames'][0]['model'])==R.state_hash(s['initial'])
            assert R.state_hash(s['frames'][-1]['model'])==R.state_hash(s['model'])
            model=B.Encoder(); model.load_state_dict(s['model']); geometry=R.geometry(model,c,20001)
            assert geometry==s['geometry']
            with torch.no_grad(): sd=float(model.double()(x.double()).std(unbiased=False))
            rows.append(dict(source=source,arm=arm,init=seed,**geometry,junction_fold=geometry['backward_fraction']>.1,native_sd=sd))
            hashes[path.name]=R.digest(path.read_bytes())
    groups=[]
    for arm in ARMS:
        rs=[r for r in rows if r['arm']==arm]
        groups.append(dict(arm=arm,cases=len(rs),any_turn=sum(r['folded'] for r in rs),
                           material=sum(r['material_fold'] for r in rs),junction=sum(r['junction_fold'] for r in rs),
                           native_sd_range=[min(r['native_sd'] for r in rs),max(r['native_sd'] for r in rs)]))
    counts={g['arm']:g['junction'] for g in groups}
    summary=dict(completed=8,groups=groups,predictions_held=dict(original=counts['original']>=3,no_far_shift=counts['no_far_shift']<=1),rows=rows)
    R.trials.atomic_json(OUT/'summary.json',summary)
    R.trials.atomic_json(OUT/'verification.json',dict(passed=True,checkpoints=8,dense_reload_exact=True,
        provenance_initialization_and_sampling_checked=True,checkpoint_hashes=hashes,wrapper_hash=R.digest(Path(__file__).read_bytes())))
    lines=['# Far-shift removal: remaining original folded sources','','December 6, 2026. All eight cells passed independent checkpoint reload, dense geometry and provenance/plan/initialization checks. These sources were not in the primary 40-cell experiment.','',
           '| Arm | Any turn / 4 | Material / 4 | Relative junction / 4 | Native SD range |','| --- | ---: | ---: | ---: | --- |']
    for g in groups: lines.append(f"| {g['arm']} | {g['any_turn']} | {g['material']} | {g['junction']} | {g['native_sd_range']} |")
    lines+=['','Predictions held: '+str(summary['predictions_held'])+'.','','This is a code-gradient pathway intervention over the complete training trajectory. Other network-mediated changes in the far mean remain possible. No new loss objective, universal occupancy rule, or analytic injectivity guarantee follows.','',
            '[All cells](summary.json) · [Audit](verification.json)','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)); print(json.dumps(summary['groups'],indent=2))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--design',action='store_true'); p.add_argument('--audit',action='store_true')
    p.add_argument('--shard',type=int,default=0); p.add_argument('--shards',type=int,default=1)
    a=p.parse_args(); torch.set_num_threads(1); F.OUT=OUT
    if a.design:
        OUT.mkdir(parents=True,exist_ok=True); value=lock(); path=OUT/'PREDICTIONS.json'
        if path.exists(): assert json.loads(path.read_text())==json.loads(json.dumps(value))
        else: R.trials.atomic_json(path,value)
        return print('Locked eight replication cells.',flush=True)
    if a.audit: return audit()
    assert json.loads((OUT/'PREDICTIONS.json').read_text())==json.loads(json.dumps(lock()))
    setup=F.F.setup(); cache={}
    for k,(source,arm,seed) in enumerate(itertools.product(SOURCES,ARMS,F.A.INITS)):
        if k%a.shards!=a.shard: continue
        if source not in cache: cache[source]=F.prepare(source,setup)
        F.fit(source,arm,seed,setup,cache[source])


if __name__=='__main__': main()
