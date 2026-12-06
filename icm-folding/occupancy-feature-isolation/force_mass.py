"""Pure mass crossover of the far-shift removal intervention; canonical trainer reused."""
import argparse
import itertools
import json
from pathlib import Path
import native_force as F

R,torch,B,np=F.R,F.torch,F.B,F.np
OUT=F.A.K.S.OUT/'force-mass'; PROTOCOL=F.HERE/'FORCE_MASS_PROTOCOL.md'
SOURCES=(131,136); MASSES=(.625,.875); ARMS=('original','no_far_shift')


def lock():
    return dict(dependencies=F.dependencies(),wrapper_hash=R.digest(Path(__file__).read_bytes()),
                protocol_hash=R.digest(PROTOCOL.read_bytes()),sources=SOURCES,masses=MASSES,arms=ARMS,
                initializations=F.A.INITS,predictions={'original':'junction >=7/8','low_no_far_shift':'junction >=3/4','high_no_far_shift':'junction <=1/4'})


def mass_lock(alpha): return dict(**lock(),target_near_mass=alpha)
def directory(alpha): return OUT/f'a{alpha:g}'


def prepare(source,alpha,setup):
    ds=setup[0]; s=ds[source]; u=setup[4]; x=torch.cat([s['near'],s['far']])
    ids=F.F.S.indices(alpha,len(s['near']),len(s['far']),u)
    return x,ids,dict(source_hash=s['source_hash'],original_near_mass=s['mass'],target_near_mass=alpha,
        realized_near_mass=float((u<alpha).double().mean()),
        atoms_hash=R.digest(x.numpy().tobytes()),index_hash=R.digest(ids.numpy().tobytes()),
        alignment_source_hash=ds[131]['source_hash'],alignment_plan_hash=R.digest(setup[3].numpy().tobytes()))


def audit():
    setup=F.F.setup(); ds,c=setup[:2]; rows=[]; hashes={}
    for alpha in MASSES:
        folder=directory(alpha)
        assert json.loads((folder/'PREDICTIONS.json').read_text())==json.loads(json.dumps(mass_lock(alpha)))
        for source in SOURCES:
            x,ids,measure=prepare(source,alpha,setup)
            near=(1/x[:,1])<2
            assert float(near[ids].double().mean())==measure['realized_near_mass']
            for arm,seed in itertools.product(ARMS,F.A.INITS):
                path=folder/'runs'/f's{source}-{arm}-i{seed}.pt'; s=R.trials.load(path); identity=s['identity']
                assert identity['dependencies']==F.dependencies()
                assert identity['predictions_hash']==R.digest((folder/'PREDICTIONS.json').read_bytes())
                assert all(identity[k]==v for k,v in measure.items())
                assert identity['initial_hash']==R.state_hash(F.A.G.initial(c,seed))==R.state_hash(s['initial'])
                assert R.state_hash(s['frames'][0]['model'])==R.state_hash(s['initial'])
                assert R.state_hash(s['frames'][-1]['model'])==R.state_hash(s['model'])
                m=B.Encoder(); m.load_state_dict(s['model']); geometry=R.geometry(m,c,20001); assert geometry==s['geometry']
                with torch.no_grad(): y=m.double()(x.double()).numpy()
                w=np.where(near.numpy(),alpha/int(near.sum()),(1-alpha)/int((~near).sum()))
                sd=float(np.sqrt(w@((y-w@y)**2)))
                rows.append(dict(source=source,target_mass=alpha,arm=arm,init=seed,**geometry,
                                 junction_fold=geometry['backward_fraction']>.1,target_law_sd=sd))
                hashes[str(path.relative_to(OUT))]=R.digest(path.read_bytes())
    groups=[]
    for alpha,arm in itertools.product(MASSES,ARMS):
        rs=[r for r in rows if r['target_mass']==alpha and r['arm']==arm]
        groups.append(dict(target_mass=alpha,arm=arm,cases=len(rs),any_turn=sum(r['folded'] for r in rs),
                           material=sum(r['material_fold'] for r in rs),junction=sum(r['junction_fold'] for r in rs),
                           target_law_sd_range=[min(r['target_law_sd'] for r in rs),max(r['target_law_sd'] for r in rs)]))
    count={(g['target_mass'],g['arm']):g['junction'] for g in groups}
    predictions=dict(original=sum(count[a,'original'] for a in MASSES)>=7,
                     low_no_far_shift=count[.625,'no_far_shift']>=3,high_no_far_shift=count[.875,'no_far_shift']<=1)
    summary=dict(completed=16,groups=groups,predictions_held=predictions,rows=rows)
    R.trials.atomic_json(OUT/'summary.json',summary)
    R.trials.atomic_json(OUT/'verification.json',dict(passed=True,checkpoints=16,dense_reload_exact=True,
        provenance_initialization_and_sampling_checked=True,actual_sampled_mass_exact=True,
        checkpoint_hashes=hashes,wrapper_hash=R.digest(Path(__file__).read_bytes())))
    lines=['# Near-mass crossover of far-shift removal','','December 6, 2026. All 16 cells passed independent dense reload, provenance/source/plan/initialization checks and exact realized-mass checks. Both conditional shapes and alignment remain fixed within each source.','',
           '| Target near mass | Arm | Any turn / 4 | Material / 4 | Relative junction / 4 | Target-law SD range |','| ---: | --- | ---: | ---: | ---: | --- |']
    for g in groups:lines.append(f"| {g['target_mass']} | {g['arm']} | {g['any_turn']} | {g['material']} | {g['junction']} | {g['target_law_sd_range']} |")
    lines+=['','Predictions held: '+str(predictions)+'.','','These are two inspected historical profiles and two initializations. The endpoint and all failed predictions are retained; no universal occupancy or force criterion follows. Removing a code-gradient component does not fix actual group motion through the network and Adam.','',
            '[All cells](summary.json) · [Audit](verification.json)','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines));print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--design',action='store_true');p.add_argument('--audit',action='store_true')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    a=p.parse_args();torch.set_num_threads(1)
    if a.design:
        for alpha in MASSES:
            folder=directory(alpha);folder.mkdir(parents=True,exist_ok=True);path=folder/'PREDICTIONS.json';value=mass_lock(alpha)
            if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(value))
            else:R.trials.atomic_json(path,value)
        return print('Locked 16 mass-crossover fits.',flush=True)
    if a.audit:return audit()
    setup=F.F.setup();cache={}
    for k,(alpha,source,arm,seed) in enumerate(itertools.product(MASSES,SOURCES,ARMS,F.A.INITS)):
        if k%a.shards!=a.shard:continue
        F.OUT=directory(alpha)
        assert json.loads((F.OUT/'PREDICTIONS.json').read_text())==json.loads(json.dumps(mass_lock(alpha)))
        if (source,alpha) not in cache:cache[source,alpha]=prepare(source,alpha,setup)
        F.fit(source,arm,seed,setup,cache[source,alpha])


if __name__=='__main__':main()
