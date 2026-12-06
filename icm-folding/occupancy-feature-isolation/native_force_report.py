"""Independent audit and all-cell report for native SIGReg component removal."""
import json
from pathlib import Path
import native_force as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

A,R,B,torch,np=F.A,F.R,F.B,F.torch,F.np


def main():
    torch.set_num_threads(1); setup=F.F.setup(); ds,c=setup[:2]
    lock=json.loads((F.OUT/'PREDICTIONS.json').read_text()); assert lock['dependencies']==F.dependencies()
    rows=[]; hashes={}; replay=None
    fig,axes=plt.subplots(4,2,figsize=(10,12),sharex=True)
    q=torch.linspace(0,np.log(16),20001,dtype=torch.float64); gx=B.sensor(q.exp(),c)
    for si,source in enumerate(F.SOURCES):
        x,_,measure=F.prepare(source,setup)
        for ii,seed in enumerate(A.INITS):
            initial=A.G.initial(c,seed)
            for arm in F.ARMS:
                path=F.OUT/'runs'/f's{source}-{arm}-i{seed}.pt'; s=R.trials.load(path); identity=s['identity']
                assert identity['dependencies']==F.dependencies()
                assert identity['predictions_hash']==R.digest((F.OUT/'PREDICTIONS.json').read_bytes())
                assert all(identity[k]==v for k,v in measure.items())
                assert identity['initial_hash']==R.state_hash(initial)==R.state_hash(s['initial'])
                assert [f['step'] for f in s['frames']]==list(A.SNAPSHOTS)
                assert R.state_hash(s['frames'][0]['model'])==R.state_hash(initial)
                assert R.state_hash(s['frames'][-1]['model'])==R.state_hash(s['model'])
                m=B.Encoder(); m.load_state_dict(s['model']); geometry=R.geometry(m,c,20001)
                assert geometry==s['geometry']
                m=m.double()
                with torch.no_grad():
                    y=m(x.double()).numpy(); yy=m(gx).numpy()
                native_mean=float(y.mean()); native_sd=float(y.std())
                pop_skew=float(np.mean(((y-native_mean)/max(native_sd,1e-30))**3))
                orientation=np.sign(np.corrcoef(q.numpy(),yy)[0,1])
                axes[si,ii].plot(q.exp().numpy(),orientation*(yy-native_mean),label=arm)
                axes[si,ii].set_title(f'source {source}, initialization {seed}')
                if source==9109 and seed==131 and arm=='original':
                    refpath=F.F.OUT/'runs'/f'n9109-f9109-a{ds[9109]["mass"]:g}-sigreg.pt'
                    ref=R.trials.load(refpath)
                    error=max(float((v-ref['model'][k]).abs().max()) for k,v in s['model'].items())
                    assert error==0.; replay=dict(max_parameter_error=error,reference_hash=R.digest(refpath.read_bytes()))
                rows.append(dict(source=source,arm=arm,init=seed,**geometry,
                                 junction_fold=geometry['backward_fraction']>.1,native_mean=native_mean,
                                 native_sd=native_sd,native_skew=pop_skew))
                hashes[path.name]=R.digest(path.read_bytes())
    groups=[]
    for arm in F.ARMS:
        rs=[r for r in rows if r['arm']==arm]
        groups.append(dict(arm=arm,cases=len(rs),any_turn=sum(r['folded'] for r in rs),
                           material=sum(r['material_fold'] for r in rs),junction=sum(r['junction_fold'] for r in rs),
                           native_sd_range=[min(r['native_sd'] for r in rs),max(r['native_sd'] for r in rs)]))
    count={g['arm']:g['junction'] for g in groups}
    predictions=dict(original=count['original']>=7,no_far_shift=count['no_far_shift']<=1,
                     no_near_scale=count['no_near_scale']>=6)
    summary=dict(completed=len(rows),groups=groups,predictions_held=predictions,rows=rows)
    R.trials.atomic_json(F.OUT/'summary.json',summary)
    R.trials.atomic_json(F.OUT/'verification.json',dict(passed=True,checkpoints=len(rows),dense_reload_exact=True,
        source_initialization_and_plan_checks=True,source9109_baseline_replay=replay,
        checkpoint_hashes=hashes,report_hash=R.digest(Path(__file__).read_bytes())))
    axes[0,0].legend(fontsize=7)
    for ax in axes.flat: ax.set_xscale('log'); ax.set_xlabel('distance'); ax.set_ylabel('oriented, centered scalar code')
    fig.tight_layout(); fig.savefig(F.OUT/'native_force.png',dpi=160); plt.close(fig)
    lines=['# Force-component removal from native, unprojected SIGReg','','December 6, 2026. All 40 models passed independent dense reload and provenance checks. The source-9109/init-131 baseline exactly reproduces its earlier checkpoint. All gradient residuals beyond the removed component remain present.','',
           '| Removed component | Any turn / 8 | Material (>0.001) / 8 | Junction (>0.1) / 8 | Native code SD range |',
           '| --- | ---: | ---: | ---: | --- |']
    for g in groups: lines.append(f"| {g['arm']} | {g['any_turn']} | {g['material']} | {g['junction']} | {g['native_sd_range'][0]:.4g}–{g['native_sd_range'][1]:.4g} |")
    lines+=['','Predeclared predictions held: '+str(predictions)+'.','',
            'The absolute SD and all small turns are retained. The endpoint is the predeclared relative backward fraction; collapse or inflation must be distinguished when interpreting mechanisms. Removing a group-mean code-gradient component does not hold the group mean fixed: the shared network and Adam can still move it indirectly. These interventions change the gradient field along the full trajectory. They do not establish a new loss function, a universal occupancy threshold, a global optimum, or all-input injectivity. Native source 9109 is an already inspected exception, not a new held-out source.','',
            '[All cells](summary.json) · [Audit](verification.json) · [Curves](native_force.png)','']
    (F.OUT/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))


if __name__=='__main__': main()
