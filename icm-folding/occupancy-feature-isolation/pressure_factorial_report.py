"""Reload all factorial cells; score frozen predictions and exact old-control replays."""
import json
from pathlib import Path
import pressure_factorial as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

A, R, B, torch, np = F.A, F.R, F.B, F.torch, F.np


def main():
    torch.set_num_threads(1)
    setup=A.K.D.setup(); ds,c=setup[:2]; x,d=A.K.atoms(ds)
    assert json.loads((F.OUT/'PREDICTIONS.json').read_text())['dependencies'] == F.dependencies()
    rows=[]; hashes={}; replays=[]; curves={}
    for law in F.LAWS:
        _,_,measure=A.prepare(law,setup,x)
        for mask in F.MASKS:
            for seed in A.INITS:
                path=F.OUT/'runs'/f'{law}-{mask}-i{seed}.pt'; s=R.trials.load(path); identity=s['identity']
                assert identity['dependencies'] == F.dependencies()
                assert all(identity[k] == v for k,v in measure.items())
                assert identity['predictions_hash'] == R.digest((F.OUT/'PREDICTIONS.json').read_bytes())
                assert identity['initial_hash'] == R.state_hash(A.G.initial(c,seed)) == R.state_hash(s['initial'])
                assert all(identity['source_hashes'][str(k)] == ds[k]['source_hash'] for k in (130,131,136))
                assert [f['step'] for f in s['frames']] == list(A.SNAPSHOTS)
                assert R.state_hash(s['frames'][0]['model']) == R.state_hash(s['initial'])
                assert R.state_hash(s['frames'][-1]['model']) == R.state_hash(s['model'])
                model=B.Encoder(); model.load_state_dict(s['model']); geometry=R.geometry(model,c,20001)
                assert geometry == s['geometry']
                if mask in ('1111','1010','0101'):
                    group={'1111':'both','1010':'shift','0101':'scale'}[mask]
                    ref=R.trials.load(F.Q.OUT/'runs'/f'{law}-{group}-i{seed}.pt')
                    error=max(float((v-ref['model'][k]).abs().max()) for k,v in s['model'].items())
                    assert error==0.; replays.append(dict(law=law,mask=mask,init=seed,max_parameter_error=error))
                rows.append(dict(law=law,mask=mask,init=seed,**geometry,junction_fold=geometry['backward_fraction']>.1))
                hashes[path.name]=R.digest(path.read_bytes())
    groups=[]
    for mask in F.MASKS:
        rs=[r for r in rows if r['mask']==mask]
        groups.append(dict(mask=mask,cases=len(rs),any_turn=sum(r['folded'] for r in rs),
                           material=sum(r['material_fold'] for r in rs),junction=sum(r['junction_fold'] for r in rs)))
    count={g['mask']:g['junction'] for g in groups}
    predictions={'0110':count['0110']>=3, '1011':count['1011']<=1, '1101':count['1101']<=1}
    minimal=[]
    for law in F.LAWS:
        for seed in A.INITS:
            folds=[r['mask'] for r in rows if r['law']==law and r['init']==seed and r['junction_fold']]
            keep=[m for m in folds if not any(n!=m and all(b=='0' or a=='1' for a,b in zip(m,n)) for n in folds)]
            minimal.append(dict(law=law,init=seed,minimal_fold_masks=keep))
    # Absolute scale is reported without retroactively changing the registered fold endpoint.
    for g in groups:
        rs=[r for r in rows if r['mask']==g['mask']]
        g['grid_sd_range']=[min(r['std'] for r in rs),max(r['std'] for r in rs)]
    summary=dict(completed=len(rows),groups=groups,predictions_held=predictions,minimal_fold_subsets=minimal,rows=rows)
    R.trials.atomic_json(F.OUT/'summary.json',summary)
    R.trials.atomic_json(F.OUT/'verification.json',dict(passed=True,checkpoints=len(rows),dense_reload_exact=True,
        source_initialization_and_plan_checks=True,all_twelve_old_control_replays_exact=True,
        control_replays=replays,checkpoint_hashes=hashes,report_hash=R.digest(Path(__file__).read_bytes())))
    values=np.array([[next(r['backward_fraction'] for r in rows if (r['mask'],r['law'],r['init'])==(mask,law,seed))
                      for law in F.LAWS for seed in A.INITS] for mask in F.MASKS])
    fig,ax=plt.subplots(figsize=(7,7)); im=ax.imshow(values,aspect='auto',vmin=0,vmax=.4,cmap='magma')
    ax.set_yticks(range(16),F.MASKS); ax.set_xticks(range(4),[f'{law}\ni{seed}' for law in F.LAWS for seed in A.INITS])
    ax.set_ylabel('near shift, near scale, far shift, far scale'); ax.set_title('Backward / total variation')
    for i in range(16):
        for j in range(4): ax.text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',fontsize=8,color='cyan')
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(F.OUT/'factorial.png',dpi=160); plt.close(fig)
    lines=['# Four-pressure factorial intervention','','December 6, 2026. All 64 fits passed independent final dense reload, identity/provenance checks and the twelve bit-exact old-control replays. Each arm has the same starting function and forward loss values; its gradient field is deliberately changed.','',
           'Bit order: **near shift, near scale, far shift, far scale**. Each row has four cells (two masses × two initializations).','',
           '| Mask | Any turn / 4 | Material (>0.001) / 4 | Junction (>0.1) / 4 | Grid code SD range |','| --- | ---: | ---: | ---: | --- |']
    for g in groups: lines.append(f"| {g['mask']} | {g['any_turn']} | {g['material']} | {g['junction']} | {g['grid_sd_range'][0]:.4g}–{g['grid_sd_range'][1]:.4g} |")
    lines+=['','Predeclared predictions held: '+str(predictions)+'.','','Minimal folding subsets (exploratory):']
    for r in minimal: lines.append(f"- {r['law']}, initialization {r['init']}: {', '.join(r['minimal_fold_masks']) or 'none'}")
    lines+=['','The alignment-only mask 0000 nearly collapses the code (SD around 3e-5) but has a large relative backward fraction. Its registered geometric fold remains counted. A relative fold threshold alone does not identify the large, noncollapsed SIGReg failure. No post-hoc scale filter is substituted for the registered endpoint.','',
            'These are trajectory interventions, not a decomposition of a fixed final optimum. Removing a component can change every later code and force. These code-gradient projections also do not constrain actual group motion after propagation through the shared network and Adam. Necessity or sufficiency here applies only to this factorial, architecture, optimizer, laws and update budget. The forward SIGReg value does not generate the ablated arm’s gradient. Sampled geometry supplies no all-input guarantee.','',
            '[Measurements](summary.json) · [Audit](verification.json) · [Figure](factorial.png)','']
    (F.OUT/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))


if __name__=='__main__': main()
