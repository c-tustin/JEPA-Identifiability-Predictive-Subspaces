"""Independently audit 45 area-only fits and plot distance representations."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/icm-area-compare-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/icm-area-compare-cache')
import json
import copy
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run

COLORS={'infonce':'#087f8c','sigreg':'#ba4450','vicreg':'#8264a8'}
LABELS={'infonce':'InfoNCE: area / own code','sigreg':'SIGReg','vicreg':'VICReg (scalar)'}


def save(fig,name):
    for ext in ('png','svg'):fig.savefig(run.OUT/f'{name}.{ext}',dpi=160,facecolor='white')
    svg=run.OUT/f'{name}.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    records={};rows=[];audits=[]
    for seed in range(130,145):
        c,train,test,source_hash,initial,_,plan,mean,std=run.area.setup(seed,4000)
        vertices=run.area.base.B.sensor(torch.ones(1,dtype=torch.float64),c).reshape(3,2)
        a0=.5*abs(sum(vertices[i,0]*vertices[(i+1)%3,1]-vertices[(i+1)%3,0]*vertices[i,1] for i in range(3)))
        for method in run.METHODS:
            path=run.OUT/f'{seed}-{method}.pt';r=run.area.base.trials.load(path)
            assert r['method']==method and r['seed']==seed and r['steps']==4000
            assert r['code_hash']==run.area.sha(run.HERE/'run.py')
            assert r['protocol_hash']==run.area.sha(run.HERE/'PROTOCOL.md')
            assert r['dependencies']==run.dependencies()
            assert r['source_hash']==source_hash and r['plan_hash']==run.area.base.sha(plan)
            assert r['endpoint_plan_hash']==run.area.base.sha(plan[:,:128])
            for key,value in initial.state_dict().items():torch.testing.assert_close(value,r['initial'][key],rtol=0,atol=0)
            for key,value in [('raw_mean',mean),('raw_std',std)]:torch.testing.assert_close(value,r[key],rtol=0,atol=0)
            model=run.area.Encoder().double();model.load_state_dict(r['model'])
            d=torch.exp(torch.linspace(0,np.log(16),20001,dtype=torch.float64)).requires_grad_()
            y=model((a0/d.square())[:,None]);slope=torch.autograd.grad(y.sum(),d)[0]
            dd,yy,ss=[v.detach().numpy() for v in (d,y,slope)]
            np.testing.assert_allclose(yy,r['geometry']['code'],rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(ss,r['geometry']['slope'],rtol=1e-7,atol=1e-9)
            np.testing.assert_allclose(ss,np.gradient(yy,dd,edge_order=2),rtol=.005,atol=3e-6)
            nonzero=ss[ss!=0]
            folded=bool(np.any(nonzero[:-1]*nonzero[1:]<0))
            assert folded==r['geometry']['folded']
            delta=np.diff(yy);up=np.maximum(delta,0).sum();down=np.maximum(-delta,0).sum()
            backward=float(min(up,down)/max(up+down,1e-12))
            collapsed=bool(yy.std()<=1e-5)
            np.testing.assert_allclose(backward,r['geometry']['backward_fraction'],rtol=1e-7,atol=1e-10)
            history=r['history']
            assert [h['step'] for h in history]==list(range(0,4001,100))
            assert history[-1]['folded']==folded
            if method=='infonce':
                old=run.area.base.trials.load(run.area.OUT/f'{seed}-n4000.pt')
                for key in ('model','critic'):
                    for name,value in r[key].items():torch.testing.assert_close(value,old[key][name],rtol=0,atol=0)
                assert r['original_infonce_max_parameter_error']==0
            else:assert r['critic'] is None
            row=dict(seed=seed,method=method,folded=folded,material_fold=bool(folded and backward>.001),
                collapsed=collapsed,backward_fraction=backward,output_std=float(yy.std()),
                log_distance_r2=float(np.corrcoef(np.log(dd),yy)[0,1]**2),
                first_sampled_fold=next((h['step'] for h in history if h['folded']),None),
                any_sampled_fold=any(h['folded'] for h in history),roots=r['geometry']['roots'])
            rows.append(row);records[seed,method]=r
            audits.append(dict(seed=seed,method=method,checkpoint_sha256=run.area.sha(path),
                source_plan_initialization_matched=True,scalar_observations_only=True,
                independent_inverse_square_geometry=True,float64_grid_points=20001,
                physical_distance_derivative_checked=True,geometry_reproduced=True,
                infonce_original_bit_exact=method=='infonce' or None))
    summaries={}
    for method in run.METHODS:
        group=[r for r in rows if r['method']==method]
        summaries[method]=dict(count=len(group),final_folds=sum(r['folded'] for r in group),
            material_folds=sum(r['material_fold'] for r in group),collapsed=sum(r['collapsed'] for r in group),
            any_sampled_fold=sum(r['any_sampled_fold'] for r in group),
            min_output_std=min(r['output_std'] for r in group),
            mean_backward_fraction=float(np.mean([r['backward_fraction'] for r in group])))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,5,figsize=(16,9),layout='constrained')
    for ax,seed in zip(axes.flat,range(130,145)):
        for method in run.METHODS:
            g=records[seed,method]['geometry'];yy=g['code'];dd=g['distance']
            sign=1 if np.corrcoef(dd,yy)[0,1]>=0 else -1
            ax.plot(dd,sign*(yy-yy.mean())/max(yy.std(),1e-12),color=COLORS[method],label=LABELS[method],lw=1.8)
        ax.set(title=f'Seed {seed}',xlabel='Physical distance',ylabel='Distance representation\n(centered, unit std, sign oriented)',xlim=(1,16));ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Area-only observations: InfoNCE, SIGReg and VICReg\n'
                 'Same scalar encoder, initial weights and endpoint objects · final update 4,000 · display normalization preserves folds',fontsize=14)
    save(fig,'distance_comparison')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for ax,method in zip(axes,run.METHODS):
        g=records[131,method]['geometry']
        ax.plot(g['distance'],g['code'],color=COLORS[method],lw=2)
        ax.set(title=LABELS[method],xlabel='Physical distance (evaluation only)',ylabel='Learned scalar code z\n(original arbitrary units)',xlim=(1,16));ax.grid(alpha=.2)
    fig.suptitle('One scalar area input → learned distance representation · seed 131\n'
                 'Original code values; no normalization or sign flips',fontsize=14)
    save(fig,'seed131_original_units')
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    times=list(range(0,4001,100))
    for method in run.METHODS:
        counts=np.sum([[h['folded'] for h in records[seed,method]['history']] for seed in range(130,145)],axis=0)
        ax.plot(times,counts,color=COLORS[method],label=LABELS[method],
                lw=3.5 if method=='infonce' else 2,ls='--' if method=='vicreg' else '-')
    ax.set(title='Area-only observations: folding during encoder training',xlabel='Encoder update',
           ylabel='Encoders folded at this saved update / 15',ylim=(-.3,15.3));ax.legend(fontsize=9);ax.grid(alpha=.2)
    fig.suptitle('Sampled every 100 updates; includes initialization and transient folds',fontsize=11)
    save(fig,'fold_history')
    run.area.base.trials.atomic_json(run.OUT/'summary.json',dict(date='2026-12-06',summaries=summaries,runs=rows))
    run.area.base.trials.atomic_json(run.OUT/'verification.json',dict(date='2026-12-06',count=45,
        report_sha256=run.area.sha(__file__),dependencies=run.dependencies(),runs=audits,
        formula_checks=json.loads((run.OUT/'formula-checks.json').read_text())))
    lines=['# Area-only comparison: measured folding results','','Completed December 6, 2026. All 45 new 4,000-update fits completed.',
        'All models receive only scalar projected area. Frozen ICM sources are reused from coordinate-trained actors.',
        '', '| Method | Final folds | Material folds | Collapsed | Any sampled fold (includes initialization) | Minimum output std |',
        '|---|---:|---:|---:|---:|---:|']
    for method,s in summaries.items():lines.append(f"| {LABELS[method]} | {s['final_folds']}/15 | {s['material_folds']}/15 | {s['collapsed']}/15 | {s['any_sampled_fold']}/15 | {s['min_output_std']:.6f} |")
    lines+=['','All 15 new InfoNCE encoders and critics reproduce their earlier scalar-area checkpoints bit-for-bit.',
        'Source datasets, transition/endpoint plans and initial encoder weights match within every source across methods.',
        'Each final curve and derivative was independently recomputed with the analytic inverse-square area renderer on 20,001 float64 points and checked against finite differences.',
        'Folding means sampled derivative sign reversal; material folds have backward variation > .001 of total variation. Codes with std <= 1e-5 are reported as collapsed separately.',
        'InfoNCE uses own-observation pairing and a critic; SIGReg/VICReg use temporal alignment. This is a complete-recipe comparison, not a matched-compute or regularizer-only causal estimate.',
        'No hyperparameter sweep, new source cohort, scalar-observation actor training or downstream decoder is included. Finite-grid fold checks are empirical, not injectivity guarantees.',
        '', '| Seed | Method | Fold | Material | Backward fraction | Output std | Turning distances |',
        '|---|---|---:|---:|---:|---:|---|']
    for row in rows:lines.append(f"| {row['seed']} | {row['method']} | {int(row['folded'])} | {int(row['material_fold'])} | {row['backward_fraction']:.6f} | {row['output_std']:.5f} | {', '.join(f'{x:.5f}' for x in row['roots']) or 'none'} |")
    lines+=['','![Distance representations compared](distance_comparison.png)','',
        '![Seed 131 in original code units](seed131_original_units.png)','',
        '![Sampled folding through training](fold_history.png)']
    (run.OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':main()
