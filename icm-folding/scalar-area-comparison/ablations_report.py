"""Audit the 60 SIGReg ablations independently and report conditional effects."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/icm-area-compare-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/icm-area-compare-cache')
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ablations as study

LABELS={'baseline':'Baseline SIGReg','no_input_tanh':'No input tanh (4A)',
        'balanced_moments':'Balanced SIGReg moments','no_alignment':'No temporal alignment'}
COLORS={'baseline':'#ba4450','no_input_tanh':'#087f8c',
        'balanced_moments':'#3577b3','no_alignment':'#b27b23'}


def save(fig,name):
    for ext in ('png','svg'):fig.savefig(study.OUT/f'{name}.{ext}',dpi=160,facecolor='white')
    svg=study.OUT/f'{name}.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    rows=[];audits=[];records={}
    for seed in range(130,145):
        c,train,test,source_hash,initial,_,plan,_,_=study.area.setup(seed,4000)
        vertices=study.area.base.B.sensor(torch.ones(1,dtype=torch.float64),c).reshape(3,2)
        a0=.5*abs(sum(vertices[i,0]*vertices[(i+1)%3,1]-vertices[(i+1)%3,0]*vertices[i,1] for i in range(3)))
        old_path=study.comparison.OUT/f'{seed}-sigreg.pt';old=study.area.base.trials.load(old_path)
        bins,weights,info=study.balance(train)
        # Independent bin frequencies and weighted global masses, using numpy.
        all_areas=torch.cat([train['x'],train['xp']]).flatten().numpy()
        independent_bins=np.searchsorted(info['log_area_edges'].numpy()[1:-1],torch.from_numpy(all_areas).log().numpy(),side='left')
        np.testing.assert_array_equal(independent_bins,bins.numpy())
        independent_counts=np.bincount(independent_bins,minlength=32)
        independent_weights=1/independent_counts[independent_bins]
        independent_mass=np.bincount(independent_bins,weights=independent_weights,minlength=32)
        independent_mass/=independent_mass.sum()
        np.testing.assert_allclose(independent_mass,info['target'].numpy(),rtol=1e-12,atol=1e-12)
        endpoint_plan=torch.cat([plan[:,:128],plan[:,:128]+len(train['x'])],1)
        ids=endpoint_plan.numpy();batch_weights=weights.numpy()[ids].astype(np.float64)
        batch_weights/=batch_weights.sum(1,keepdims=True)
        realized=np.bincount(independent_bins[ids].ravel(),weights=batch_weights.ravel(),minlength=32)/len(plan)
        for arm in study.ARMS:
            path=study.OUT/f'{seed}-{arm}.pt';r=study.area.base.trials.load(path)
            assert r['seed']==seed and r['arm']==arm and r['steps']==4000
            assert r['source_hash']==source_hash and r['plan_hash']==study.area.base.sha(plan)
            assert r['endpoint_plan_hash']==study.area.base.sha(plan[:,:128])
            assert r['code_hash']==study.area.sha(study.HERE/'ablations.py')
            assert r['protocol_hash']==study.area.sha(study.HERE/'ABLATIONS_PROTOCOL.md')
            assert r['dependencies']==study.deps()
            assert r['weights_hash']==study.area.base.sha(weights)
            assert r['previous_baseline_sha256']==study.area.sha(old_path)
            for key,value in initial.state_dict().items():torch.testing.assert_close(value,r['initial'][key],rtol=0,atol=0)
            torch.testing.assert_close(r['balance']['full_weighted_mass'],info['full_weighted_mass'],rtol=0,atol=0)
            np.testing.assert_allclose(r['balance']['realized_weighted_mass'].numpy(),realized,rtol=1e-10,atol=1e-12)
            if arm=='baseline':
                for key,value in r['model'].items():torch.testing.assert_close(value,old['model'][key],rtol=0,atol=0)
                assert r['baseline_replay_max_error']==0
            model=study.Encoder(arm=='no_input_tanh').double();model.load_state_dict(r['model'])
            d=torch.exp(torch.linspace(0,np.log(16),20001,dtype=torch.float64)).requires_grad_()
            y=model((a0/d.square())[:,None]);slope=torch.autograd.grad(y.sum(),d)[0]
            dd,yy,ss=[v.detach().numpy() for v in (d,y,slope)]
            np.testing.assert_allclose(yy,r['geometry']['code'],rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(ss,r['geometry']['slope'],rtol=1e-7,atol=1e-9)
            np.testing.assert_allclose(ss,np.gradient(yy,dd,edge_order=2),rtol=.005,atol=4e-6)
            signs=ss[ss!=0];folded=bool(np.any(signs[:-1]*signs[1:]<0))
            assert folded==r['geometry']['folded']
            diff=np.diff(yy);up=np.maximum(diff,0).sum();down=np.maximum(-diff,0).sum()
            backward=float(min(up,down)/max(up+down,1e-12))
            np.testing.assert_allclose(backward,r['geometry']['backward_fraction'],rtol=1e-7,atol=1e-10)
            assert [h['step'] for h in r['history']]==list(range(0,4001,100))
            row=dict(seed=seed,arm=arm,folded=folded,material_fold=bool(folded and backward>.001),
                collapsed=bool(yy.std()<=1e-5),std=float(yy.std()),backward_fraction=backward,
                roots=r['geometry']['roots'],log_distance_r2=float(np.corrcoef(np.log(dd),yy)[0,1]**2),
                initial_fold=bool(r['history'][0]['folded']),
                post_initial_sampled_fold=any(h['folded'] for h in r['history'][1:]),
                new_fold_from_ordered_start=(not r['history'][0]['folded'] and any(h['folded'] for h in r['history'][1:])),
                last_sampled_fold=max((h['step'] for h in r['history'] if h['folded']),default=None),
                any_sampled_fold=any(h['folded'] for h in r['history']),
                first_sampled_fold=next((h['step'] for h in r['history'] if h['folded']),None),
                realized_weighted_tv=r['balance']['realized_tv'])
            rows.append(row);records[seed,arm]=r
            audits.append(dict(seed=seed,arm=arm,checkpoint_sha256=study.area.sha(path),
                source_plan_initial_parameters_matched=True,independent_scalar_area_geometry=True,
                dense_float64_points=20001,physical_derivative_finite_difference=True,
                balanced_bins_and_masses_independently_verified=True,
                baseline_bit_exact=True if arm=='baseline' else None))
    summaries={}
    for arm in study.ARMS:
        group=[r for r in rows if r['arm']==arm]
        summaries[arm]=dict(count=len(group),final_folds=sum(r['folded'] for r in group),
            material_folds=sum(r['material_fold'] for r in group),collapsed=sum(r['collapsed'] for r in group),
            any_sampled_fold=sum(r['any_sampled_fold'] for r in group),
            initial_folds=sum(r['initial_fold'] for r in group),
            post_initial_sampled_folds=sum(r['post_initial_sampled_fold'] for r in group),
            new_folds_from_ordered_starts=sum(r['new_fold_from_ordered_start'] for r in group),
            last_sampled_fold=max((r['last_sampled_fold'] for r in group if r['last_sampled_fold'] is not None),default=None),
            min_std=min(r['std'] for r in group),
            mean_backward_fraction=float(np.mean([r['backward_fraction'] for r in group])),
            mean_log_distance_r2=float(np.mean([r['log_distance_r2'] for r in group])))
    effects={}
    for arm in study.ARMS[1:]:
        pairs=[(next(r for r in rows if r['seed']==seed and r['arm']=='baseline'),
                next(r for r in rows if r['seed']==seed and r['arm']==arm)) for seed in range(130,145)]
        effects[arm]=dict(final_folds_prevented=sum(a['folded'] and not b['folded'] for a,b in pairs),
            final_folds_created=sum(not a['folded'] and b['folded'] for a,b in pairs))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,4,figsize=(16,4.7),layout='constrained')
    for ax,arm in zip(axes,study.ARMS):
        r=records[131,arm];g=r['geometry']
        ax.plot(g['distance'],g['code'],color=COLORS[arm],lw=2)
        status='fold detected' if g['folded'] else 'no detected fold'
        ax.set(title=f'{LABELS[arm]}\n{status}',xlabel='Physical distance',ylabel='Learned code z\n(original arbitrary units)',xlim=(1,16));ax.grid(alpha=.2)
    fig.suptitle('Area-only SIGReg: three separate interventions · seed 131\n'
                 'Each changes one ingredient from baseline · final update 4,000',fontsize=14)
    save(fig,'seed131_interventions')
    fig,axes=plt.subplots(3,5,figsize=(16,9),layout='constrained')
    for ax,seed in zip(axes.flat,range(130,145)):
        for arm in study.ARMS:
            g=records[seed,arm]['geometry'];yy=g['code'];dd=g['distance']
            sign=1 if np.corrcoef(dd,yy)[0,1]>=0 else -1
            ax.plot(dd,sign*(yy-yy.mean())/max(yy.std(),1e-12),color=COLORS[arm],label=LABELS[arm],
                    lw=2 if arm=='baseline' else 1.5,ls='--' if arm=='no_alignment' else '-')
        ax.set(title=f'Seed {seed}',xlabel='Physical distance',ylabel='Distance representation\n(centered, unit std, sign oriented)',xlim=(1,16));ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=6.5)
    fig.suptitle('Area-only SIGReg interventions: all 15 sources\n'
                 'Display normalization preserves folds · no guarantee from finite grids',fontsize=14)
    save(fig,'distance_interventions')
    fig,ax=plt.subplots(figsize=(9.5,4.8),layout='constrained')
    for arm in study.ARMS:
        counts=np.sum([[h['folded'] for h in records[seed,arm]['history']] for seed in range(130,145)],axis=0)
        ax.plot(range(0,4001,100),counts,color=COLORS[arm],label=LABELS[arm],
                lw=3 if arm=='baseline' else 2,ls='--' if arm=='no_alignment' else '-')
    ax.set(title='Area-only SIGReg: folding during training',xlabel='Encoder update',ylabel='Encoders folded at saved update / 15',ylim=(-.3,15.3))
    ax.legend(fontsize=9);ax.grid(alpha=.2)
    fig.suptitle('100-update snapshots include initialization; raw-input initial functions differ',fontsize=11)
    save(fig,'fold_history')
    info=records[131,'balanced_moments']['balance']
    vertices=study.area.base.B.sensor(torch.ones(1,dtype=torch.float64),study.area.base.B.Config()).reshape(3,2)
    a0=.5*abs(sum(vertices[i,0]*vertices[(i+1)%3,1]-vertices[(i+1)%3,0]*vertices[i,1] for i in range(3)))
    edges=np.sqrt(float(a0)/np.exp(info['log_area_edges'].numpy()))[::-1]
    centers=np.sqrt(edges[:-1]*edges[1:]);counts=info['counts'].numpy()[::-1]
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    ax.bar(centers,counts/counts.sum(),width=np.diff(edges)*.85,color='#ba4450',alpha=.45,label='Native endpoint probability per bin')
    ax.plot(centers,info['target'].numpy()[::-1],color='#333333',ls=':',lw=2,label='Equal occupied-bin target')
    ax.plot(centers,info['realized_weighted_mass'].numpy()[::-1],color=COLORS['balanced_moments'],lw=2,label='Actual batch-normalized weighted contribution')
    ax.set(title='Rebalancing the SIGReg measure only · seed 131',xlabel='Physical distance (log scale; evaluation conversion)',
        ylabel='Mass per log-area bin',xscale='log');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Alignment pairs and model inputs retain their original sampling',fontsize=11)
    save(fig,'occupancy_intervention')
    summary=dict(date='2026-12-06',summaries=summaries,paired_effects=effects,runs=rows,
        sampled_fold_counts={arm:[int(v) for v in np.sum([[h['folded'] for h in records[seed,arm]['history']] for seed in range(130,145)],axis=0)] for arm in study.ARMS},
        mean_realized_weighted_tv=float(np.mean([r['realized_weighted_tv'] for r in rows if r['arm']=='balanced_moments'])))
    study.area.base.trials.atomic_json(study.OUT/'summary.json',summary)
    study.area.base.trials.atomic_json(study.OUT/'verification.json',dict(count=60,
        report_sha256=study.area.sha(__file__),runs=audits,
        formula_checks=json.loads((study.OUT/'formula-checks.json').read_text())))
    lines=['# Area-only SIGReg: three one-at-a-time interventions','','Completed December 6, 2026. 60 new fits; 15 sources × baseline plus three interventions.',
        '', '| Arm | Final folds | Material folds | Collapsed | Any sampled fold (includes initialization) | Min output std | Mean log-distance R² |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,s in summaries.items():lines.append(f"| {LABELS[arm]} | {s['final_folds']}/15 | {s['material_folds']}/15 | {s['collapsed']}/15 | {s['any_sampled_fold']}/15 | {s['min_std']:.6f} | {s['mean_log_distance_r2']:.4f} |")
    for arm,s in summaries.items():
        lines+=['',f"{LABELS[arm]}: {s['initial_folds']}/15 folded initially; {s['post_initial_sampled_folds']}/15 folded at a sampled update after initialization; {s['new_folds_from_ordered_starts']} initially ordered runs subsequently folded. Last sampled fold across sources: {s['last_sampled_fold']}."]
    lines+=['','All 15 baseline replays match the previous SIGReg weights bit-for-bit. All 60 final curves and physical-distance derivatives were independently recomputed using analytic A0/d² on 20,001 float64 points, checked against finite differences and saved outputs.',
        'The no-input-tanh arm changes tanh(4A) to 4A; hidden tanh activations and initial parameters are retained, but the starting function changes.',
        'Balanced moments change only the regularizer measure through inverse-bin-count weighted sine/cosine means; alignment pairs and output tensors remain native. This is not resampling the temporal data or exact population/stratified balanced training.',
        f"Mean TV of realized, within-batch-normalized weighted mass from the equal occupied-bin target: {summary['mean_realized_weighted_tv']:.6f}.",
        'No-alignment training keeps .1 SIGReg with no compensating change to loss scale. Initial-state audits verify alignment-gradient identity and exact regularizer-only gradients.',
        'Results are conditional on these reused sources, architecture, binning, optimizer and budget. Removing final folds does not prove calibrated distance recovery or downstream improvement. Finite-grid checks are not injectivity guarantees; temporal sampling can miss brief folds.',
        '', '| Seed | Arm | Fold | Material | Backward fraction | Output std | Turning distances |',
        '|---|---|---:|---:|---:|---:|---|']
    for row in rows:lines.append(f"| {row['seed']} | {row['arm']} | {int(row['folded'])} | {int(row['material_fold'])} | {row['backward_fraction']:.6f} | {row['std']:.6f} | {', '.join(f'{x:.5f}' for x in row['roots']) or 'none'} |")
    lines+=['','![Seed 131 interventions](seed131_interventions.png)','',
        '![All distance curves](distance_interventions.png)','',
        '![Training folds](fold_history.png)','',
        '![Regularizer occupancy intervention](occupancy_intervention.png)']
    (study.OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='runs'},indent=2),flush=True)


if __name__=='__main__':main()
