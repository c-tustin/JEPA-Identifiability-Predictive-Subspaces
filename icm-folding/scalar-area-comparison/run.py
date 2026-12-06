"""Matched scalar-area encoder training: own-code InfoNCE, SIGReg and VICReg."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/icm-area-compare-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/icm-area-compare-cache')
import argparse
import copy
import importlib.util
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('area_comparison_source',HERE.parent/'scalar-area-infonce/run.py')
area=importlib.util.module_from_spec(spec);spec.loader.exec_module(area)
OUT=HERE/'output'
METHODS=('infonce','sigreg','vicreg')


def compact(g):
    return {k:v for k,v in g.items() if k not in ('distance','area','code','slope')}


def loss_for(method,x,y,scorer,mean,std,reg):
    if method=='infonce':
        return area.reference.objective((x-mean)/std,y,scorer)
    z,zp=y.chunk(2)
    return area.base.base_loss(z,zp,method,reg)


def dependencies():
    return {name:area.sha(path) for name,path in {
        'scalar_area_trainer':area.HERE/'run.py',
        'raw_code_trainer':area.reference.HERE/'run.py',
        'alternative_losses':area.base.HERE/'run.py',
    }.items()}


def fit(seed,method):
    path=OUT/f'{seed}-{method}.pt'
    if path.exists():return
    started=time.monotonic()
    c,train,test,source_hash,model,scorer,plan,mean,std=area.setup(seed,4000)
    initial=copy.deepcopy(model.state_dict())
    reg=area.base.B.SIGReg1D()
    parameters=list(model.parameters())+(list(scorer.parameters()) if method=='infonce' else [])
    opt=torch.optim.Adam(parameters,lr=.001)
    history=[];snapshots=[];losses=[]
    def frame(step):
        g=area.geometry(model,c,1025)
        history.append(dict(step=step,**compact(g)))
        if step in (0,100,500,1000,2000,4000):snapshots.append(dict(step=step,**g))
    frame(0)
    for step,ix in enumerate(plan):
        phase=max(0,(step-2000)/1999)
        opt.param_groups[0]['lr']=.001*.5*(1+np.cos(np.pi*phase))
        x=torch.cat([train['x'][ix[:128]],train['xp'][ix[:128]]])
        assert x.shape==(256,1)
        y=model(x)
        loss=loss_for(method,x,y,scorer,mean,std,reg)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        losses.append(loss.item())
        if (step+1)%100==0:frame(step+1)
    final=area.geometry(model,c,20001)
    replay=None
    if method=='infonce':
        previous=area.base.trials.load(area.OUT/f'{seed}-n4000.pt')
        assert source_hash==previous['source_hash'] and area.base.sha(plan)==previous['plan_hash']
        errors=[]
        for state,key in ((model.state_dict(),'model'),(scorer.state_dict(),'critic')):
            for name,value in state.items():
                torch.testing.assert_close(value,previous[key][name],rtol=0,atol=0)
                errors.append(float((value-previous[key][name]).abs().max()))
        replay=max(errors)
    record=dict(seed=seed,method=method,steps=4000,config=vars(c),source_hash=source_hash,
        plan_hash=area.base.sha(plan),endpoint_plan_hash=area.base.sha(plan[:,:128]),
        initial=initial,model=model.state_dict(),critic=scorer.state_dict() if method=='infonce' else None,
        raw_mean=mean,raw_std=std,optimizer=opt.state_dict(),losses=losses,history=history,
        snapshots=snapshots,geometry=final,code_hash=area.sha(__file__),
        protocol_hash=area.sha(HERE/'PROTOCOL.md'),dependencies=dependencies(),
        original_infonce_max_parameter_error=replay,seconds=time.monotonic()-started)
    area.base.trials.save_torch(path,record)
    print(seed,method,'fold',final['folded'],'backward',round(final['backward_fraction'],5),
          'std',round(final['std'],4),'seconds',round(record['seconds'],1),flush=True)


def checks():
    torch.manual_seed(54)
    x=torch.rand(12,1,dtype=torch.float64)
    y=torch.randn(12,dtype=torch.float64,requires_grad=True)
    z,zp=y.chunk(2);reg=area.base.B.SIGReg1D()
    align=((z-zp)**2).mean()
    variance=.5*(torch.clamp(1-torch.sqrt(((z-z.mean())**2).sum()/(len(z)-1)+1e-4),min=0)
                  +torch.clamp(1-torch.sqrt(((zp-zp.mean())**2).sum()/(len(zp)-1)+1e-4),min=0))
    independent={'sigreg':.9*align+.1*reg(y),'vicreg':25*align+25*variance}
    for method in ('sigreg','vicreg'):
        got=loss_for(method,x,y,None,None,None,reg)
        torch.testing.assert_close(got,independent[method],rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(got,y,retain_graph=True)[0],
            torch.autograd.grad(independent[method],y,retain_graph=True)[0],rtol=1e-10,atol=1e-10)
    scorer=area.critic().double();raw=x.detach().requires_grad_()
    nce=loss_for('infonce',raw,y,scorer,torch.zeros(1),torch.ones(1),reg)
    logits=torch.stack([torch.stack([-(scorer(code[None])-candidate).square().sum()/.2 for candidate in raw.detach()]) for code in y])
    torch.testing.assert_close(nce,F.cross_entropy(logits,torch.arange(len(y))))
    assert torch.autograd.grad(nce,raw,allow_unused=True,retain_graph=True)[0] is None
    assert torch.autograd.gradcheck(lambda value:loss_for('infonce',raw,value,scorer,torch.zeros(1),torch.ones(1),reg),(y,))
    for method in METHODS:
        model=area.Encoder();scorer=area.critic();xx=torch.rand(256,1)
        loss_for(method,xx,model(xx),scorer,torch.zeros(1),torch.ones(1),reg).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    OUT.mkdir(exist_ok=True)
    area.base.trials.atomic_json(OUT/'formula-checks.json',dict(
        sigreg_value_and_gradient=True,vicreg_value_and_gradient=True,
        scalar_vicreg_covariance_zero=True,own_code_infonce_explicit_logits=True,
        raw_candidates_detached=True,infonce_finite_difference_gradcheck=True,
        all_encoder_gradients=True,scalar_inputs=True))
    print('All three scalar-area objective/gradient checks passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true')
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(130,145)))
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));args=parser.parse_args()
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    if args.check:checks()
    else:
        for seed in args.seeds:
            for method in args.methods:fit(seed,method)
