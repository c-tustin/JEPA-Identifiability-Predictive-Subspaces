"""One-at-a-time input-map, SIGReg-measure and alignment interventions."""
import argparse
import copy
import time
import numpy as np
import torch
import run as comparison

area=comparison.area
HERE=comparison.HERE
OUT=HERE/'output/ablations'
ARMS=('baseline','no_input_tanh','balanced_moments','no_alignment')


class Encoder(area.Encoder):
    def __init__(self,linear_input=False):
        super().__init__();self.linear_input=linear_input

    def forward(self,x):
        assert x.ndim==2 and x.shape[1]==1
        return self.net(4*x if self.linear_input else torch.tanh(4*x)).flatten()


def balance(train):
    endpoints=torch.cat([train['x'],train['xp']]).flatten()
    logarea=endpoints.log()
    edges=torch.linspace(logarea.min(),logarea.max(),33,dtype=logarea.dtype)
    bins=torch.bucketize(logarea,edges[1:-1])
    counts=torch.bincount(bins,minlength=32)
    weights=1/counts[bins].float()
    weights=weights/weights.mean()
    mass=torch.zeros(32,dtype=torch.float64).scatter_add_(0,bins,weights.double())
    mass=mass/mass.sum();target=(counts>0).double();target=target/target.sum()
    assert (weights>0).all()
    torch.testing.assert_close(mass,target,rtol=1e-6,atol=1e-8)
    return bins,weights,dict(log_area_edges=edges,counts=counts,full_weighted_mass=mass,target=target)


def weighted_sigreg(y,w,reg):
    normalized=w/w.sum()
    phase=y[:,None]*reg.frequency
    cosine=(phase.cos()*normalized[:,None]).sum(0)
    sine=(phase.sin()*normalized[:,None]).sum(0)
    return y.numel()*(((cosine-reg.target).square()+sine.square())*reg.weight).sum()


def loss_for(arm,y,w,reg):
    z,zp=y.chunk(2)
    align=(z-zp).square().mean()
    regularizer=weighted_sigreg(y,w,reg) if arm=='balanced_moments' else reg(y)
    return .1*regularizer if arm=='no_alignment' else .9*align+.1*regularizer


def deps():
    return dict(comparison=comparison.area.sha(HERE/'run.py'),**comparison.dependencies())


def fit(seed,arm):
    path=OUT/f'{seed}-{arm}.pt'
    if path.exists():return
    start=time.monotonic()
    c,train,test,source_hash,reference,_,plan,mean,std=area.setup(seed,4000)
    model=Encoder(arm=='no_input_tanh');model.load_state_dict(reference.state_dict())
    initial=copy.deepcopy(model.state_dict());reg=area.base.B.SIGReg1D()
    bins,weights,balance_info=balance(train)
    endpoint_plan=torch.cat([plan[:,:128],plan[:,:128]+len(train['x'])],1)
    realized=torch.zeros(32,dtype=torch.float64)
    # Aggregate the weights actually normalized within each training batch.
    for ids in endpoint_plan:
        batch_weights=weights[ids].double();batch_weights=batch_weights/batch_weights.sum()
        realized.scatter_add_(0,bins[ids],batch_weights)
    balance_info['realized_weighted_mass']=realized/len(plan)
    balance_info['realized_tv']=float(.5*(realized/len(plan)-balance_info['target']).abs().sum())
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    history=[];snapshots=[];losses=[]
    def frame(step):
        g=area.geometry(model,c,1025)
        history.append(dict(step=step,**comparison.compact(g)))
        if step in (0,100,500,1000,2000,4000):snapshots.append(dict(step=step,**g))
    frame(0)
    for step,ix in enumerate(plan):
        phase=max(0,(step-2000)/1999)
        opt.param_groups[0]['lr']=.001*.5*(1+np.cos(np.pi*phase))
        x=torch.cat([train['x'][ix[:128]],train['xp'][ix[:128]]])
        y=model(x);w=weights[endpoint_plan[step]]
        loss=loss_for(arm,y,w,reg);assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(loss.item())
        if (step+1)%100==0:frame(step+1)
    final=area.geometry(model,c,20001)
    old_path=comparison.OUT/f'{seed}-sigreg.pt'
    baseline=area.base.trials.load(old_path)
    replay=None
    if arm=='baseline':
        for key,value in model.state_dict().items():torch.testing.assert_close(value,baseline['model'][key],rtol=0,atol=0)
        replay=0.
    area.base.trials.save_torch(path,dict(seed=seed,arm=arm,steps=4000,config=vars(c),
        source_hash=source_hash,plan_hash=area.base.sha(plan),endpoint_plan_hash=area.base.sha(plan[:,:128]),
        initial=initial,model=model.state_dict(),optimizer=opt.state_dict(),history=history,snapshots=snapshots,
        losses=losses,geometry=final,balance=balance_info,weights_hash=area.base.sha(weights),
        code_hash=area.sha(__file__),protocol_hash=area.sha(HERE/'ABLATIONS_PROTOCOL.md'),dependencies=deps(),
        previous_baseline_sha256=area.sha(old_path),baseline_replay_max_error=replay,seconds=time.monotonic()-start))
    print(seed,arm,'fold',final['folded'],'backward',round(final['backward_fraction'],6),
          'std',round(final['std'],4),'seconds',round(time.monotonic()-start,1),flush=True)


def checks():
    torch.manual_seed(54)
    reg=area.base.B.SIGReg1D().double()
    y=torch.randn(16,dtype=torch.float64,requires_grad=True)
    w=torch.rand(16,dtype=torch.float64)+.1
    expected=[]
    for t,target,weight in zip(reg.frequency,reg.target,reg.weight):
        c=sum(w[i]*torch.cos(t*y[i]) for i in range(len(y)))/w.sum()
        s=sum(w[i]*torch.sin(t*y[i]) for i in range(len(y)))/w.sum()
        expected.append(((c-target)**2+s*s)*weight)
    torch.testing.assert_close(weighted_sigreg(y,w,reg),len(y)*sum(expected),rtol=1e-12,atol=1e-12)
    assert torch.autograd.gradcheck(lambda yy:weighted_sigreg(yy,w,reg),(y,))
    torch.testing.assert_close(weighted_sigreg(y,torch.ones_like(w),reg),reg(y),rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(weighted_sigreg(y,torch.ones_like(w),reg),y,retain_graph=True)[0],
        torch.autograd.grad(reg(y),y,retain_graph=True)[0],rtol=1e-10,atol=1e-10)
    alignment_audits=[]
    for seed in range(130,145):
        c,train,_,_,reference,_,plan,_,_=area.setup(seed,4000)
        bins,weights,info=balance(train);ids=plan[0,:128]
        xx=torch.cat([train['x'][ids],train['xp'][ids]])
        control=Encoder();control.load_state_dict(reference.state_dict())
        linear=Encoder(True);linear.load_state_dict(reference.state_dict())
        torch.testing.assert_close(linear(xx),linear.net(4*xx).flatten(),rtol=0,atol=0)
        left=control(xx);right=control(xx)
        align_left=(left[:128]-left[128:]).square().mean()
        align_right=(right[:128]-right[128:]).square().mean()
        params=tuple(control.parameters())
        ga=torch.autograd.grad(align_left,params);gb=torch.autograd.grad(align_right,params)
        assert align_left.item()==align_right.item()
        maximum=max(float((a-b).abs().max()) for a,b in zip(ga,gb));assert maximum==0
        yy=control(xx)
        g_only=torch.autograd.grad(loss_for('no_alignment',yy,None,area.base.B.SIGReg1D()),params,retain_graph=True)
        g_reg=torch.autograd.grad(.1*area.base.B.SIGReg1D()(yy),params)
        for a,b in zip(g_only,g_reg):torch.testing.assert_close(a,b,rtol=0,atol=0)
        alignment_audits.append(dict(seed=seed,max_alignment_gradient_error=maximum,
            full_weighted_tv=float(.5*(info['full_weighted_mass']-info['target']).abs().sum()),occupied_bins=int((info['counts']>0).sum())))
    OUT.mkdir(parents=True,exist_ok=True)
    area.base.trials.atomic_json(OUT/'formula-checks.json',dict(weighted_explicit_sum=True,
        weighted_gradient_finite_difference=True,uniform_weight_ordinary_value_and_gradient=True,
        exact_linear_input_map=True,shared_state_alignment_identity=True,
        no_alignment_gradient_identity=True,source_audits=alignment_audits))
    print('Weighted-moment, input-map and shared-state gradient checks passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true')
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(130,145)))
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS));args=parser.parse_args()
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    if args.check:checks()
    else:
        for seed in args.seeds:
            for arm in args.arms:fit(seed,arm)
