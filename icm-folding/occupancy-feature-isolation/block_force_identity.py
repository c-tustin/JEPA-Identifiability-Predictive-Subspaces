"""Exact finite-frequency SIGReg force and its four affine block components."""
import json
from pathlib import Path
import rigid as Q

torch, R, B = Q.torch, Q.R, Q.B
OUT = Q.K.S.OUT/'block-force-identity.json'


def check():
    torch.set_num_threads(1); torch.manual_seed(802)
    reg=B.SIGReg1D().double()
    rows=[]
    for mass in (.5,.75,.9375):
        n=1024; k=round(n*mass)
        y=torch.cat([.1*torch.randn(k,dtype=torch.float64),2+torch.randn(n-k,dtype=torch.float64)])
        y.requires_grad_(); near=torch.arange(n)<k
        ph=y[:,None]*reg.frequency
        cc=ph.cos().mean(0); ss=ph.sin().mean(0)
        # E(u) = sum_j weight_j [(C_j-target_j)cos(t_j*u)+S_j*sin(t_j*u)].
        slope=(reg.weight*reg.frequency*(-(cc-reg.target)*ph.sin()+ss*ph.cos())).sum(1)
        full=torch.autograd.grad(reg(y),y)[0]
        force_error=float((full-2*slope).abs().max()); assert force_error<1e-12
        projected=torch.autograd.grad(reg(Q.project(y,near,'both')),y)[0]
        explicit=torch.zeros_like(y); coeffs=[]
        for group in (near,~near):
            centered=y[group]-y[group].mean(); a=full[group].mean()
            b=(centered*full[group]).sum()/centered.square().sum()
            explicit[group]=a+b*centered
            residual=full[group]-explicit[group]
            assert abs(float(residual.sum()))<1e-10
            assert abs(float((residual*centered).sum()))<1e-10
            coeffs.append(dict(shift=float(a.detach()),scale=float(b.detach())))
        error=float((projected-explicit).abs().max()); assert error<1e-12
        rows.append(dict(near_mass=mass,force_identity_max_error=force_error,
                         affine_projection_max_error=error,coefficients=coeffs))
    R.trials.atomic_json(OUT,dict(passed=True,rows=rows,code_hash=R.digest(Path(__file__).read_bytes()),
        conclusion='Exact finite-frequency landscape and orthogonal affine block projection; a rescale retains code-dependent differential force. Gaussian-density landscape is an approximation.'))
    print(json.dumps(rows,indent=2))


if __name__=='__main__': check()
