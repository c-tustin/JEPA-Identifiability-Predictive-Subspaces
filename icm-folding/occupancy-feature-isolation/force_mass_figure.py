"""Visualize the audited pure-mass crossover without hiding code normalization."""
import json
import force_mass as M
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

F,R,B,torch,np=M.F,M.R,M.B,M.torch,M.np


def main():
    torch.set_num_threads(1)
    assert json.loads((M.OUT/'verification.json').read_text())['passed']
    setup=F.F.setup(); c=setup[1]
    q=torch.linspace(0,np.log(16),2001,dtype=torch.float64); gx=B.sensor(q.exp(),c)
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for si,source in enumerate(M.SOURCES):
        for ai,alpha in enumerate(M.MASSES):
            x,_,_=M.prepare(source,alpha,setup); near=(1/x[:,1]).numpy()<2
            w=np.where(near,alpha/near.sum(),(1-alpha)/(~near).sum()); ax=axes[si,ai]
            for arm in M.ARMS:
                for seed in F.A.INITS:
                    saved=R.trials.load(M.directory(alpha)/'runs'/f's{source}-{arm}-i{seed}.pt')
                    model=B.Encoder().double(); model.load_state_dict(saved['model'])
                    with torch.no_grad(): y=model(x.double()).numpy(); curve=model(gx).numpy()
                    mean=w@y; sd=np.sqrt(w@(y-mean)**2); orient=np.sign(np.corrcoef(q.numpy(),curve)[0,1])
                    label=f'{"ordinary SIGReg" if arm=="original" else "far-shift removed"}, init {seed}'
                    ax.plot(q.exp().numpy(),orient*(curve-mean)/sd,
                            color='#2367b4' if arm=='original' else '#d55e00',
                            linestyle='-' if seed==131 else '--',label=label)
            ax.axvspan(1,2,color='gray',alpha=.1); ax.axvline(2,color='gray',lw=.7)
            ax.set_xscale('log'); ax.set_title(f'Profile {source}; near mass {alpha:.1%}')
            ax.set_xlabel('distance'); ax.set_ylabel('oriented code, target-law mean 0 / SD 1')
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Changing only near mass switches dependence on the far-shift gradient')
    fig.tight_layout(); fig.savefig(M.OUT/'mass_crossover.png',dpi=170); plt.close(fig)
    print(M.OUT/'mass_crossover.png')


if __name__=='__main__': main()
