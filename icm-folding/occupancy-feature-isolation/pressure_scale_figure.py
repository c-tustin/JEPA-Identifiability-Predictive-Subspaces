"""Display the audited reversal endpoint alongside code scale; no metric filtering."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/'output/pressure-factorial'


def main():
    s=json.loads((OUT/'summary.json').read_text())
    assert json.loads((OUT/'verification.json').read_text())['passed']
    masks=[g['mask'] for g in s['groups']]; cols=[(l,i) for l in ('m0.75','m0.875') for i in (131,133)]
    value=lambda key: np.array([[next(r[key] for r in s['rows'] if (r['mask'],r['law'],r['init'])==(m,l,i))
                                for l,i in cols] for m in masks])
    b=value('backward_fraction'); sd=value('std')
    fig,axes=plt.subplots(1,2,figsize=(11,8),sharey=True)
    for ax,z,title,cmap,lo,hi in [(axes[0],b,'Relative reversal (registered endpoint)','magma',0,.5),
                                 (axes[1],np.log10(sd),'Code scale: log10 SD on distance grid','viridis',-5,1.5)]:
        im=ax.imshow(z,aspect='auto',cmap=cmap,vmin=lo,vmax=hi)
        ax.set_xticks(range(4),[f'{l}\ni{i}' for l,i in cols]); ax.set_yticks(range(16),masks)
        ax.set_title(title,fontsize=10)
        fig.colorbar(im,ax=ax,shrink=.85)
    for i in range(16):
        for j in range(4):
            axes[0].text(j,i,f'{b[i,j]:.3f}',ha='center',va='center',fontsize=7,color='cyan')
            axes[1].text(j,i,f'{sd[i,j]:.2g}',ha='center',va='center',fontsize=7,color='white' if sd[i,j]<.1 else 'black')
    axes[0].set_ylabel('near shift / near scale / far shift / far scale')
    fig.suptitle('A relative reversal can survive collapse: retain both measurements',fontsize=12)
    fig.tight_layout(); fig.savefig(OUT/'factorial_with_scale.png',dpi=160); plt.close(fig)
    print(OUT/'factorial_with_scale.png')


if __name__=='__main__': main()
