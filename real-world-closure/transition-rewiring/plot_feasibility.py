"""Plot the executed distribution manipulation, never unrun model outcomes."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/closure-matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/closure-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    result = json.loads((ROOT / 'feasibility.json').read_text())
    rows = result['candidates']['wind_direction']['orientations']['aligned']
    q = [r['q'] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5))
    axes[0].plot(q, [r['weather_to_pollution_given_current_pollution'] for r in rows],
                 'o-', color='#24699b', label='Wind → future pollution, given current pollution')
    axes[0].plot(q, [r['weather_self_mi'] for r in rows], '--', color='#b4652d',
                 label="Wind's own predictability (fixed)")
    axes[0].set(title='Change cross-prediction; hold self-prediction fixed', ylabel='Information (bits)')
    axes[1].plot(q, [r['joint_predictive_mi'] for r in rows], 'o-', color='#24699b',
                 label='Pollution + wind')
    axes[1].axhline(result['fixed_competitor']['target_pc_information'], ls='--', color='#438260',
                    label='Pollution + temperature competitor (fixed)')
    axes[1].set(title='Change which named feature pair is favored', ylabel='Joint predictive information (bits)')
    for ax in axes:
        ax.set(xlabel='Constructed link strength q', xticks=q)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=7, loc='upper left')
    fig.suptitle('Beijing-derived transition rewiring: feasibility passed', fontsize=13)
    fig.text(.5, .89, 'Exact quantities for train-fitted constructed distributions · JEPA retention experiment not run',
             ha='center', fontsize=9, color='.35')
    fig.tight_layout(rect=[0, 0, 1, .87])
    fig.savefig(ROOT / 'feasibility.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
