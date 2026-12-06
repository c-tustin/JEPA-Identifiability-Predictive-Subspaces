"""Plot all paired ridge/nonlinear results against the supervised controls."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/closure-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(directory):
    result = json.loads((directory / 'metrics.json').read_text())
    rows = result['runs']
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    modes = ['none', 'weather', 'shuffled_weather']
    for ax, dim in zip(axes, [2, 8]):
        for column, mode in enumerate(modes):
            group = sorted([r for r in rows if r['kind'] == 'frozen' and
                            r['dim'] == dim and r['mode'] == mode], key=lambda r: r['seed'])
            ridge = [r['pilot_checkpoint']['ridge']['rmse'][0] for r in group]
            nonlinear = [r['metrics']['test']['rmse'] for r in group]
            for a, b in zip(ridge, nonlinear):
                ax.plot([column - .13, column + .13], [a, b], color='.75', lw=1, zorder=1)
            for offset, values, color, label in [(-.13, ridge, '#576b82', 'Ridge reader'),
                                                  (.13, nonlinear, '#be6526', 'Nonlinear reader')]:
                ax.scatter(np.full(len(values), column + offset), values, s=25, color=color,
                           label=label if column == 0 else None, zorder=3)
                ax.plot([column + offset - .07, column + offset + .07], [np.mean(values)] * 2,
                        lw=2.5, color=color)
        supervised = np.mean([r['metrics']['test']['rmse'] for r in rows
                              if r['kind'] == 'supervised' and r['dim'] == dim])
        full = np.mean([r['metrics']['test']['rmse'] for r in rows if r['kind'] == 'full_input'])
        ax.axhline(supervised, color='#217a56', ls='--', label='Supervised encoder + head')
        ax.axhline(full, color='#7955a0', ls=':', label='Full-input MLP')
        ax.set(xticks=range(3), xticklabels=['Zero weather', 'Weather', 'Shuffled weather'],
               title=f'{dim}-dimensional bottleneck', xlabel='JEPA predictor input during pretraining')
        ax.grid(axis='y', alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('6-hour pollution forecast RMSE (μg/m³) ↓')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=9)
    figure.suptitle('Frozen nonlinear readers versus matched supervised forecasts', fontsize=13)
    figure.text(.5, .91, 'Exploratory 2014 reuse · points = paired seeds · short bars = seed means',
                ha='center', fontsize=9, color='.35')
    figure.tight_layout(rect=[0, .10, 1, .90])
    figure.savefig(directory / 'comparison.png', dpi=180)
    figure.savefig(directory / 'comparison.pdf')
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    plot(parser.parse_args().output)
