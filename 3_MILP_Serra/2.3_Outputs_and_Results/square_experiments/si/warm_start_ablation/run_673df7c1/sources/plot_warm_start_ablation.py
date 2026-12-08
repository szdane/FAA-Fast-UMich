"""Plot the recorded SI warm/cold ablation; no optimization is performed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path, help='A run_warm_start_ablation.py result folder')
    args = parser.parse_args()
    folder = args.output_dir.expanduser().resolve()
    rows = json.loads((folder / 'results.json').read_text())
    settings = json.loads((folder / 'settings.json').read_text())
    counts = settings['flights']
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    fig.subplots_adjust(left=.065, right=.99, bottom=.21, top=.77, wspace=.35)
    colors = {'cold': '#7c8792', 'warm': '#187f7a'}
    width = .36
    metrics = [('solve_wall_seconds', 'Capsule solve + validation', 'Seconds (log scale)'),
               ('process_wall_seconds', 'Full process, including start generation', 'Seconds (log scale)'),
               ('objective', 'Incumbent objective', 'Objective (lower is better)')]
    for ax, (metric, title, ylabel) in zip(axes, metrics):
        for arm, offset in [('cold', -width/2), ('warm', width/2)]:
            for index, count in enumerate(counts):
                row = next((r for r in rows if r['flights'] == count and r['arm'] == arm), {})
                value = row.get(metric)
                x = index + offset
                if value is None:
                    ax.text(x, .04, 'No\nincumbent' if metric == 'objective' else 'Unavailable',
                            transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=7)
                    continue
                failed = metric == 'objective' and row.get('validated') is False
                ax.bar(x, value, width=width, color=colors[arm],
                       edgecolor='#b52222' if failed else 'white',
                       hatch='///' if failed else None, linewidth=1.0)
                label = f'{value:.1f}' if value >= 10 else f'{value:.3g}'
                if row.get('status') == 9 and metric != 'objective':
                    label += '\n(limit)'
                ax.annotate(label, (x, value), xytext=(0, 4), textcoords='offset points',
                            ha='center', va='bottom', fontsize=7)
        ax.set(title=title, xlabel='Flights', ylabel=ylabel, xticks=np.arange(len(counts)), xticklabels=counts)
        ax.title.set_fontsize(10)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        if metric != 'objective':
            ax.set_yscale('log')
            values = [r[metric] for r in rows if r.get(metric) is not None and r[metric] > 0]
            if values:
                ax.set_ylim(min(values)/2, max(values)*2.5)
        else:
            ax.margins(y=.2)
    fig.suptitle('SI capsule separation with square end caps: warm start vs cold', fontsize=14, y=.96)
    handles = [Patch(facecolor=colors[arm], label=arm.capitalize()) for arm in ('cold', 'warm')]
    if any(r.get('validated') is False for r in rows):
        handles.append(Patch(facecolor='white', edgecolor='#b52222', hatch='///', label='Failed interval validation'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .91), ncol=3, fontsize=8)
    fig.text(.5, .04,
             f'Capsule budget: {settings["time_limit_seconds"]:g} s per arm; warm precursor: '
             f'{settings["warm_start_time_limit_seconds"]:g} s additional. '
             f'Seed {settings["seed"]}, {settings["threads"]} threads, no weather. '
             'Single repetition; a time limit is not time to optimality.',
             ha='center', fontsize=8)
    for extension in ('png', 'pdf'):
        path = folder / f'ablation.{extension}'
        fig.savefig(path, dpi=180)
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
