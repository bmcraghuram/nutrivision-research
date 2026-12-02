"""Render saved numerical diagnostics without refitting policies or running models."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(root):
    root=Path(root);data=json.loads((root/'development_analysis.json').read_text())
    summary=root/'development_summary.json' if (root/'development_summary.json').exists() else root/'summary.json'
    runs=json.loads(summary.read_text());lookup={f"{r['architecture']}_seed{r['seed']}":r for r in runs}
    protocol=json.loads((root/'protocol.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    colors=plt.get_cmap('tab20').colors
    for index,curve in enumerate(data['risk_coverage']):
        color=colors[index%len(colors)];name=curve['run'];run=lookup[name]
        axes[0].plot([p[0] for p in curve['points']],[p[1] for p in curve['points']],color=color,linewidth=1.2)
        axes[1].scatter(run['validation']['ece'],run['validation']['nll'],color=color,label=name)
    for ax in axes:ax.grid(alpha=.2)
    axes[0].set(xlabel='Known coverage',ylabel='Accepted known error',title='Development risk–coverage (fixed models)',xlim=(0,1))
    axes[0].set_ylim(bottom=0)
    axes[1].set(xlabel='15-bin ECE',ylabel='Known NLL',title='Calibration diagnostics')
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=7)
    fig.suptitle('CPU pilot / development only' if protocol['args']['pilot_per_class'] else 'Development diagnostics')
    fig.savefig(root/'development_diagnostics.pdf');fig.savefig(root/'development_diagnostics.png',dpi=200);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');render(p.parse_args().root)
