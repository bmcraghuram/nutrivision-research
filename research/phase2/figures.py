"""Static scientific figures from completed real compact evidence only."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.phase2.analyze import ARCHITECTURES, METHODS, SEEDS, load, probabilities

LABELS=dict(swin_t='Swin-Tiny',convnext_tiny='ConvNeXt-Tiny',efficientnet_v2_s='EfficientNetV2-S',dinov2_vits14='DINOv2 ViT-S/14')


def render(root):
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    def save(fig,name):
        fig.tight_layout()
        for suffix in ('png','svg','pdf'):fig.savefig(out/f'{name}.{suffix}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    with (root/'metrics.csv').open() as stream:metrics=list(csv.DictReader(stream))
    selection=load(root/'selection.json');arch=selection['architecture'];seed=selection['seed'];report=load(root/arch/f'head_seed{seed}/report.json')
    with np.load(root/arch/f'head_seed{seed}/predictions.npz',allow_pickle=False) as source:a={k:source[k] for k in source.files}
    audit=a['role']=='audit';known=a['labels']>=0
    fig,ax=plt.subplots(figsize=(7,3.4))
    for offset,role,color in [(-.14,'select','#446fa1'),(.14,'audit','#bd5f3b')]:
        for i,name in enumerate(ARCHITECTURES):
            values=[float(r['macro_f1']) for r in metrics if r['architecture']==name and r['method']=='confidence' and r['role']==role]
            ax.scatter(np.full(3,i+offset),values,s=20,color=color,alpha=.65)
            ax.errorbar(i+offset,np.mean(values),yerr=np.std(values,ddof=1),fmt='_',ms=13,color=color,capsize=3,label=role if i==0 else None)
    ax.set_xticks(range(4),[LABELS[v] for v in ARCHITECTURES]);ax.set_ylabel('Known macro-F1');ax.legend();ax.set_title('Fixed encoders, 5,993 training images; 3 independent heads\nPoints: heads; bars: head-seed SD, not confidence intervals')
    save(fig,'architecture_quality')
    fig,axes=plt.subplots(2,2,figsize=(8,5),sharex=True,sharey=True)
    for ax,name in zip(axes.flat,ARCHITECTURES):
        for s in SEEDS:
            history=load(root/name/f'head_seed{s}/history.json');ax.plot([r['epoch'] for r in history],[r['selection_macro_f1'] for r in history],label=str(s),lw=1)
        ax.set_title(LABELS[name]);ax.set_xlabel('Head optimization epoch');ax.set_ylabel('Known selection macro-F1')
    axes.flat[0].legend(title='Seed',fontsize=7);save(fig,'head_training')
    fig,axes=plt.subplots(2,3,figsize=(10,5.5))
    for ax,method in zip(axes.flat,METHODS):
        for mask,label,color in [(audit&known,'Known','#446fa1'),(audit&~known,'Unfamiliar','#bd5f3b')]:
            ax.hist(a[method][mask],bins=30,density=True,histtype='step',label=label,color=color)
        ax.axvline(report['thresholds'][method],color='black',ls='--',lw=1);ax.set_title(method.replace('_',' '));ax.set_ylabel('Density');ax.set_xlabel('Familiarity score (higher = known)')
    axes.flat[0].legend(fontsize=7);fig.suptitle(f'{LABELS[arch]}, seed {seed}; development audit',y=1.02);save(fig,'score_distributions')
    fig,axes=plt.subplots(1,3,figsize=(10.5,3))
    for method in METHODS:
        scores=a[method][audit];labels=known[audit];order=np.argsort(-scores,kind='stable');s=scores[order];y=labels[order]
        endpoints=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
        tpr=np.r_[0,np.cumsum(y)[endpoints]/y.sum()];fpr=np.r_[0,np.cumsum(~y)[endpoints]/(~y).sum()]
        axes[0].plot(fpr,tpr,label=method.replace('_',' '),lw=1)
        ids=np.flatnonzero(audit&known);ids=ids[np.argsort(-a[method][ids],kind='stable')];values=a[method][ids]
        endpoints=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(ids)-1]
        errors=(a['logits'][ids].argmax(1)!=a['labels'][ids]).cumsum()
        axes[1].plot((endpoints+1)/len(ids),errors[endpoints]/(endpoints+1),lw=1)
        cutoff=report['thresholds'][method];axes[2].scatter(np.mean(a[method][audit&known]>=cutoff),np.mean(a[method][audit&~known]>=cutoff),s=30,label=method.replace('_',' '))
    axes[0].set(xlabel='Unfamiliar acceptance (FPR)',ylabel='Known coverage (TPR)',title='Descriptive score ROC')
    axes[1].set(xlabel='Known coverage',ylabel='Accepted known error',title='Descriptive risk–coverage');axes[1].set_ylim(0,1)
    axes[2].set(xlabel='Known coverage',ylabel='Unfamiliar acceptance',title='Fixed calibration thresholds')
    axes[0].legend(fontsize=6);fig.suptitle(f'{LABELS[arch]}, seed {seed}; no threshold refitting on audit',y=1.03);save(fig,'selective_rejection')
    fig,axes=plt.subplots(2,2,figsize=(7,5.5),sharex=True,sharey=True)
    for ax,name in zip(axes.flat,ARCHITECTURES):
        r=load(root/name/'head_seed42/report.json')
        with np.load(root/name/'head_seed42/predictions.npz',allow_pickle=False) as data:z=data['logits'];y=data['labels'];mask=(data['role']=='audit')&(y>=0)
        for temperature,label in [(1.,'Raw'),(r['temperature'],'Temperature scaled')]:
            p=probabilities(z[mask],temperature);conf=p.max(1);correct=p.argmax(1)==y[mask];bins=np.minimum((conf*10).astype(int),9)
            xx=[];yy=[]
            for b in range(10):
                take=bins==b
                if take.any():xx.append(conf[take].mean());yy.append(correct[take].mean())
            ax.plot(xx,yy,'o-',ms=3,label=label,lw=1)
        ax.plot([0,1],[0,1],color='gray',ls=':');ax.set(title=LABELS[name],xlabel='Mean confidence',ylabel='Accuracy',xlim=(0,1),ylim=(0,1))
    axes.flat[0].legend(fontsize=7);fig.suptitle('Development-audit reliability, seed 42; temperature fit on calibration only',y=1.01);save(fig,'calibration')
    interventions=load(root/'pilot_interventions.json')['results'];fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,name in zip(axes,('efficientnet_v2_s','dinov2_vits14')):
        rows=[r for r in interventions if r['architecture']==name]
        for j,r in enumerate(rows):
            ci=r['difference_vs_head'];ax.hlines(j,ci['lower_95'],ci['upper_95']);ax.plot(ci['estimate'],j,'o')
        ax.set_yticks(range(len(rows)),[r['intervention'].replace('full_','').replace('_',' ') for r in rows],fontsize=7);ax.axvline(0,color='gray',ls=':');ax.set_title(LABELS[name]);ax.set_xlabel('Macro-F1 difference from head stage')
    fig.suptitle('Post hoc pilot interventions: paired image-bootstrap 95% intervals',y=1.02);save(fig,'pilot_interventions')
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for ax,name in zip(axes.flat,ARCHITECTURES):
        rows=load(root/'adaptation'/f'{name}_summary.json')
        for r in rows:ax.plot([x['epoch'] for x in r['history']],[x['selection_macro_f1'] for x in r['history']],label=r['strategy'],marker='.',lw=1)
        ax.axhline(rows[0]['initial']['macro_f1'],ls=':',color='black',label='Initial');ax.set_title(LABELS[name]);ax.set_xlabel('Adaptation epoch');ax.set_ylabel('100-image selection macro-F1');ax.legend(fontsize=6,ncol=2)
    fig.suptitle('Bounded stress study: seed 42, 100 adaptation images; larger-data initial heads',y=1.01);save(fig,'adaptation_trajectories')
    categories=load(root/'analysis.json')['category_results'];fig,ax=plt.subplots(figsize=(8,4))
    ax.barh(range(len(categories)),[r['acceptance'] for r in categories],color=['#446fa1' if r['known'] else '#bd5f3b' for r in categories]);ax.set_yticks(range(len(categories)),[r['category'].replace('_',' ') for r in categories],fontsize=7)
    ax.set(xlabel='Acceptance at frozen policy',xlim=(0,1),title=f'{LABELS[arch]}, {selection["method"]}; development categories');save(fig,'category_acceptance')
    analysis=load(root/'analysis.json');class_names=analysis['class_order'];matrix=np.array(analysis['classification_confusion']);unfamiliar=[r for r in categories if not r['known']]
    unknown=np.array([[r['accepted_predicted_class_counts'][name]/r['n'] for name in class_names] for r in unfamiliar])
    fig,axes=plt.subplots(1,2,figsize=(10,5.5));heatmaps=[matrix/np.maximum(matrix.sum(1,keepdims=True),1),unknown]
    for ax,values,rows,title in zip(axes,heatmaps,[class_names,[r['category'] for r in unfamiliar]],['Known classification, including abstentions','Accepted unfamiliar → known label']):
        im=ax.imshow(values,vmin=0,vmax=1,cmap='Blues',aspect='auto');ax.set_xticks(range(10),[c.replace('_',' ') for c in class_names],rotation=65,ha='right',fontsize=7)
        ax.set_yticks(range(len(rows)),[c.replace('_',' ') for c in rows],fontsize=7);ax.set_title(title,fontsize=9);ax.set_xlabel('Predicted known label');ax.set_ylabel('Source category')
        fig.colorbar(im,ax=ax,fraction=.04,pad=.02,label='Fraction of all source-category images')
    fig.suptitle(f'{LABELS[arch]}, seed {seed}; development audit',y=1.02);save(fig,'failure_confusion')
    ablations=load(root/'data_ablation/summary.json');fig,axes=plt.subplots(1,2,figsize=(8,3.3),sharex=True,sharey=True)
    for name in ARCHITECTURES:
        for ax,role in zip(axes,('select','audit')):
            sizes=(100,500,1500,5993);means=[];deviations=[]
            for count in sizes:
                reports=[r for r in ablations if r['architecture']==name and r['training_images']==count] if count!=5993 else load(root/name/'heads_summary.json')
                values=[r['results'][role]['macro_f1'] if count!=5993 else r['results']['confidence'][role]['macro_f1'] for r in reports]
                means.append(np.mean(values));deviations.append(np.std(values,ddof=1))
            ax.errorbar(sizes,means,yerr=deviations,marker='o',ms=3,capsize=2,label=LABELS[name],lw=1);ax.set(xscale='log',xlabel='Training images',ylabel='Known macro-F1',title=role.capitalize())
    axes[0].legend(fontsize=7);fig.suptitle('Nested data ablation: fixed recipe and 100 epochs; seed SD, unequal updates',y=1.02);save(fig,'data_learning_curves')
    print('Rendered ten real-evidence figures in PNG, SVG and PDF',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('research/results/phase2_v1'));render(p.parse_args().root)
