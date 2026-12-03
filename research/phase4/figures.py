"""Publication-format technical figures, all from actual numerical evidence."""
import csv
from pathlib import Path
import numpy as np
from research.phase4.common import PUBLIC,read,arrays
from research.phase2.analyze import probabilities


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight'})
    out=PUBLIC/'figures';out.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg','pdf'):fig.savefig(out/(name+'.'+ext),dpi=220)
        plt.close(fig)
    reports=[read('research/results/phase3_v1/official/report.json'),read('research/results/phase3_v1/external/report.json'),read(PUBLIC/'external_confirmation/report.json')];labels=['Reserved official\n(historical exposure)','Prior external\n98 photos','New confirmation\n156 photos'];keys=['accuracy','known_coverage','accepted_known_error','unknown_acceptance']
    fig,axes=plt.subplots(1,4,figsize=(12,3.5))
    for ax,key in zip(axes,keys):
        v=np.array([r['image_intervals'][key]['estimate'] for r in reports]);lo=np.array([r['image_intervals'][key]['lower_95'] for r in reports]);hi=np.array([r['image_intervals'][key]['upper_95'] for r in reports])
        ax.bar(range(3),v*100,color=['#597991','#b78a52','#286f82'],yerr=np.maximum(0,np.array([v-lo,hi-v])*100),capsize=3);ax.set_xticks(range(3),labels,rotation=45,ha='right',fontsize=8);ax.set_title(key.replace('_',' '));ax.set_ylabel('Percent; conditional image 95% CI')
    save(fig,'confirmation_generalization')
    regions=read(PUBLIC/'external_confirmation/region_results.json');names=list(regions);fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,key in zip(axes,('macro_f1','known_coverage','unknown_acceptance')):
        ax.barh([n.replace('_',' ') for n in names],[regions[n][key]*100 for n in names],color=['#666666']+['#367f96']*4);ax.set_xlabel('Percent');ax.set_title(key.replace('_',' '))
    save(fig,'fixed_region_comparisons')
    with (PUBLIC/'robustness_results.csv').open(newline='') as f:robust=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(7,9));matrix=np.array([[float(r[k])*100 for k in ('accuracy','known_coverage','unknown_acceptance')] for r in robust]);im=ax.imshow(matrix,vmin=0,vmax=100,cmap='cividis',aspect='auto')
    ax.set_yticks(range(len(robust)),[r['condition'].replace('_',' ') for r in robust]);ax.set_xticks(range(3),['Known accuracy','Known coverage','Unknown acceptance'])
    for i in range(len(robust)):
        for j in range(3):ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',color='white' if matrix[i,j]<50 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax,label='Percent: 50 known + 50 unfamiliar source photos');save(fig,'paired_severity_sweep')
    with (PUBLIC/'external_evaluation.csv').open(newline='') as f:rejection=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(7,5))
    for r in rejection:
        ax.scatter(float(r['unknown_acceptance'])*100,float(r['known_coverage'])*100,s=65);ax.annotate(r['method'].replace('_',' '),(float(r['unknown_acceptance'])*100,float(r['known_coverage'])*100),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Source-category unknown acceptance (%)',ylabel='Known-food coverage (%)',title='Previously fixed development thresholds; no confirmation reselection');save(fig,'rejection_operating_points')
    multi=read(PUBLIC/'external_confirmation/multilabel_results.json');fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(multi))
    for j,key in enumerate(('precision','recall','micro_f1')):ax.bar(x+(j-1)*.25,[r[key]*100 for r in multi.values()],.25,label=key.replace('_',' '))
    ax.set_xticks(x,[k.replace('_','\n') for k in multi],fontsize=9);ax.set(ylabel='Percent',title='Exploratory visible-label recognition; 151 weakly annotated photos');ax.legend();save(fig,'weak_multilabel_tradeoffs')
    a=arrays(PUBLIC/'external_confirmation/predictions.npz');known=a['labels']>=0;correct=a['logits'][known].argmax(1)==a['labels'][known];cal=read(PUBLIC/'external_confirmation/calibration_shift.json');fig,axes=plt.subplots(1,2,figsize=(10,4))
    for condition in cal:
        confidence=probabilities(a['logits'][known],condition['temperature']).max(1);bins=np.minimum((confidence*15).astype(int),14);xx=[];yy=[]
        for b in range(15):
            take=bins==b
            if take.any():xx.append(confidence[take].mean());yy.append(correct[take].mean())
        axes[0].plot(xx,yy,'o-',label=condition['condition'],markersize=4)
    axes[0].plot([0,1],[0,1],'k--',alpha=.4);axes[0].set(xlabel='Confidence',ylabel='Known accuracy',xlim=(0,1),ylim=(0,1));axes[0].legend(fontsize=7)
    axes[1].barh([r['condition'] for r in cal],[r['nll'] for r in cal]);axes[1].set(xlabel='Known negative log-likelihood',title='Temperature candidates frozen before confirmation');save(fig,'calibration_under_shift')
    r=reports[-1];fig,axes=plt.subplots(1,2,figsize=(10,4));cm=np.array(r['known_confusion']);axes[0].imshow(cm/np.maximum(cm.sum(1,keepdims=True),1),vmin=0,vmax=1,cmap='Blues');classes=r['identity']['classes'];axes[0].set_xticks(range(10),[c.replace('_',' ') for c in classes],rotation=90,fontsize=7);axes[0].set_yticks(range(10),[c.replace('_',' ') for c in classes],fontsize=7);axes[0].set(xlabel='Prediction',ylabel='Source class',title='New confirmation: normalized confusion')
    curve=r['risk_coverage'];axes[1].plot([p['coverage'] for p in curve],[p['risk'] for p in curve]);axes[1].scatter([r['primary']['known_coverage']],[r['primary']['accepted_known_error']],color='#c27437',label='Unchanged operating point');axes[1].set(xlabel='Known coverage',ylabel='Accepted known error');axes[1].legend(fontsize=8);save(fig,'confirmation_errors_and_risk')
    if (PUBLIC/'adaptation_statistics.json').exists():
        stats=read(PUBLIC/'adaptation_statistics.json');fig,axes=plt.subplots(1,2,figsize=(11,4));xx=np.arange(len(stats));axes[0].bar(xx,[r['mean_audit_macro_f1'] for r in stats],yerr=[r['seed_standard_deviation'] for r in stats],capsize=4)
        for i,r in enumerate(stats):axes[0].scatter([i]*3,r['seed_values'],color='black',s=12)
        axes[0].set_xticks(xx,[r['method'] for r in stats],rotation=45,ha='right');axes[0].set(ylabel='Known development-audit macro-F1',title='Three optimization seeds; dots and seed SD')
        for method in [r['method'] for r in stats]:
            histories=[read(PUBLIC/'adaptation'/f'{method}_seed{seed}'/'history.json') for seed in (42,43,44)];axes[1].plot(range(1,9),np.mean([[h['selection_macro_f1'] for h in history] for history in histories],axis=0),label=method)
        axes[1].set(xlabel='Epoch',ylabel='Mean selection macro-F1',title='250 train / 150 select; warm-start head');axes[1].legend(fontsize=8);save(fig,'adaptation_seeds_and_trajectories')
    if (PUBLIC/'rank_ablation_statistics.json').exists():
        stats=read(PUBLIC/'rank_ablation_statistics.json')['results'];fig,axes=plt.subplots(1,2,figsize=(9,4));xx=np.arange(len(stats))
        axes[0].bar(xx,[r['mean_macro_f1'] for r in stats],yerr=[r['seed_sd'] for r in stats],capsize=4)
        for i,r in enumerate(stats):axes[0].scatter([i]*3,r['seed_values'],s=14,color='black')
        axes[0].set_xticks(xx,[str(r['rank']) for r in stats]);axes[0].set(xlabel='LoRA rank',ylabel='Development-audit macro-F1',title='Three optimization seeds; seed SD')
        for i,r in enumerate(stats):
            delta=r['difference_vs_rank4'];point=delta['estimate'];axes[1].errorbar(i,point,yerr=np.maximum(0,[[point-delta['lower_95']],[delta['upper_95']-point]]),fmt='o',capsize=4)
        axes[1].axhline(0,color='gray',linestyle='--');axes[1].set_xticks(xx,[str(r['rank']) for r in stats]);axes[1].set(xlabel='LoRA rank',ylabel='Macro-F1 difference versus rank 4',title='Paired conditional image intervals')
        fig.suptitle('Post-confirmation exploratory development ablation; rank 4 reused',fontsize=10);save(fig,'exploratory_lora_rank_ablation')
    print('Actual-evidence PNG/SVG/PDF figures generated',flush=True)


if __name__=='__main__':run()
