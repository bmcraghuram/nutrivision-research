"""Publish verified, immutable-cohort evidence and exploratory analyses; never fit."""
from datetime import datetime,timezone
from pathlib import Path
import csv
import html
import shutil
import numpy as np
from research.phase3.common import ROOT,PUBLIC,read,write,sha,frozen_identity
from research.phase2.analyze import performance,probabilities,grouped_samples,interval,binomial_interval


def arrays(path):
    with np.load(path,allow_pickle=False) as source:return {k:source[k] for k in source.files}


def copy(relative):
    destination=PUBLIC/relative;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,destination)


def csvwrite(name,rows):
    with (PUBLIC/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def calibration_intervals(a,identity):
    """Separate descriptive analysis, conditional on the frozen model and policy."""
    rng=np.random.default_rng(20261215);y=a['labels'];known=y>=0;z=a['logits'].astype(float);result={}
    for temperature,name in [(1.,'raw'),(identity['temperature'],'scaled')]:
        p=probabilities(z,temperature);pred=z.argmax(1);bins=np.minimum((p.max(1)*15).astype(int),14)
        scaled=z/temperature;maximum=scaled.max(1)
        loss=maximum+np.log(np.exp(scaled-maximum[:,None]).sum(1))-scaled[np.arange(len(y)),np.maximum(y,0)]
        brier=np.square(p-np.eye(10)[np.maximum(y,0)]).sum(1)
        def estimate(ids):
            take=ids[known[ids]];correct=pred[take]==y[take];confidence=p[take].max(1);b=bins[take]
            return [loss[take].mean(),brier[take].mean(),sum(np.mean(b==j)*abs(correct[b==j].mean()-confidence[b==j].mean()) for j in range(15) if (b==j).any())]
        values=np.array([estimate(grouped_samples(a['source_classes'],rng)) for _ in range(2000)]);point=estimate(np.arange(len(y)))
        result[name]={key:interval(values[:,j],point[j]) for j,key in enumerate(('nll','brier','ece'))}
    return result


def subsets(a,records,identity):
    y=a['labels'];prediction=a['logits'].argmax(1);accept=a['embedding_distance']>=identity['cutoff'];multi=np.array([r['annotation']['multiple_foods'] for r in records]);present=np.array([r['annotation']['known_food_present'] for r in records])
    strong=np.array([r['provenance']['capture_evidence']=='matching_camera_and_page_year' for r in records]);result=[]
    for name,take in [('known_single_food',(y>=0)&~multi),('known_multiple_food',(y>=0)&multi),
                      ('unfamiliar_without_visible_known_side_food',(a['kinds']=='unfamiliar')&~present),('unfamiliar_with_known_side_food',(a['kinds']=='unfamiliar')&present),
                      ('camera_supported_known',(y>=0)&strong),('camera_supported_unknown',(y<0)&strong),('page_date_only_known',(y>=0)&~strong),('page_date_only_unknown',(y<0)&~strong)]:
        n=int(take.sum());known=bool(n and (y[take]>=0).all());wrong=int(np.sum(take&(prediction!=y)))
        result.append(dict(subset=name,n=n,accuracy=binomial_interval(n-wrong,n) if known else None,
                           acceptance=binomial_interval(int(np.sum(take&accept)),n),scope='Descriptive post hoc subgroup; small and correlated; not a causal comparison.'))
    return result


def publish():
    identity=frozen_identity();protocol=read(ROOT/'protocol.json')
    if identity!=protocol['identity']:raise ValueError('Candidate changed')
    reports={};bundles={};rows=[];extras={}
    head=arrays('research/results/phase2_v1/candidate/linear_head.npz');geometry=arrays('research/results/phase2_v1/candidate/geometry.npz')
    for name in ('official','external'):
        if read(ROOT/name/'STATUS.json')['status']!='complete':raise ValueError('Incomplete cohort')
        report=read(ROOT/name/'report.json');a=arrays(ROOT/name/'predictions.npz');bundles[name]=a;reports[name]=report
        if sha(ROOT/name/'predictions.npz')!=report['predictions_sha256']:raise ValueError('Prediction evidence changed')
        z=a['features']@head['weight'].T+head['bias'];np.testing.assert_allclose(a['logits'],z,atol=3e-6,rtol=3e-5)
        x=a['features'].astype(float);x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        np.testing.assert_allclose(a['embedding_distance'],np.max(x@geometry['prototypes'].T,axis=1),atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(a['confidence'],probabilities(a['logits'],identity['temperature']).max(1),atol=1e-12,rtol=1e-12)
        for method,key in [('prototype_cosine','primary'),('fixed_max_probability','fixed_confidence_secondary')]:
            score=a['embedding_distance'] if key=='primary' else a['confidence'];cut=identity['cutoff'] if key=='primary' else identity['confidence_cutoff']
            actual=performance(a['logits'],a['labels'],identity['temperature'],score,cut)
            for k,v in actual.items():
                if v is not None and not np.isclose(v,report[key][k],atol=1e-12):raise ValueError('Metric mismatch')
            rows.append(dict(cohort=name,policy=method,n_known=report['n_known'],n_unknown=report['n']-report['n_known'],**actual))
        extras[name]=dict(calibration_intervals=calibration_intervals(a,identity))
        for file in ('report.json','predictions.npz','configuration.json','inference_started.json','STATUS.json'):copy(Path(name)/file)
        # UI-compatible evaluation record, separate from the immutable deployment contract.
        folder=PUBLIC/'application_evaluations'/name;folder.mkdir(parents=True,exist_ok=True);p=report['primary']
        ui=dict(created_at=read(ROOT/name/'inference_started.json')['created_utc'],policy_sha256=identity['deployment_sha256'],policy=dict(method=identity['method']),
                metrics=dict(accuracy_id=p['accuracy'],coverage_id=p['known_coverage'],error_rate_accepted_id=p['accepted_known_error'],acceptance_rate_ood=p['unknown_acceptance']),
                scope=report['scope'],research_report='docs/Consolidated_Research_Report.md',model_sha256=identity['model_sha256'])
        write(folder/'report.json',ui);write(folder/'STATUS.json',dict(status='complete'))
        content='<!doctype html><meta charset="utf-8"><title>NutriVision fixed evaluation</title><h1>'+name.title()+'</h1><p>'+html.escape(report['scope'])+'</p><p>Frozen Phase 2 model and decision policy; no post-evaluation tuning.</p><pre>'+html.escape(__import__('json').dumps(ui,indent=2))+'</pre>'
        (folder/'report.html').write_text(content,encoding='utf-8',newline='\n')
    records=read(ROOT/'external_manifest.json');extras['external']['subsets']=subsets(bundles['external'],records,identity)
    provenance=[dict(sample_id=r['sample_id'],source_class=r['source_class'],kind=r['kind'],**{k:r['provenance'][k] for k in ('artist','license','license_url','page_url','original_url','capture_date','capture_evidence')}) for r in records]
    csvwrite('external_attribution.csv',provenance);csvwrite('confirmation_metrics.csv',rows)
    for relative in ['protocol.json','frozen_audit.json','official_manifest.json','external_manifest.json','external_manifest.seal.json',
                     'external_review/annotations.json','external_review/review_summary.json','external_review/proposed.json']:
        copy(relative)
    for acquisition in ('external_acquisition','external_acquisition_v2'):
        for file in ('configuration.json','candidates.json','exclusions.json','acquisition_summary.json'):copy(Path(acquisition)/file)
    # Verify the tighter date validator against every retained raw API page.
    from research.phase3.acquire_external import metadata_eligibility
    pages={}
    for file in (ROOT/'external_acquisition_v2/api_cache').glob('*.json'):
        pages.update({p['pageid']:p for p in read(file).get('query',{}).get('pages',{}).values()})
    for row in records:metadata_eligibility(pages[row['provenance']['page_id']],protocol['external']['licenses'])
    write(PUBLIC/'external_review/included_api_metadata.json',[pages[r['provenance']['page_id']] for r in records])
    extras['external']['metadata_revalidation']='All included images pass license/own-work/post2023/not-future/conflicting-camera-year checks against cached API responses.'
    write(PUBLIC/'supplementary_analysis.json',extras)
    stressrows=[];stress=ROOT/'exploratory_stress';clean=arrays(stress/'clean/predictions.npz');rng=np.random.default_rng(20261216)
    def measures(a,ids):
        y=a['labels'][ids];k=y>=0;ac=a['embedding_distance'][ids]>=identity['cutoff'];pred=a['logits'][ids].argmax(1)
        return np.array([(pred[k]==y[k]).mean(),ac[k].mean(),ac[~k].mean()])
    for condition in protocol['stress']['transformations']:
        a=arrays(stress/condition/'predictions.npz');np.testing.assert_array_equal(a['sample_ids'],clean['sample_ids'])
        delta=np.array([measures(a,ids)-measures(clean,ids) for ids in [grouped_samples(a['source_classes'],rng) for _ in range(2000)]])
        point=measures(a,np.arange(len(a['labels'])))-measures(clean,np.arange(len(a['labels'])))
        row=dict(condition=condition,**read(stress/condition/'report.json')['primary']);stressrows.append(row)
        write(PUBLIC/'exploratory_stress'/condition/'paired_deltas.json',{key:interval(delta[:,j],point[j]) for j,key in enumerate(('accuracy','known_coverage','unknown_acceptance'))})
        for file in ('report.json','predictions.npz'):copy(Path('exploratory_stress')/condition/file)
    copy(Path('exploratory_stress')/'manifest.json');csvwrite('stress_metrics.csv',stressrows)
    peftrows=[]
    for method in ('lora','adapter'):
        folder=ROOT/'exploratory_peft'/method;r=read(folder/'report.json');a=arrays(folder/'predictions.npz')
        baseline=arrays('research/results/phase2_v1/adaptation/dinov2_vits14_frozen_seed42/predictions.npz')
        np.testing.assert_allclose(a['initial'],baseline['initial'],atol=2e-6,rtol=3e-5)
        for file in ('report.json','history.json','configuration.json','predictions.npz','selected_predictions.npz'):copy(Path('exploratory_peft')/method/file)
        peftrows.append(dict(method=method,trainable_parameters=r['trainable_parameters'],initial_macro_f1=r['initial']['macro_f1'],final_macro_f1=r['final']['macro_f1'],final_nll=r['final']['nll'],selected_macro_f1=r['selected_macro_f1']))
    for method in ('frozen','partial','progressive','discriminative','full'):
        folder=Path('research/results/phase2_v1/adaptation')/f'dinov2_vits14_{method}_seed42';r=read(folder/'report.json')
        peftrows.append(dict(method=method,trainable_parameters=None,initial_macro_f1=r['initial']['macro_f1'],final_macro_f1=r['final']['macro_f1'],final_nll=r['final']['nll'],selected_macro_f1=r['selected_macro_f1']))
    csvwrite('exploratory_adaptation.csv',peftrows)
    # Preserve raw local logs and publish lossless text normalized to UTF8/LF.
    logs=[]
    for file in ROOT.glob('*execution.log'):
        raw=file.read_bytes();encoding='utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-16-le' if b'\x00' in raw[:200] else 'utf-8'
        out=PUBLIC/'logs'/file.name;out.parent.mkdir(exist_ok=True);out.write_text(raw.decode(encoding).replace('\r\n','\n'),encoding='utf-8',newline='\n')
        logs.append(dict(local_path=file.as_posix(),local_sha256=sha(file),published_path=out.as_posix(),published_sha256=sha(out),normalization=encoding+' to UTF8/LF'))
    write(PUBLIC/'log_provenance.json',logs)
    weights=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in (ROOT/'exploratory_peft').rglob('*.pt')]
    write(PUBLIC/'checkpoint_registry.json',dict(checkpoints=weights,storage='Local ignored full selected/last model and optimizer/RNG checkpoints; separately back up. Compact PEFT deltas exported by audit script.'))
    figures(reports,bundles,stressrows,peftrows,identity)
    write(PUBLIC/'publication_validation.json',dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),identity=identity,cohorts={name:r['n'] for name,r in reports.items()},
          verified='Frozen identity, all compact head logits/prototype scores/probabilities, primary/secondary metrics, external metadata eligibility, exploratory baseline initialization equality; no fitting.',paid_compute=False))
    print('Published verified Phase 3 evidence',flush=True)


def figures(reports,bundles,stressrows,peftrows,identity):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','svg.fonttype':'none','pdf.fonttype':42})
    out=PUBLIC/'figures';out.mkdir(exist_ok=True)
    def save(fig,name):
        for extension in ('png','svg','pdf'):fig.savefig(out/(name+'.'+extension),dpi=220)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    keys=['accuracy','known_coverage','accepted_known_error','unknown_acceptance'];x=np.arange(4)
    for j,(name,r) in enumerate(reports.items()):
        val=np.array([r['image_intervals'][k]['estimate'] for k in keys]);lo=np.array([r['image_intervals'][k]['lower_95'] for k in keys]);hi=np.array([r['image_intervals'][k]['upper_95'] for k in keys])
        ax.bar(x+(j-.5)*.35,val*100,.35,label=name,yerr=np.maximum(0,np.array([val-lo,hi-val])*100),capsize=3)
    ax.set_xticks(x,['Known\naccuracy','Known\ncoverage','Accepted known\nerror','Unknown\nacceptance']);ax.set_ylabel('Percent (95% conditional image intervals)');ax.legend();save(fig,'confirmation_operating_points')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,(name,a) in zip(axes,bundles.items()):
        k=a['labels']>=0;correct=a['logits'][k].argmax(1)==a['labels'][k]
        for temperature,label in [(1.,'Raw'),(identity['temperature'],'Development temperature')]:
            confidence=probabilities(a['logits'][k],temperature).max(1);bins=np.minimum((confidence*15).astype(int),14);xx=[];yy=[]
            for b in range(15):
                take=bins==b
                if take.any():xx.append(confidence[take].mean());yy.append(correct[take].mean())
            ax.plot(xx,yy,'o-',label=label,markersize=4)
        ax.plot([0,1],[0,1],'k--',alpha=.4);ax.set(xlabel='Confidence',ylabel='Empirical accuracy',title=name,xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8)
    save(fig,'reliability')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for name,r in reports.items():
        curve=r['risk_coverage'];axes[0].plot([v['coverage'] for v in curve],[v['risk'] for v in curve],label=name)
        for method,key,marker in [('Prototype','primary','o'),('Fixed MSP','fixed_confidence_secondary','s')]:
            p=r[key];axes[1].scatter(p['unknown_acceptance']*100,p['accepted_known_error']*100,label=name+' '+method,marker=marker,s=60)
    axes[0].set(xlabel='Known-food coverage',ylabel='Known selective risk');axes[0].legend();axes[1].set(xlabel='Unknown acceptance (%)',ylabel='Accepted known error (%)');axes[1].legend(fontsize=8);save(fig,'selective_tradeoffs')
    fig,ax=plt.subplots(figsize=(9,5));r=reports['external'];cats=r['per_category'];colors={'known':'#3676a4','unfamiliar':'#cc7c30','nonfood':'#658c52'}
    ax.barh([c['category'].replace('_',' ')+f" (n={c['n']})" for c in cats],[c['acceptance']*100 for c in cats],color=[colors[c['kind']] for c in cats]);ax.set_xlabel('Accepted by unchanged prototype policy (%)');ax.set_title('External categories: blue known / orange unfamiliar / green nonfood');save(fig,'external_categories')
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,(name,r) in zip(axes,reports.items()):
        cm=np.asarray(r['known_confusion']);norm=cm/np.maximum(cm.sum(1,keepdims=True),1);ax.imshow(norm,vmin=0,vmax=1,cmap='Blues');ax.set_xticks(range(10),[c.replace('_',' ') for c in identity['classes']],rotation=90,fontsize=7);ax.set_yticks(range(10),[c.replace('_',' ') for c in identity['classes']],fontsize=7);ax.set(xlabel='Predicted',ylabel='Source label',title=name)
    save(fig,'known_confusions')
    fig,axes=plt.subplots(1,3,figsize=(11,4));names=[r['condition'] for r in stressrows]
    for ax,key in zip(axes,('accuracy','known_coverage','unknown_acceptance')):
        ax.barh(names,[r[key]*100 for r in stressrows]);ax.set_title(key.replace('_',' '));ax.set_xlabel('Percent; 50 known + 50 unfamiliar')
    fig.tight_layout();save(fig,'paired_degradation')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for method in ('lora','adapter'):
        h=read(ROOT/'exploratory_peft'/method/'history.json');axes[0].plot([r['epoch'] for r in h],[r['selection_nll'] for r in h],'o-',label=method)
    axes[0].set(xlabel='Epoch',ylabel='Raw development selection NLL',title='100-image exploratory adaptation');axes[0].legend()
    axes[1].barh([r['method'] for r in peftrows],[r['final_macro_f1'] for r in peftrows]);axes[1].set(xlabel='Final selection macro-F1',xlim=(0,1),title='One seed; ceiling-limited selection set');save(fig,'exploratory_adaptation')


if __name__=='__main__':publish()
