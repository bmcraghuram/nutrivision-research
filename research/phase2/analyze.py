"""Reanalyze published, real per-image evidence without weights or dataset access.

Image bootstrap conditions on fitted models, category composition and fixed policies.
All heads share the same sampled image indices; heads are never pseudo-replicates.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ARCHITECTURES=('swin_t','convnext_tiny','efficientnet_v2_s','dinov2_vits14')
METHODS=('confidence','inverse_entropy','energy','embedding_distance','mahalanobis','nearest_neighbor')
SEEDS=(42,43,44)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def probabilities(z, temperature):
    z=np.asarray(z,dtype=float)/temperature;z=z-z.max(1,keepdims=True)
    p=np.exp(z);return p/p.sum(1,keepdims=True)


def auc(known,score):
    order=np.argsort(score,kind='stable');values=np.asarray(score)[order]
    _,starts,counts=np.unique(values,return_index=True,return_counts=True)
    ranks=np.repeat(starts+(counts+1)/2,counts);positive=np.asarray(known)[order]
    n=int(positive.sum());m=len(positive)-n
    return float((ranks[positive].sum()-n*(n+1)/2)/(n*m)) if n and m else None


def f1(y,pred):
    cm=np.bincount(10*y+pred,minlength=100).reshape(10,10)
    denominator=cm.sum(0)+cm.sum(1)
    return float(np.divide(2*cm.diagonal(),denominator,out=np.zeros(10),where=denominator>0).mean())


def performance(z,y,temperature,score,cutoff,with_auc=True):
    z=np.asarray(z,dtype=np.float64)
    known=y>=0;pred=z.argmax(1);p=probabilities(z,temperature);accepted=score>=cutoff
    confidence=p[known].max(1);correct=pred[known]==y[known];bins=np.minimum((confidence*15).astype(int),14)
    scaled=z[known]/temperature;maximum=scaled.max(1)
    nll=maximum+np.log(np.exp(scaled-maximum[:,None]).sum(1))-scaled[np.arange(known.sum()),y[known]]
    result=dict(macro_f1=f1(y[known],pred[known]),accuracy=float(correct.mean()),nll=float(nll.mean()),
                brier=float(np.square(p[known]-np.eye(10)[y[known]]).sum(1).mean()),
                ece=float(sum(np.mean(bins==b)*abs(correct[bins==b].mean()-confidence[bins==b].mean()) for b in range(15) if np.any(bins==b))),
                known_coverage=float(accepted[known].mean()),
                accepted_known_error=float((pred[known&accepted]!=y[known&accepted]).mean()) if np.any(known&accepted) else None,
                unknown_acceptance=float(accepted[~known].mean()) if (~known).any() else None)
    if with_auc:result['ood_auroc']=auc(known,score)
    return result


def interval(values,estimate):
    low,high=np.quantile(values,[.025,.975])
    return dict(estimate=float(estimate),lower_95=float(low),upper_95=float(high))


def binomial_interval(events,total):
    """Wilson 95% reference interval, including nonzero uncertainty at zero events."""
    if total<0 or events<0 or events>total:raise ValueError('Invalid binomial counts')
    if total==0:return dict(events=events,total=total,estimate=None,lower_95=None,upper_95=None)
    z=1.959963984540054;p=events/total;denominator=1+z*z/total
    center=(p+z*z/(2*total))/denominator
    margin=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return dict(events=events,total=total,estimate=p,lower_95=0. if events==0 else float(max(0,center-margin)),
                upper_95=1. if events==total else float(min(1,center+margin)))


def grouped_samples(classes,rng):
    return np.concatenate([rng.choice(ids,len(ids),replace=True) for ids in (np.flatnonzero(classes==c) for c in sorted(set(classes)))])


def rejection_metrics(a,method,cutoff,ids):
    y=a['labels'][ids];known=y>=0;accepted=a[method][ids]>=cutoff;pred=a['logits'][ids].argmax(1)
    return np.array([accepted[known].mean(),(pred[known&accepted]!=y[known&accepted]).mean() if np.any(known&accepted) else np.nan,accepted[~known].mean()])


def analyze(root,bootstraps=1000):
    root=Path(root);selection=load(root/'selection.json')
    if selection['test_used'] or selection['audit_used_for_selection']:raise ValueError('Selection used forbidden evaluation data')
    bundle={};reports={};tables=[];calibration=[]
    for arch in ARCHITECTURES:
        bundle[arch]=[];reports[arch]=[]
        for seed in SEEDS:
            folder=root/arch/f'head_seed{seed}';report=load(folder/'report.json')
            with np.load(folder/'predictions.npz',allow_pickle=False) as p:a={k:p[k] for k in p.files}
            p=probabilities(a['logits'],report['temperature']);maximum=a['logits'].max(1)
            recomputed=dict(confidence=p.max(1),inverse_entropy=1+(p*np.log(np.clip(p,1e-300,1))).sum(1)/np.log(10),
                            energy=maximum+np.log(np.exp(a['logits']-maximum[:,None]).sum(1)))
            for key,score in recomputed.items():np.testing.assert_allclose(a[key],score,rtol=1e-10,atol=1e-10)
            for method in METHODS:
                calibrated=np.sort(a[method][a['role']=='calibration']);cutoff=calibrated[len(calibrated)-int(np.ceil(.8*len(calibrated)))]
                if cutoff!=report['thresholds'][method]:raise ValueError('Threshold not fit to known calibration only')
            bundle[arch].append(a);reports[arch].append(report)
            for method in METHODS:
                for role in ('select','audit'):
                    take=a['role']==role
                    actual=performance(a['logits'][take],a['labels'][take],report['temperature'],a[method][take],report['thresholds'][method])
                    for key,value in actual.items():
                        expected=report['results'][method][role][key]
                        if value is None and expected is None:continue
                        if not np.isclose(value,expected,rtol=1e-8,atol=1e-9):raise ValueError(f'Reanalysis mismatch {arch} {seed} {method} {role} {key}')
                    tables.append(dict(architecture=arch,seed=seed,method=method,role=role,temperature=report['temperature'],threshold=report['thresholds'][method],**actual))
            take=(a['role']=='audit')&(a['labels']>=0)
            for temperature,name in [(1.,'raw'),(report['temperature'],'temperature_scaled')]:
                value=performance(a['logits'][take],a['labels'][take],temperature,np.ones(take.sum()),0.)
                calibration.append(dict(architecture=arch,seed=seed,condition=name,**{k:value[k] for k in ('nll','brier','ece')}))
    reference=bundle[ARCHITECTURES[0]][0]
    for rows in bundle.values():
        for row in rows:
            for key in ('sample_ids','labels','source_classes','role','image_sha256'):
                if not np.array_equal(row[key],reference[key]):raise ValueError('Unpaired image order')
    audit_ids=np.flatnonzero(reference['role']=='audit');known_ids=audit_ids[reference['labels'][audit_ids]>=0]
    category=reference['source_classes'][audit_ids];rng=np.random.default_rng(20261205)
    # Paired image bootstrap keeps all three seed predictions together.
    classification={a:[] for a in ARCHITECTURES};policies={m:[] for m in METHODS};chosen=selection['architecture']
    for _ in range(bootstraps):
        ids=audit_ids[grouped_samples(category,rng)];known=ids[reference['labels'][ids]>=0]
        for arch in ARCHITECTURES:
            classification[arch].append(np.mean([f1(row['labels'][known],row['logits'][known].argmax(1)) for row in bundle[arch]]))
        for method in METHODS:
            policies[method].append(np.mean([rejection_metrics(row,method,r['thresholds'][method],ids) for row,r in zip(bundle[chosen],reports[chosen])],axis=0))
    comparison=[]
    base=np.asarray(classification['swin_t'])
    means={arch:float(np.mean([f1(row['labels'][known_ids],row['logits'][known_ids].argmax(1)) for row in bundle[arch]])) for arch in ARCHITECTURES}
    for arch in ARCHITECTURES:
        comparison.append(dict(architecture=arch,audit_macro_f1=interval(classification[arch],means[arch]),
                               difference_vs_swin=interval(np.asarray(classification[arch])-base,means[arch]-means['swin_t'])))
    policy_comparison=[];baseline=np.asarray(policies['confidence'])
    for method in METHODS:
        estimate=np.mean([rejection_metrics(row,method,r['thresholds'][method],audit_ids) for row,r in zip(bundle[chosen],reports[chosen])],axis=0)
        baseline_est=np.mean([rejection_metrics(row,'confidence',r['thresholds']['confidence'],audit_ids) for row,r in zip(bundle[chosen],reports[chosen])],axis=0)
        values=np.asarray(policies[method]);names=('known_coverage','accepted_known_error','unknown_acceptance')
        policy_comparison.append(dict(method=method,**{key:interval(values[:,j],estimate[j]) for j,key in enumerate(names)},
                                      unknown_acceptance_difference_vs_confidence=interval(values[:,2]-baseline[:,2],estimate[2]-baseline_est[2])))
    individual=SEEDS.index(selection['seed']);a=bundle[chosen][individual];r=reports[chosen][individual];method=selection['method']
    conditional=[];cal=np.flatnonzero(a['role']=='calibration');rng=np.random.default_rng(20261206)
    for _ in range(bootstraps):
        ids=cal[grouped_samples(a['source_classes'][cal],rng)];scores=np.sort(a[method][ids]);cutoff=scores[len(scores)-int(np.ceil(.8*len(scores)))]
        conditional.append([cutoff,*rejection_metrics(a,method,cutoff,audit_ids)])
    conditional=np.asarray(conditional);estimate=[r['thresholds'][method],*rejection_metrics(a,method,r['thresholds'][method],audit_ids)]
    threshold_uncertainty={key:interval(conditional[:,j],estimate[j]) for j,key in enumerate(('threshold','known_coverage','accepted_known_error','unknown_acceptance'))}
    single_head_intervals={};labels=a['labels'][audit_ids];known=labels>=0;correct=a['logits'][audit_ids].argmax(1)==labels
    for candidate in METHODS:
        accepted=a[candidate][audit_ids]>=r['thresholds'][candidate]
        single_head_intervals[candidate]=dict(known_coverage=binomial_interval(int((accepted&known).sum()),int(known.sum())),
                                             accepted_known_error=binomial_interval(int((accepted&known&~correct).sum()),int((accepted&known).sum())),
                                             unknown_acceptance=binomial_interval(int((accepted&~known).sum()),int((~known).sum())))
    categories=[]
    classes=load(root/'protocol.json')['known'];predicted=a['logits'].argmax(1)
    for cls in sorted(set(a['source_classes'][audit_ids])):
        ids=audit_ids[a['source_classes'][audit_ids]==cls];accepted=a[method][ids]>=r['thresholds'][method];known=a['labels'][ids]>=0
        categories.append(dict(category=cls,n=len(ids),known=bool(known.all()),acceptance=float(accepted.mean()),
                               accuracy=float((predicted[ids]==a['labels'][ids]).mean()) if known.all() else None,
                               predicted_class_counts={label:int(np.sum(predicted[ids]==j)) for j,label in enumerate(classes)},
                               accepted_predicted_class_counts={label:int(np.sum(accepted&(predicted[ids]==j))) for j,label in enumerate(classes)}))
    known=audit_ids[a['labels'][audit_ids]>=0];confusion=np.bincount(10*a['labels'][known]+predicted[known],minlength=100).reshape(10,10)
    # Extreme examples are descriptive inspected development cases, not an unbiased sample.
    wrong=(a['labels']>=0)&(a['role']=='audit')&(a['logits'].argmax(1)!=a['labels'])
    unknown=(a['labels']<0)&(a['role']=='audit')
    failures={}
    for kind,mask in [('confident_known_errors',wrong),('accepted_unfamiliar',unknown&(a[method]>=r['thresholds'][method]))]:
        ids=np.flatnonzero(mask);ids=ids[np.argsort(-a[method][ids])][:20]
        failures[kind]=[dict(sample_id=str(a['sample_ids'][i]),source_class=str(a['source_classes'][i]),
                             predicted_class=load(root/'protocol.json')['known'][int(a['logits'][i].argmax())],
                             score=float(a[method][i]),confidence=float(a['confidence'][i])) for i in ids]
    result=dict(scope='Development audit after frozen selection. Conditional image intervals; no final-test inference.',bootstraps=bootstraps,
                interval_method='95% percentile, within-source-category paired image bootstrap; all head seeds retained together; no multiplicity correction',
                architecture_comparisons=comparison,policy_architecture=chosen,policy_comparisons=policy_comparison,
                threshold_uncertainty=threshold_uncertainty,
                single_head_binomial_intervals=single_head_intervals,
                binomial_interval_scope='Selected head only: Wilson 95% pooled-binomial reference intervals. Supplement degenerate zero-event image bootstrap; not capture-group or new-category risk bounds.',
                threshold_uncertainty_scope='Known calibration images resampled within category; fixed temperature, fitted encoder/head/geometry and audit images. Does not include temperature-fit or model-selection uncertainty.',
                category_results=categories,classification_confusion=confusion.tolist(),class_order=classes,failures=failures)
    write(root/'analysis.json',result)
    # Secondary evidence is verified but never allowed to reselect the candidate.
    secondary_checks=0
    for subfolder in ('data_ablation','adaptation','pilot_diagnosis'):
        for path in sorted((root/subfolder).glob('*/report.json')):
            report=load(path)
            with np.load(path.with_name('predictions.npz'),allow_pickle=False) as source:data={k:source[k] for k in source.files}
            if subfolder=='data_ablation':
                if not np.array_equal(data['sample_ids'],reference['sample_ids']) or not np.array_equal(data['role'],reference['role']):raise ValueError('Unpaired data ablation')
                checks=[(data['logits'][data['role']==role],data['labels'][data['role']==role],report['temperature'],data['confidence'][data['role']==role],report['threshold'],report['results'][role]) for role in ('select','audit')]
            elif subfolder=='adaptation':
                checks=[(data[k],data['labels'],1.,np.ones(len(data['labels'])),0.,report[k]) for k in ('initial','final')]
            else:
                checks=[(data[k],data['labels'],1.,np.ones(len(data['labels'])),0.,expected) for k,expected in report['results'].items()]
            for logits,labels,temperature,score,cutoff,expected in checks:
                for key,value in performance(logits,labels,temperature,score,cutoff).items():
                    if value is None and expected[key] is None:continue
                    if not np.isclose(value,expected[key],rtol=1e-8,atol=1e-9):raise ValueError(f'Secondary reanalysis mismatch {path} {key}')
                secondary_checks+=1
    write(root/'numerical_verification.json',dict(status='passed',primary_conditions=144,secondary_conditions=secondary_checks,
                                               models_or_images_loaded=False,selection_changed=False,
                                               scope='Recomputed classification/calibration/rejection metrics from saved real logits and scores, including negative interventions. Geometry score extraction itself needs private feature banks.'))
    for name,rows in [('metrics',tables),('calibration',calibration)]:
        with (root/f'{name}.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Verified all saved metrics and generated paired uncertainty analysis',flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('research/results/phase2_v1'));p.add_argument('--bootstraps',type=int,default=1000)
    args=p.parse_args();analyze(args.root,args.bootstraps)
