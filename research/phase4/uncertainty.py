"""Paired conditional intervals for detection, calibration and weak multi-label metrics."""
import csv
import numpy as np
from research.phase4.common import ROOT,PUBLIC,read,write,arrays
from research.phase4.metrics import evaluate,average_precision,fpr95,multilabel
from research.phase2.analyze import probabilities,grouped_samples,auc,interval
from research.phase4.analyze import table


def run():
    a=arrays(PUBLIC/'external_confirmation/predictions.npz');identity=read(ROOT/'protocol.json')['identity'];cal=read(PUBLIC/'external_confirmation/calibration_shift.json');reference=read('research/results/phase2_v1/dinov2_vits14/head_seed42/report.json');y=a['labels'];known=y>=0;pred=a['logits'].argmax(1);rng=np.random.default_rng(20261223)
    ids=[grouped_samples(a['source_classes'],rng) for _ in range(2000)];result={}
    for method,cut in reference['thresholds'].items():
        metric=evaluate(a['logits'],y,a[method],cut,identity['temperature']);values=[]
        for ii in ids:
            k=known[ii];score=a[method][ii];accept=score>=cut;wrong=pred[ii]!=y[ii]
            values.append([auc(k,score),average_precision(~k,-score),average_precision(k,score),fpr95(k,score),accept[k].mean(),wrong[k&accept].mean() if (k&accept).any() else np.nan,accept[~k].mean()])
        values=np.asarray(values);names=['ood_auroc','ood_aupr','id_aupr','fpr_at_known_tpr95','known_coverage','accepted_known_error','unknown_acceptance']
        result[method]={key:interval(values[np.isfinite(values[:,j]),j],metric[key]) for j,key in enumerate(names)}
    calibration={};per_image={}
    for row in cal:
        t=row['temperature'];z=a['logits'].astype(float)/t;maximum=z.max(1);p=probabilities(a['logits'],t);confidence=p.max(1);bins=np.minimum((confidence*15).astype(int),14);loss=maximum+np.log(np.exp(z-maximum[:,None]).sum(1))-z[np.arange(len(y)),np.maximum(y,0)];brier=np.square(p-np.eye(10)[np.maximum(y,0)]).sum(1);per_image[row['condition']]=loss
        def stats(ii):
            take=ii[known[ii]];b=bins[take];c=pred[take]==y[take];conf=confidence[take]
            return [loss[take].mean(),brier[take].mean(),sum(np.mean(b==j)*abs(c[b==j].mean()-conf[b==j].mean()) for j in range(15) if (b==j).any())]
        values=np.array([stats(ii) for ii in ids]);point=stats(np.arange(len(y)));calibration[row['condition']]={key:interval(values[:,j],point[j]) for j,key in enumerate(['nll','brier','ece'])}
    for condition,loss in per_image.items():
        delta=loss-per_image['frozen_development'];values=[delta[ii[known[ii]]].mean() for ii in ids]
        calibration[condition]['paired_nll_difference_vs_original']=interval(values,delta[known].mean())
    multi={};systems={name:arrays(PUBLIC/'external_confirmation'/(name+'_multilabel.npz')) for name in ('single','five_crop_union','component_plus_single')};eligible=systems['single']['eligible'];categories=a['source_classes'][eligible];truth=systems['single']['truth'][eligible];predictions={name:s['predicted'][eligible] for name,s in systems.items()};base=multilabel(predictions['single'],truth,.5);rng=np.random.default_rng(20261224);samples={name:[] for name in systems}
    for _ in range(2000):
        ii=grouped_samples(categories,rng)
        for name,output in predictions.items():samples[name].append(multilabel(output[ii],truth[ii],.5)['micro_f1'])
    for name,output in predictions.items():
        point=multilabel(output,truth,.5)['micro_f1'];multi[name]=dict(micro_f1=interval(samples[name],point),paired_difference_vs_single=interval(np.asarray(samples[name])-np.asarray(samples['single']),point-base['micro_f1']),
            scope='Exploratory contrast on weak annotations, not a development-selected multi-label winner or independent expert confirmation. No multiplicity-adjusted significance claim.')
    write(PUBLIC/'expanded_uncertainty.json',dict(rejection=result,calibration=calibration,weak_multilabel=multi,repetitions=2000,
        scope='Same within-source-category image resamples across comparators, fixed fitted models and thresholds; no population, recipe-label, pretraining or selection uncertainty. Sparse strata may understate broader variation. FPR95 is diagnostic only; AP depends on prevalence.',
        unknown_prevalence=float((~known).mean())))
    # Disambiguate sampling seed from the actual trained model seed in severity tables.
    with (PUBLIC/'robustness_results.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    for row in rows:row['seed']=42;row['sampling_seed']=20261221
    table(PUBLIC/'robustness_results.csv',rows)
    print('Paired OOD/calibration/multi-label uncertainty completed',flush=True)


if __name__=='__main__':run()
