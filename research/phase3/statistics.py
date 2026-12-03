"""NumPy-only fixed-model analysis, with category and external group uncertainty."""
import numpy as np
from research.phase2.analyze import performance,interval,grouped_samples,binomial_interval,probabilities,f1,auc


def summarize(path,identity,repetitions=2000,seed=20261213,external=False):
    with np.load(path,allow_pickle=False) as source:a={k:source[k] for k in source.files}
    y=a['labels'];z=a['logits'].astype(float);known=y>=0;score=a['embedding_distance'];cutoff=identity['cutoff'];accepted=score>=cutoff;prediction=z.argmax(1)
    result=dict(n=len(y),n_known=int(known.sum()),n_unfamiliar_food=int(np.sum(a['kinds']=='unfamiliar')),n_nonfood=int(np.sum(a['kinds']=='nonfood')),
                classes_present=sorted(set(y[known].tolist())),primary=performance(z,y,identity['temperature'],score,cutoff),
                fixed_confidence_secondary=performance(z,y,identity['temperature'],a['confidence'],identity['confidence_cutoff']),
                calibration_raw=performance(z,y,1.,score,cutoff),per_category=[],failures=[])
    if len(result['classes_present'])<10:
        result['primary']['macro_f1_all10_including_absent']=result['primary'].pop('macro_f1')
        cm=np.bincount(10*y[known]+prediction[known],minlength=100).reshape(10,10);den=cm.sum(0)+cm.sum(1)
        scores=np.divide(2*cm.diagonal(),den,out=np.zeros(10),where=den>0)
        result['primary']['macro_f1_present_classes']=float(scores[result['classes_present']].mean())
    reference=dict(known_coverage=binomial_interval(int((accepted&known).sum()),int(known.sum())),
                   accepted_known_error=binomial_interval(int((accepted&known&(prediction!=y)).sum()),int((accepted&known).sum())),
                   unknown_acceptance=binomial_interval(int((accepted&~known).sum()),int((~known).sum())))
    result['wilson_reference']=reference
    for cls in sorted(set(a['source_classes'])):
        take=a['source_classes']==cls;ids=np.flatnonzero(take);is_known=bool(known[take].all())
        result['per_category'].append(dict(category=str(cls),n=len(ids),kind=str(a['kinds'][ids[0]]),acceptance=float(accepted[take].mean()),
                                           accuracy=float((prediction[take]==y[take]).mean()) if is_known else None,
                                           accepted_prediction_counts={c:int(np.sum(take&accepted&(prediction==j))) for j,c in enumerate(identity['classes'])}))
    for kind in ('unfamiliar','nonfood'):
        take=a['kinds']==kind
        result[kind+'_rejection']=dict(n=int(take.sum()),acceptance=float(accepted[take].mean()) if take.any() else None,
                                     auroc_against_known=auc(known[known|take],score[known|take]) if take.any() else None)
    rng=np.random.default_rng(seed);samples=[];differences=[]
    def estimates(ids):
        k=known[ids];ac=accepted[ids];wrong=prediction[ids]!=y[ids]
        return np.array([float((~wrong[k]).mean()),f1(y[ids][k],prediction[ids][k]),ac[k].mean(),wrong[k&ac].mean() if (k&ac).any() else np.nan,ac[~k].mean() if (~k).any() else np.nan])
    ids_all=np.arange(len(y));point=estimates(ids_all)
    for _ in range(repetitions):
        ids=grouped_samples(a['source_classes'],rng);samples.append(estimates(ids))
        take=~known[ids];differences.append(np.mean(accepted[ids][take])-np.mean(a['confidence'][ids][take]>=identity['confidence_cutoff']))
    values=np.asarray(samples);names=('accuracy','macro_f1_all10','known_coverage','accepted_known_error','unknown_acceptance')
    result['image_intervals']={key:interval(values[np.isfinite(values[:,j]),j],point[j]) for j,key in enumerate(names) if np.isfinite(point[j])}
    baseline=a['confidence']>=identity['confidence_cutoff']
    result['unknown_difference_vs_fixed_confidence']=interval(differences,np.mean(accepted[~known])-np.mean(baseline[~known])) if (~known).any() else None
    result['interval_scope']=f'{repetitions} within-source-category paired image samples, fixed model/policy; no selection, pretraining, capture-group or new-category uncertainty. Wilson supplements zero-event bootstrap.'
    if external:
        groups=sorted(set(a['groups']));group_samples=[];rng=np.random.default_rng(seed+1)
        for _ in range(repetitions):
            sampled=rng.choice(groups,len(groups),replace=True);ids=np.concatenate([np.flatnonzero(a['groups']==g) for g in sampled])
            if known[ids].any() and (~known[ids]).any():group_samples.append(estimates(ids))
        values=np.array(group_samples)
        result['group_intervals']={key:interval(values[np.isfinite(values[:,j]),j],point[j]) for j,key in enumerate(names) if np.isfinite(point[j])}
        result['group_interval_scope']='Photographer/capture-session cluster resampling; fixed available cohort, not population diversity. Some resamples may omit a class.'
    p=probabilities(z,identity['temperature']);correct=prediction[known]==y[known];ids=np.flatnonzero(known);ids=ids[np.argsort(-score[known],kind='stable')]
    endpoints=np.r_[np.flatnonzero(score[ids][:-1]!=score[ids][1:]),len(ids)-1];errors=np.cumsum(prediction[ids]!=y[ids])
    result['risk_coverage']=[dict(coverage=float((j+1)/len(ids)),risk=float(errors[j]/(j+1))) for j in endpoints]
    result['known_confusion']=np.bincount(10*y[known]+prediction[known],minlength=100).reshape(10,10).tolist()
    for mask,kind in [(known&(prediction!=y),'known_error'),(~known&accepted,'accepted_unknown')]:
        ids=np.flatnonzero(mask);ids=ids[np.argsort(-score[ids])][:20]
        result['failures'] += [dict(sample_id=str(a['sample_ids'][i]),source_class=str(a['source_classes'][i]),predicted_class=identity['classes'][prediction[i]],kind=kind,
                                   accepted=bool(accepted[i]),score=float(score[i]),confidence=float(p[i].max())) for i in ids]
    return result
