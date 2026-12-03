"""Explicit metric estimands with tie-aware rank diagnostics and paired uncertainty."""
import numpy as np
from research.phase2.analyze import performance,probabilities,auc,grouped_samples,interval,binomial_interval


def average_precision(positive,score):
    positive=np.asarray(positive,bool);score=np.asarray(score,float)
    if not positive.any():return None
    order=np.argsort(-score,kind='stable');truth=positive[order];values=score[order];ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
    tp=np.cumsum(truth)[ends];recall=tp/positive.sum();precision=tp/(ends+1)
    return float(np.sum(np.diff(np.r_[0.,recall])*precision))


def fpr95(known,score):
    known=np.asarray(known,bool)
    if not known.any() or known.all():return None
    order=np.argsort(-score,kind='stable');v=score[order];ends=np.r_[np.flatnonzero(v[:-1]!=v[1:]),len(v)-1];tp=np.cumsum(known[order])[ends]/known.sum();fp=np.cumsum(~known[order])[ends]/(~known).sum()
    return float(fp[np.flatnonzero(tp>=.95)[0]])


def evaluate(logits,labels,score,cutoff,temperature=1.):
    z=np.asarray(logits,dtype=float);y=np.asarray(labels,dtype=int);score=np.asarray(score,dtype=float);known=y>=0
    if z.shape!=(len(y),10) or score.shape!=(len(y),) or not np.isfinite(z).all() or not np.isfinite(score).all():raise ValueError('Invalid metric inputs')
    if not known.any():return dict(n=len(y),n_known=0,n_unknown=len(y),unknown_acceptance=float((score>=cutoff).mean()),classification=None)
    result=performance(z,y,temperature,score,cutoff);pred=z.argmax(1);cm=np.bincount(10*y[known]+pred[known],minlength=100).reshape(10,10);support=cm.sum(1);predicted=cm.sum(0);tp=cm.diagonal()
    precision=np.divide(tp,predicted,out=np.zeros(10),where=predicted>0);recall=np.divide(tp,support,out=np.zeros(10),where=support>0);f1=np.divide(2*tp,support+predicted,out=np.zeros(10),where=support+predicted>0)
    result.update(n=len(y),n_known=int(known.sum()),n_unknown=int((~known).sum()),weighted_f1=float(np.sum(f1*support)/support.sum()),macro_precision=float(precision.mean()),macro_recall=float(recall.mean()),
        confusion=cm.tolist(),per_class=[dict(label=i,n=int(support[i]),precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i])) for i in range(10)],
        id_aupr=average_precision(known,score) if (~known).any() else None,ood_aupr=average_precision(~known,-score) if (~known).any() else None,
        fpr_at_known_tpr95=fpr95(known,score),fpr95_scope='Diagnostic ROC operating point only; not a threshold fitted for deployment or applied to another cohort.',
        taxonomy='All ten known labels, including zero-support labels, enter macro metrics; weighted metrics use empirical known support.')
    accept=score>=cutoff;ids=np.flatnonzero(known);ids=ids[np.argsort(-score[known],kind='stable')];ends=np.r_[np.flatnonzero(score[ids][:-1]!=score[ids][1:]),len(ids)-1];errors=np.cumsum(pred[ids]!=y[ids])
    result['risk_coverage']=[dict(coverage=float((j+1)/len(ids)),risk=float(errors[j]/(j+1))) for j in ends]
    result['wilson']=dict(known_coverage=binomial_interval(int((known&accept).sum()),int(known.sum())),accepted_known_error=binomial_interval(int((known&accept&(pred!=y)).sum()),int((known&accept).sum())),unknown_acceptance=binomial_interval(int((~known&accept).sum()),int((~known).sum())))
    return result


def paired_intervals(a,b,labels,categories,cut_a,cut_b,repetitions=2000,seed=20261222):
    """Same image indices in both systems; fixed-model category-stratified delta."""
    y=np.asarray(labels);known=y>=0;pa=np.asarray(a['logits']).argmax(1);pb=np.asarray(b['logits']).argmax(1);aa=np.asarray(a['score'])>=cut_a;ab=np.asarray(b['score'])>=cut_b
    from research.phase2.analyze import f1
    def point(ids):
        k=known[ids];ya=y[ids];p=pa[ids];q=pb[ids];x=aa[ids];z=ab[ids]
        return np.array([np.mean(p[k]==ya[k])-np.mean(q[k]==ya[k]),f1(ya[k],p[k])-f1(ya[k],q[k]),x[k].mean()-z[k].mean(),
            (p[k&x]!=ya[k&x]).mean()-(q[k&z]!=ya[k&z]).mean() if (k&x).any() and (k&z).any() else np.nan,
            x[~k].mean()-z[~k].mean() if (~k).any() else np.nan])
    rng=np.random.default_rng(seed);values=np.array([point(grouped_samples(np.asarray(categories),rng)) for _ in range(repetitions)]);p=point(np.arange(len(y)))
    return {key:interval(values[np.isfinite(values[:,j]),j],p[j]) for j,key in enumerate(('accuracy','macro_f1','known_coverage','accepted_known_error','unknown_acceptance')) if np.isfinite(p[j])}


def multilabel(scores,truth,cutoffs):
    scores=np.asarray(scores);truth=np.asarray(truth,bool);pred=scores>=np.asarray(cutoffs);tp=(pred&truth).sum(0);fp=(pred&~truth).sum(0);fn=(~pred&truth).sum(0);den=2*tp+fp+fn
    f=np.divide(2*tp,den,out=np.zeros(10),where=den>0)
    return dict(n=len(truth),subset_accuracy=float(np.all(pred==truth,axis=1).mean()),hamming_loss=float((pred!=truth).mean()),micro_f1=float(2*tp.sum()/max(1,2*tp.sum()+fp.sum()+fn.sum())),macro_f1=float(f.mean()),
                precision=float(tp.sum()/max(1,tp.sum()+fp.sum())),recall=float(tp.sum()/max(1,tp.sum()+fn.sum())),per_class_f1=f.tolist(),support=truth.sum(0).tolist(),scope='Visible known-label sets from blinded single-reviewer annotations; absent foods not treated as exhaustive expert annotations.')
