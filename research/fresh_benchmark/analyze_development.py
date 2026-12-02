"""Development diagnostics and fixed-score ablations. Never fit on final test."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax, logsumexp
from sklearn.metrics import roc_auc_score
from benchmark import evaluate, fit_temperature, KNOWN, atomic_json


def scores(z,temperature):
    p=softmax(z/temperature,axis=1)
    return {'msp':p.max(1),'inverse_entropy':1+(p*np.log(np.clip(p,1e-15,1))).sum(1)/np.log(p.shape[1]),
            'negative_energy':temperature*logsumexp(z/temperature,axis=1)}


def analyze(root,replicates=1000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    summary=root/'development_summary.json' if (root/'development_summary.json').exists() else root/'summary.json'
    runs=json.loads(summary.read_text())
    rows=[];failures=[];calibration=[];curves=[];policy_resampling=[];confusions={}
    for run in runs:
        name=f"{run['architecture']}_seed{run['seed']}";folder=root/name
        with np.load(folder/'development_predictions.npz',allow_pickle=False) as a:
            z=a['logits'];y=a['labels'];classes=a['source_classes'];ids=a['sample_ids']
        with np.load(folder/'calibration_predictions.npz',allow_pickle=False) as a:cz=a['logits'];cy=a['labels']
        known=y>=0;pred=z.argmax(1);T=run['temperature'];p=softmax(z/T,axis=1);conf=p.max(1)
        matrix=np.zeros((len(KNOWN),len(KNOWN)),dtype=int)
        np.add.at(matrix,(y[known],pred[known]),1)
        confusions[name]=dict(classes=KNOWN,true_rows_predicted_columns=matrix.tolist())
        for t,condition in [(1.,'raw'),(T,'temperature_scaled')]:
            threshold=float(np.quantile(softmax(cz/t,axis=1).max(1),.2,method='lower'))
            rows.append(dict(run=name,condition=condition,**evaluate(z,y,t,threshold)))
        strata=[np.flatnonzero(classes==c) for c in np.unique(classes[known])]
        raw_nll=logsumexp(z,axis=1)[known]-z[np.flatnonzero(known),y[known]]
        scaled_nll=logsumexp(z/T,axis=1)[known]-z[np.flatnonzero(known),y[known]]/T
        delta=np.zeros(len(y));delta[known]=scaled_nll-raw_nll;rng=np.random.default_rng(20261202)
        boot=[delta[np.concatenate([rng.choice(g,len(g),replace=True) for g in strata])].mean() for _ in range(replicates)]
        calibration.append(dict(run=name,nll_delta=float(delta[known].mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),temperature=T,
                                temperature_at_boundary=bool(T<.051 or T>20.),scope='Paired within-class image bootstrap; fixed model and calibration policy'))
        calibration_groups=[np.flatnonzero(cy==c) for c in np.unique(cy)]
        rng_policy=np.random.default_rng(20261203);policy_draws=[]
        for _ in range(100):
            take=np.concatenate([rng_policy.choice(g,len(g),replace=True) for g in calibration_groups])
            t=fit_temperature(cz[take],cy[take]);threshold=float(np.quantile(softmax(cz[take]/t,axis=1).max(1),.2,method='lower'))
            accepted=softmax(z/t,axis=1).max(1)>=threshold;ka=known&accepted
            policy_draws.append([t,float(accepted[known].mean()),float(accepted[~known].mean()),
                                 float((pred[ka]!=y[ka]).mean()) if ka.any() else np.nan])
        draw=np.asarray(policy_draws)
        intervals={}
        for i,key in enumerate(('temperature','known_coverage','unknown_acceptance','accepted_known_error')):
            valid=draw[np.isfinite(draw[:,i]),i]
            intervals[key]=dict(ci95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,valid_replicates=len(valid))
        policy_resampling.append(dict(run=name,replicates=100,intervals=intervals,
                         scope='Exploratory secondary analysis added after pilot start: class-stratified calibration bootstrap refits temperature and threshold; validation images and trained model fixed. Not a joint training/image/policy interval.'))
        for method,value in scores(z,T).items():
            threshold=float(np.quantile(scores(cz,T)[method],.2,method='lower'));accept=value>=threshold;ka=known&accept
            rows.append(dict(run=name,condition=method,known_coverage=float(accept[known].mean()),
                             accepted_known_error=float((pred[ka]!=y[ka]).mean()) if ka.any() else None,
                             unknown_acceptance=float(accept[~known].mean()),ood_auroc=float(roc_auc_score(known,value))))
        # Never split ties in a deployment-threshold diagnostic.
        points=[]
        for threshold in np.unique(conf[known]):
            accepted=known&(conf>=threshold)
            points.append((accepted.sum()/known.sum(),float((pred[accepted]!=y[accepted]).mean())))
        points=sorted(points);curves.append(dict(run=name,points=points))
        for cls in np.unique(classes):
            take=classes==cls
            failures.append(dict(run=name,source_class=str(cls),n=int(take.sum()),known=bool(known[take][0]),
                                 accuracy=float((pred[take]==y[take]).mean()) if known[take][0] else None,
                                 acceptance=float((conf[take]>=run['threshold']).mean())))
        errors=np.flatnonzero((known&(pred!=y))|(~known&(conf>=run['threshold'])))
        review=[dict(sample_id=str(ids[i]),source_class=str(classes[i]),prediction=KNOWN[pred[i]],confidence=float(conf[i]),
                     known=bool(known[i]),review_label_ambiguity='',review_multiple_foods='',review_quality='',review_notes='') for i in errors[np.argsort(-conf[errors])]]
        if review:
            with (folder/'failure_review.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
        print('Analyzed development predictions:',name,flush=True)
    architectures=sorted({r['architecture'] for r in runs})
    trajectories,grid=plt.subplots(len(architectures),1,figsize=(7,2.8*len(architectures)),squeeze=False,layout='constrained')
    for ax,arch in zip(grid[:,0],architectures):
        for run in (r for r in runs if r['architecture']==arch):
            history=run['history'];values=[r['val_macro_f1'] for r in history]
            line=ax.plot(np.arange(1,len(values)+1),values,marker='o',label=f"Seed {run['seed']}")[0]
            best=int(np.argmax(values));ax.scatter([best+1],[values[best]],marker='*',s=100,color=line.get_color())
        ax.axvline(protocol['args']['head_epochs']+.5,color='gray',linestyle='--',alpha=.5)
        ax.set(title=arch,xlabel='Completed epoch (head, then fine-tuning)',ylabel='Validation macro-F1',ylim=(0,1))
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    trajectories.suptitle('Validation-selected checkpoints (stars); development evidence')
    trajectories.savefig(root/'training_trajectories.pdf');trajectories.savefig(root/'training_trajectories.png',dpi=160);plt.close(trajectories)
    fields=sorted({k for r in rows for k in r})
    with (root/'development_ablation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    atomic_json(root/'development_analysis.json',dict(status='Exploratory development analysis; no test inference or superiority claim',
                score_ablations=rows,calibration=calibration,calibration_policy_resampling=policy_resampling,confusion_matrices=confusions,per_class=failures,risk_coverage=curves,
                limitations='Small fixed classes; seeds share images. Paired NLL image intervals fix temperature/model; calibration-policy intervals fix validation images/model. Neither combines all sources or estimates training-population uncertainty. Review CSV fields are unannotated. Score comparisons have no multiplicity-adjusted inference.'))
    from render_diagnostics import render
    render(root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('--replicates',type=int,default=1000);a=p.parse_args();analyze(a.root,a.replicates)
