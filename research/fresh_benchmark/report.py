"""Report independent model results and paired conditional image-bootstrap CIs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.special import softmax

METRICS=['accuracy','macro_f1','nll','brier','ece','known_coverage','accepted_known_error','unknown_acceptance','ood_auroc']
def endpoint(logits,labels,T,t):
    p=softmax(logits/T,axis=1);known=labels>=0;accept=p.max(1)>=t;correct=p.argmax(1)==labels
    return known,accept,correct

def sample_stats(known,accept,correct,idx):
    k=known[idx];a=accept[idx];c=correct[idx];ka=k&a
    return np.array([c[k].mean(),a[k].mean(),(~c[ka]).mean() if ka.any() else np.nan,a[~k].mean()])

def report(root,replicates=2000):
    root=Path(root);runs=json.loads((root/'summary.json').read_text());selection=json.loads((root/'selection.json').read_text());archs=sorted(set(r['architecture'] for r in runs));seedset=sorted(set(r['seed'] for r in runs));rows=[];pred={};ref=None
    for r in runs:
        key=(r['architecture'],r['seed']);path=root/f'{key[0]}_seed{key[1]}'/'test_predictions.npz'
        with np.load(path,allow_pickle=False) as a:
            ids=a['indices'];classes=a['source_classes'];y=a['labels'];z=a['logits']
            if ref is None:ref=(ids,classes,y)
            if not all(np.array_equal(a,b) for a,b in zip(ref,(ids,classes,y))):raise ValueError('Unpaired test rows')
            pred[key]=endpoint(z,y,r['temperature'],r['threshold'])
    for arch in archs:
        rr=[r for r in runs if r['architecture']==arch];row={'architecture':arch,'seeds':len(rr),'selected_on_validation':arch==selection['winner']}
        for m in METRICS:
            v=[r['test'][m] for r in rr if r['test'][m] is not None];row[m+'_mean']=float(np.mean(v)) if v else None;row[m+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
        rows.append(row)
    with (root/'model_comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    base='efficientnet_v2_s' if 'efficientnet_v2_s' in archs else archs[0];groups=[np.flatnonzero(ref[1]==c) for c in np.unique(ref[1])];rng=np.random.default_rng(20261202);ci={}
    for arch in archs:
        if arch==base:continue
        if any((a,s) not in pred for a in (base,arch) for s in seedset):raise ValueError('Missing paired seed')
        def delta(idx):return np.mean([sample_stats(*pred[arch,s],idx)-sample_stats(*pred[base,s],idx) for s in seedset],axis=0)
        observed=delta(np.arange(len(ref[0])));boot=np.array([delta(np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])) for _ in range(replicates)])
        ci[arch]={m:dict(delta=float(observed[i]) if np.isfinite(observed[i]) else None,ci95=[float(x) for x in np.quantile(boot[np.isfinite(boot[:,i]),i],[.025,.975])] if np.isfinite(boot[:,i]).any() else None,valid_replicates=int(np.isfinite(boot[:,i]).sum())) for i,m in enumerate(['accuracy','coverage','accepted_error','unknown_acceptance'])}
    (root/'paired_bootstrap.json').write_text(json.dumps(dict(baseline=base,replicates=replicates,interpretation='Class-stratified paired image bootstrap, fixed trained models and classes; no inference over training runs or class populations. Secondary comparisons descriptive.',comparisons=ci),indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--replicates',type=int,default=2000);a=p.parse_args();report(a.root,a.replicates)
