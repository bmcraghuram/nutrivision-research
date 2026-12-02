"""Report independent model results and paired conditional image-bootstrap CIs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

METRICS=['accuracy','macro_f1','nll','brier','ece','known_coverage','accepted_known_error','unknown_acceptance','ood_auroc']
def endpoint(logits,labels,T,t):
    p=softmax(logits/T,axis=1);known=labels>=0;accept=p.max(1)>=t;correct=p.argmax(1)==labels
    return known,accept,correct,labels,p.argmax(1)

def sample_stats(known,accept,correct,labels,prediction,idx):
    k=known[idx];a=accept[idx];c=correct[idx];ka=k&a
    return np.array([c[k].mean(),f1_score(labels[idx][k],prediction[idx][k],labels=range(10),average='macro',zero_division=0),a[k].mean(),(~c[ka]).mean() if ka.any() else np.nan,a[~k].mean()])

def report(root,replicates=2000,development=False):
    root=Path(root);runs=json.loads((root/('development_summary.json' if development else 'summary.json')).read_text());selection={'winner':None} if development else json.loads((root/'selection.json').read_text());archs=sorted(set(r['architecture'] for r in runs));seedset=sorted(set(r['seed'] for r in runs));rows=[];pred={};ref=None
    split='development' if development else 'test';metric_key='validation' if development else 'test'
    for r in runs:
        key=(r['architecture'],r['seed']);path=root/f'{key[0]}_seed{key[1]}'/f'{split}_predictions.npz'
        with np.load(path,allow_pickle=False) as a:
            ids=a['indices'];classes=a['source_classes'];y=a['labels'];z=a['logits']
            identity=(ids,classes,y,a['sample_ids'],a['image_sha256'])
            if ref is None:ref=identity
            if not all(np.array_equal(a,b) for a,b in zip(ref,identity)):raise ValueError('Unpaired test rows or image hashes')
            pred[key]=endpoint(z,y,r['temperature'],r['threshold'])
    for arch in archs:
        rr=[r for r in runs if r['architecture']==arch];row={'architecture':arch,'seeds':len(rr),'selected_on_validation':arch==selection['winner']}
        for m in METRICS:
            v=[r[metric_key][m] for r in rr if r[metric_key][m] is not None];row[m+'_mean']=float(np.mean(v)) if v else None;row[m+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else None
        rows.append(row)
    with (root/('development_model_comparison.csv' if development else 'model_comparison.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    base='efficientnet_v2_s' if 'efficientnet_v2_s' in archs else archs[0];groups=[np.flatnonzero(ref[1]==c) for c in np.unique(ref[1])];rng=np.random.default_rng(20261202);ci={}
    for arch in archs:
        if arch==base:continue
        if any((a,s) not in pred for a in (base,arch) for s in seedset):raise ValueError('Missing paired seed')
        def delta(idx):return np.mean([sample_stats(*pred[arch,s],idx)-sample_stats(*pred[base,s],idx) for s in seedset],axis=0)
        observed=delta(np.arange(len(ref[0])));boot=np.array([delta(np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])) for _ in range(replicates)])
        ci[arch]={m:dict(delta=float(observed[i]) if np.isfinite(observed[i]) else None,ci95=[float(x) for x in np.quantile(boot[np.isfinite(boot[:,i]),i],[.025,.975])] if np.isfinite(boot[:,i]).any() else None,valid_replicates=int(np.isfinite(boot[:,i]).sum())) for i,m in enumerate(['accuracy','macro_f1','coverage','accepted_error','unknown_acceptance'])}
    (root/('development_paired_bootstrap.json' if development else 'paired_bootstrap.json')).write_text(json.dumps(dict(split=split,baseline=base,replicates=replicates,interpretation='Class-stratified paired image bootstrap, fixed trained models and classes; no inference over training runs or class populations. Comparisons descriptive, no multiplicity adjustment. Development intervals also condition on checkpoint selection using the same validation set; no final winner is nominated.',comparisons=ci),indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--replicates',type=int,default=2000);p.add_argument('--development',action='store_true');a=p.parse_args();report(a.root,a.replicates,a.development)
