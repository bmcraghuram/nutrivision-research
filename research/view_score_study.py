"""Exploratory class-held-out evaluation on archived DEVELOPMENT predictions only.
No fresh-test data are used; fixed score definitions, no winner selection.
"""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent

def score_methods(full, center):
    avg=(full+center)/2
    ordered=np.sort(full,axis=1)
    return {'full_msp':full.max(1),'average_msp':avg.max(1),
            'full_margin':ordered[:,-1]-ordered[:,-2],
            'full_entropy':1+(full*np.log(np.clip(full,1e-15,1))).sum(1)/np.log(full.shape[1]),
            'agreement_penalty':full.max(1)-.5*np.abs(full-center).sum(1)}

def run():
    rows=[]; reference=None
    for seed in (42,43,44):
        with np.load(ROOT/'evidence'/f'development_views_seed{seed}.npz',allow_pickle=False) as d:
            ids=d['sample_id']; known=d['known']; truth=d['truth']; full=d['full']; center=d['center80']
            assert len(set(ids))==len(ids)==450 and known.sum()==200
            classes=np.array([s.split('/')[1] for s in ids])
            for p in (full,center):
                assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
            if reference is None: reference=(ids.copy(),known.copy(),truth.copy())
            else: assert all(np.array_equal(a,b) for a,b in zip(reference,(ids,known,truth)))
            k=np.unique(classes[known]); u=np.unique(classes[~known]); assert len(k)==10 and len(u)==5
            for fold in range(5):
                held=np.isin(classes,k[2*fold:2*fold+2]) & known
                unknown=(classes==u[fold]) & ~known
                calibration=known & ~held
                for method,s in score_methods(full,center).items():
                    # Retain at least 80% on the remaining known development classes.
                    threshold=np.sort(s[calibration])[-int(np.ceil(.8*calibration.sum()))]
                    accepted=s>=threshold
                    pred=((full+center)/2 if method=='average_msp' else full).argmax(1)
                    a=accepted & held
                    rows.append(dict(seed=seed,fold=fold,method=method,known_classes=k[2*fold:2*fold+2].tolist(),unknown_class=str(u[fold]),threshold=float(threshold),known_n=int(held.sum()),unknown_n=int(unknown.sum()),accepted_known=int(a.sum()),wrong_accepted=int((a & (pred!=truth)).sum()),accepted_unknown=int((accepted & unknown).sum()),auroc=float(roc_auc_score(known[held|unknown],s[held|unknown]))))
    summary={}
    for method in sorted({r['method'] for r in rows}):
        subset=[r for r in rows if r['method']==method]
        n=lambda key:sum(r[key] for r in subset)
        summary[method]={'known_coverage':n('accepted_known')/n('known_n'),'unknown_acceptance':n('accepted_unknown')/n('unknown_n'),'accepted_known_error':n('wrong_accepted')/n('accepted_known'),'mean_fold_auroc':float(np.mean([r['auroc'] for r in subset]))}
    report={'status':'exploratory retrospective development-only analysis; no untouched test confirmation','aggregation':'pooled counts over folds and seeds, not independent observations; AUROC averaged over seed-folds','limitations':'Fixed already trained models; 15 seed-folds share model training and the same 450 images. Class holdout applies to threshold fitting, not classifier training. No confidence interval or superiority claim. No test-based method selection.','summary':summary,'folds':rows}
    out=ROOT/'results'/'view_score_study.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
