"""Choose region recipe and fit exploratory temperature on development ONLY."""
from datetime import datetime,timezone
import time
import numpy as np
from research.phase4.common import ROOT,read,write,seal,sha,arrays
from research.phase2.analyze import probabilities
from research.phase4.metrics import evaluate

METHODS=['single','five_crop_mean','five_crop_max','prototype_patch_max','patch_component_crop']


def predictions(name):
    folder=ROOT/'inference'/name;rows=read(folder/'records.json');items=[arrays(folder/f'{i:04d}.npz') for i in range(len(rows))];temperature=read(ROOT/'protocol.json')['identity']['temperature'];z=np.stack([r['logits'] for r in items]);p=probabilities(z.reshape(-1,10),temperature).reshape(len(rows),6,10);proto=np.stack([r['embedding_distance'] for r in items]);patch=np.stack([r['patch_cosine'].max(0) for r in items]);result={}
    for method in METHODS:
        if method=='single':zz=z[:,0];score=proto[:,0]
        elif method in ('five_crop_mean','five_crop_max'):
            pp=p[:,:5].mean(1) if method=='five_crop_mean' else p[:,:5].max(1);pp/=pp.sum(1,keepdims=True);zz=np.log(np.maximum(pp,1e-300))*temperature;score=proto[:,:5].max(1)
        elif method=='prototype_patch_max':zz=patch/.1*temperature;score=patch.max(1)
        else:zz=z[:,5];score=proto[:,5]
        result[method]=dict(logits=zz,score=score)
    return rows,result,items


def run():
    rules=dict(selection='Strict known-source macro-F1 improvement >0.005; unknown acceptance <=single+0.02 and known coverage >=single-0.02; otherwise retain single. Ties largest F1 then lexical; development only.',
               known_coverage_slack=.02,f1_minimum_gain=.005,unknown_slack=.02,temperature_fit='New external DEVELOPMENT known images only; scalar diagnostic candidate; never changes original deployment.',
               multilabel='Union of region top-1 labels accepted by prototype cutoff; no exhaustive supervised multi-label model or object detector claim.')
    seal(ROOT/'selection_rules.json',rules)
    names=['food101_development','prior_external_development','new_external_development']
    for name in names:
        folder=ROOT/'inference'/name
        while not (folder/'progress.json').exists() or read(folder/'progress.json')['completed']!=read(folder/'progress.json')['total']:time.sleep(5)
    if (ROOT/'frozen_selection.json').exists():print('Existing selection preserved',flush=True);return
    cal,cp,_=predictions(names[0]);development=[];parts={m:[] for m in METHODS}
    for name in names[1:]:
        rows,p,_=predictions(name);development+=rows
        for m in METHODS:parts[m].append(p[m])
    y=np.array([r['label'] for r in development]);cy=np.array([r['label'] for r in cal]);identity=read(ROOT/'protocol.json')['identity'];cutoffs={};results={}
    for m in METHODS:
        cutoffs[m]=identity['cutoff'] if m=='single' else float(np.sort(cp[m]['score'][cy>=0])[len(cp[m]['score'][cy>=0])-int(np.ceil(.8*(cy>=0).sum()))])
        z=np.concatenate([p['logits'] for p in parts[m]]);score=np.concatenate([p['score'] for p in parts[m]]);results[m]=evaluate(z,y,score,cutoffs[m],identity['temperature'])
    base=results['single'];eligible=[m for m in METHODS if m!='single' and results[m]['macro_f1']>base['macro_f1']+.005 and results[m]['unknown_acceptance']<=base['unknown_acceptance']+.02 and results[m]['known_coverage']>=base['known_coverage']-.02]
    chosen=sorted(eligible,key=lambda m:(-results[m]['macro_f1'],m))[0] if eligible else 'single'
    from scipy.optimize import minimize_scalar
    newrows,npred,_=predictions('new_external_development');ny=np.array([r['label'] for r in newrows]);known=ny>=0;z=npred['single']['logits'][known].astype(float);ny=ny[known]
    from scipy.special import logsumexp
    fit=minimize_scalar(lambda lt:float(np.mean(logsumexp(z/np.exp(lt),axis=1)-z[np.arange(len(z)),ny]/np.exp(lt))),bounds=(-3,3),method='bounded')
    write(ROOT/'development_region_results.json',dict(results=results,cutoffs=cutoffs,rules=rules,scope='Inspected Phase3 external + new external development; class/sample dependence and selection optimism apply.'))
    write(ROOT/'frozen_selection.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),chosen=chosen,cutoffs=cutoffs,development_results_sha256=sha(ROOT/'development_region_results.json'),
          selection_rules_sha256=sha(ROOT/'selection_rules.json'),confirmation_manifest_sha256=sha(ROOT/'external_confirmation.json'),original_identity=identity,
          exploratory_temperature=float(np.exp(fit.x)),temperature_calibration_n=len(z),temperature_fit_success=bool(fit.success),new_model_or_policy_promoted_to_application=False,
          multilabel='Fixed union of crop top1 labels whose prototype score exceeds original cutoff, compared with single original accepted label; weak annotations only.'))
    print('Frozen development-selected recipe',chosen,'temperature candidate',float(np.exp(fit.x)),flush=True)


if __name__=='__main__':run()
