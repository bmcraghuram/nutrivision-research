"""Offline independent sklearn/math verification of the committed technical release."""
import hashlib
from pathlib import Path
import csv
import numpy as np
from scipy.special import softmax,logsumexp
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,roc_auc_score,average_precision_score,confusion_matrix,roc_curve,hamming_loss
from research.phase3.common import read,sha,write


def independent(z,y,scores,cutoff,temperature):
    z=np.asarray(z,float);y=np.asarray(y);known=y>=0;prediction=z.argmax(1);p=softmax(z/temperature,axis=1);accept=scores>=cutoff
    result=dict(accuracy=float(accuracy_score(y[known],prediction[known])),macro_f1=float(f1_score(y[known],prediction[known],labels=range(10),average='macro',zero_division=0)),
        weighted_f1=float(f1_score(y[known],prediction[known],labels=range(10),average='weighted',zero_division=0)),macro_precision=float(precision_score(y[known],prediction[known],labels=range(10),average='macro',zero_division=0)),macro_recall=float(recall_score(y[known],prediction[known],labels=range(10),average='macro',zero_division=0)),
        nll=float((logsumexp(z[known]/temperature,axis=1)-z[known,y[known]]/temperature).mean()),brier=float(np.square(p[known]-np.eye(10)[y[known]]).sum(1).mean()),known_coverage=float(accept[known].mean()),accepted_known_error=float((prediction[known&accept]!=y[known&accept]).mean()) if (known&accept).any() else None,
        unknown_acceptance=float(accept[~known].mean()) if (~known).any() else None)
    confidence=p[known].max(1);correct=prediction[known]==y[known];edges=np.linspace(0,1,16);ece=0
    for i in range(15):
        take=(confidence>=edges[i])&(confidence<(edges[i+1]) if i<14 else confidence<=1.)
        if take.any():ece+=take.mean()*abs(correct[take].mean()-confidence[take].mean())
    result['ece']=float(ece)
    if (~known).any():
        fp,tp,_=roc_curve(known,scores,drop_intermediate=False)
        result.update(ood_auroc=float(roc_auc_score(known,scores)),id_aupr=float(average_precision_score(known,scores)),ood_aupr=float(average_precision_score(~known,-scores)),fpr_at_known_tpr95=float(fp[np.flatnonzero(tp>=.95)[0]]))
    return result


def verify():
    root=Path('research/results/phase4_v1');handoff=Path('technical_handoff');manifest=read(handoff/'ARTIFACT_MANIFEST.json');count=0
    for row in manifest['files']:
        if sha(row['path'])!=row['sha256']:raise ValueError('Release artifact changed: '+row['path'])
        count+=1
    identity=read(root/'protocol.json')['identity'];candidate=Path('research/results/phase2_v1/candidate/deployment.json')
    if sha(candidate)!=identity['deployment_sha256']:raise ValueError('Preserved policy metadata changed')
    if sha('research/results/phase2_v1/candidate/geometry.npz')!=identity['geometry_sha256']:raise ValueError('Preserved training geometry changed')
    for source in read(root/'active_source_snapshot.json')['files']:
        content=Path(source['path']).read_text(encoding='utf-8-sig').replace('\r\n','\n')
        if hashlib.sha256(content.encode()).hexdigest()!=source['canonical_utf8_lf_sha256']:raise ValueError('Source changed after release snapshot: '+source['path'])
    if sha(root/'external_confirmation.json')!=read(root/'external_confirmation.seal.json')['manifest_sha256']:raise ValueError('Confirmation labels changed')
    for csvname in ('FINAL_MODEL_METRICS.csv','BASELINE_COMPARISON.csv','EXTERNAL_EVALUATION.csv','ROBUSTNESS_RESULTS.csv','ABLATION_RESULTS.csv'):
        with (handoff/csvname).open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
        for row in rows:
            a=np.load(row['evidence'],allow_pickle=False);y=a['labels'];z=a['logits'];method=row.get('method','embedding_distance');temperature=float(row.get('temperature') or (1. if 'warm_start_adaptation' in row['experiment'] else identity['temperature']));cut=float(row.get('cutoff') or row.get('threshold') or (0. if 'warm_start_adaptation' in row['experiment'] else identity['cutoff']))
            if 'warm_start_adaptation' in row['experiment'] or 'rank_ablation' in row['experiment']:score=np.ones(len(y))
            elif 'regions_confirmation' in row['experiment']:score=a['score']
            else:score=a[method] if method in a.files else a['embedding_distance']
            if row['experiment']=='phase2_frozen_head_audit':
                take=a['role']=='audit';z=z[take];y=y[take];score=score[take]
            actual=independent(z,y,score,cut,temperature)
            for key,value in actual.items():
                saved=row.get(key)
                if saved in (None,'','None') and value is None:continue
                if saved in (None,'','None'):continue
                if not np.isclose(float(saved),value,atol=1e-10,rtol=1e-9):raise ValueError('Independent metric mismatch: '+csvname+' '+key+' '+row['evidence'])
    # Reconstruct real full/crop logits and prototype scores from public learned tensors.
    head=np.load('research/results/phase2_v1/candidate/linear_head.npz',allow_pickle=False);geometry=np.load('research/results/phase2_v1/candidate/geometry.npz',allow_pickle=False);records=0
    for path in (root/'inference').glob('*/spatial_evidence.npz'):
        with np.load(path,allow_pickle=False) as a:
            features=a['features'];z=features@head['weight'].T+head['bias'];np.testing.assert_allclose(z,a['logits'],atol=3e-6,rtol=3e-5)
            x=features.astype(float);x/=np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
            np.testing.assert_allclose(np.max(x@geometry['prototypes'].T,axis=-1),a['embedding_distance'],atol=2e-5,rtol=2e-5);records+=len(z)*6
            # Independent formulas for every fixed rejection score, all real crops.
            flat=x.reshape(-1,x.shape[-1]);zz=a['logits'].reshape(-1,10).astype(float);pp=softmax(zz/identity['temperature'],axis=1)
            calculated={'confidence':pp.max(1),'inverse_entropy':1+(pp*np.log(np.maximum(pp,1e-300))).sum(1)/np.log(10),'energy':logsumexp(zz,axis=1)}
            projected=(flat-geometry['pca_mean'])@geometry['pca_components'].T
            distance=np.stack([np.sum(((projected-mu)@geometry['precision'])*(projected-mu),axis=1) for mu in geometry['means']],axis=1)
            calculated['mahalanobis']=-np.maximum(distance,0).min(1)
            nearest=[];k=int(geometry['k'])
            for start in range(0,len(flat),64):
                similarity=flat[start:start+64].astype('float32')@geometry['references'].T
                nearest.extend(np.sort(similarity,axis=1)[:,-k])
            calculated['nearest_neighbor']=np.array(nearest)
            for name,value in calculated.items():np.testing.assert_allclose(value,a[name].reshape(-1),atol=3e-5,rtol=3e-5)
    # All adaptation comparisons must retain identical paired source IDs/labels.
    reference=None;adaptation_files=0
    for path in sorted((root/'adaptation').glob('*/audit_predictions.npz')):
        with np.load(path,allow_pickle=False) as a:
            identity_rows=(a['sample_ids'],a['labels'],a['image_sha256'])
            if reference is None:reference=identity_rows
            else:
                for actual,expected in zip(identity_rows,reference):np.testing.assert_array_equal(actual,expected)
            adaptation_files+=1
    if adaptation_files!=18:raise ValueError('Not all18 actual adaptation outputs are present')
    rank_files=0
    for path in sorted((root/'rank_ablation').glob('*/audit_predictions.npz')):
        with np.load(path,allow_pickle=False) as a:
            for actual,expected in zip((a['sample_ids'],a['labels'],a['image_sha256']),reference):np.testing.assert_array_equal(actual,expected)
            rank_files+=1
    if rank_files!=9:raise ValueError('Missing rank outputs: six new fits and three reused controls required')
    multi=read(root/'external_confirmation/multilabel_results.json')
    for name in ('single','five_crop_union','component_plus_single'):
        with np.load(root/'external_confirmation'/(name+'_multilabel.npz'),allow_pickle=False) as a:
            take=a['eligible'];truth=a['truth'][take];prediction=a['predicted'][take]
            values=dict(micro_f1=f1_score(truth,prediction,average='micro',zero_division=0),macro_f1=f1_score(truth,prediction,average='macro',zero_division=0),precision=precision_score(truth,prediction,average='micro',zero_division=0),recall=recall_score(truth,prediction,average='micro',zero_division=0),subset_accuracy=accuracy_score(truth,prediction),hamming_loss=hamming_loss(truth,prediction))
            for key,value in values.items():np.testing.assert_allclose(value,multi[name][key],atol=1e-12)
    receipt=dict(status='passed',hashed_release_files=count,adaptation_runs=adaptation_files,rank_results_including_three_reused_controls=rank_files,real_crop_head_records_reconstructed=records,
        verification='Independent sklearn classification/precision/recall/F1/AUROC/AP + stable NLL/Brier/ECE + tensor reconstruction and paired IDs',scope='Offline numeric verification; model image inference, software/browser and clean installation have separate actual execution records.')
    write('runs/phase4_v1/independent_verification.json',receipt)
    print(receipt,flush=True)


if __name__=='__main__':verify()
