"""Independent numerical reanalysis and packaging; never fit on confirmation."""
from pathlib import Path
import csv
import shutil
import numpy as np
from research.phase4.common import ROOT,PUBLIC,read,write,sha,arrays,frozen_identity
from research.phase4.select import predictions,METHODS
from research.phase4.metrics import evaluate,multilabel,paired_intervals
from research.phase2.analyze import probabilities


def table(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def scalar(row):return {k:v for k,v in row.items() if v is None or isinstance(v,(str,int,float,bool))}


def copy(relative):
    target=PUBLIC/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)


def run():
    from research.phase2.rejection import classifier_scores,geometry_scores
    from research.phase3.statistics import summarize
    identity=frozen_identity();selection=read(ROOT/'frozen_selection.json');PUBLIC.mkdir(exist_ok=True,parents=True)
    if selection['original_identity']!=identity or sha(ROOT/'external_confirmation.json')!=selection['confirmation_manifest_sha256']:raise ValueError('Sealed identity/cohort changed')
    # Retain enough token/crop evidence to independently recompute every region recipe.
    for name in ('food101_development','prior_external_development','new_external_development','new_external_confirmation'):
        rr,_,ii=predictions(name);target=PUBLIC/'inference'/name;target.mkdir(parents=True,exist_ok=True)
        write(target/'records.json',rr)
        np.savez_compressed(target/'spatial_evidence.npz',features=np.stack([a['features'] for a in ii]),logits=np.stack([a['logits'] for a in ii]),patch_cosine=np.stack([a['patch_cosine'] for a in ii]),
            region_box=np.stack([a['region_box'] for a in ii]),crop_boxes=np.stack([a['crop_boxes'] for a in ii]),labels=np.array([r['label'] for r in rr]),sample_ids=np.array([r['sample_id'] for r in rr]),seconds=np.array([float(a['seconds']) for a in ii]),
            **{method:np.stack([a[method] for a in ii]) for method in ('confidence','inverse_entropy','energy','embedding_distance','mahalanobis','nearest_neighbor')})
    for name in ('protocol.json','protocol_seal.json','selection_rules.json','frozen_selection.json','development_region_results.json','external_development.json','external_development.seal.json','external_confirmation.json','external_confirmation.seal.json',
                 'acquisition/configuration.json','acquisition/candidates.json','acquisition/exclusions.json','acquisition/summary.json','review/ordered_candidates.json','review/annotations.json','review/summary.json'):copy(name)
    reference=read('research/results/phase2_v1/dinov2_vits14/head_seed42/report.json');geometry=arrays('research/results/phase2_v1/candidate/geometry.npz');rows,systems,items=predictions('new_external_confirmation');n=len(rows);y=np.array([r['label'] for r in rows]);categories=np.array([r['source_class'] for r in rows]);features=np.stack([a['features'][0] for a in items]);z=systems['single']['logits']
    head=arrays('research/results/phase2_v1/candidate/linear_head.npz');np.testing.assert_allclose(features@head['weight'].T+head['bias'],z,atol=3e-6,rtol=3e-5)
    scores={**classifier_scores(z,identity['temperature']),**geometry_scores(features,geometry)}
    for method in reference['thresholds']:np.testing.assert_allclose(scores[method],np.array([a[method][0] for a in items]),atol=2e-5,rtol=2e-5)
    folder=PUBLIC/'external_confirmation';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'predictions.npz',logits=z,features=features,labels=y,source_classes=categories,sample_ids=np.array([r['sample_id'] for r in rows]),image_sha256=np.array([r['sha256'] for r in rows]),groups=np.array([r['group'] for r in rows]),kinds=np.array([r['kind'] for r in rows]),**scores)
    report=summarize(folder/'predictions.npz',identity,2000,20261222,external=True);report.update(primary_extended=evaluate(z,y,scores['embedding_distance'],identity['cutoff'],identity['temperature']),
        scope='New source photographs, labels and capture-session development/confirmation partitions sealed before inference. Original selected single-image model/policy, no post-test tuning.',
        class_support={c:int(np.sum(categories==c)) for c in sorted(set(categories))},identity=identity,selection_sha256=sha(ROOT/'frozen_selection.json'),predictions_sha256=sha(folder/'predictions.npz'))
    write(folder/'report.json',report)
    comparisons=[]
    for method,cutoff in reference['thresholds'].items():
        metric=evaluate(z,y,scores[method],cutoff,identity['temperature']);write(folder/(method+'_metrics.json'),metric)
        comparisons.append(dict(experiment='phase4_external_confirmation',dataset='commons_phase4_capture_session_confirmation',architecture='dinov2_vits14',seed=42,method=method,cutoff=cutoff,temperature=identity['temperature'],evaluation_scope='Prospectively fixed score/threshold; no method reselection',evidence=(folder/'predictions.npz').as_posix(),configuration=(PUBLIC/'protocol.json').as_posix(),**scalar(metric)))
    region_results={};region_rows=[]
    for method in METHODS:
        p=systems[method];cutoff=selection['cutoffs'][method];result=evaluate(p['logits'],y,p['score'],cutoff,identity['temperature']);result['paired_difference_vs_single']=paired_intervals(p,systems['single'],y,categories,cutoff,identity['cutoff'])
        region_results[method]=result;np.savez_compressed(folder/(method+'_region_predictions.npz'),logits=p['logits'],score=p['score'],labels=y,sample_ids=np.array([r['sample_id'] for r in rows]))
        region_rows.append(dict(experiment='phase4_regions_confirmation',dataset='commons_phase4_confirmation',architecture='dinov2_vits14',seed=42,method=method,cutoff=cutoff,selected_on_development=method==selection['chosen'],evidence=(folder/(method+'_region_predictions.npz')).as_posix(),evaluation_scope='All predeclared alternatives reported; only development-selected single was eligible for confirmation success claim',**scalar(result)))
    write(folder/'region_results.json',region_results);table(PUBLIC/'region_comparison.csv',region_rows)
    # Visible known-label recognition: accepted region-label unions, not a new trained detector.
    truth=np.array([[c in row['annotation']['known_labels'] for c in identity['classes']] for row in rows]);eligible=np.array([r['annotation']['multilabel_eligible'] for r in rows]);multilabel_results={}
    for name,indices in [('single',[0]),('five_crop_union',[0,1,2,3,4]),('component_plus_single',[0,5])]:
        output=np.zeros((n,10),bool)
        for i,item in enumerate(items):
            for j in indices:
                if item['embedding_distance'][j]>=identity['cutoff']:output[i,int(item['logits'][j].argmax())]=True
        multilabel_results[name]=multilabel(output[eligible].astype(float),truth[eligible],.5)
        np.savez_compressed(folder/(name+'_multilabel.npz'),predicted=output,truth=truth,eligible=eligible,sample_ids=np.array([r['sample_id'] for r in rows]))
    patch_scores=np.stack([r['patch_cosine'].max(0) for r in items]);multilabel_results['patch_prototype_labels']=multilabel(patch_scores[eligible],truth[eligible],selection['cutoffs']['prototype_patch_max'])
    write(folder/'multilabel_results.json',multilabel_results)
    subgroups=[]
    for label,mask in [('unfamiliar_food',np.array([r['kind']=='unfamiliar' for r in rows])),('nonfood',np.array([r['kind']=='nonfood' for r in rows])),
                        ('unknown_without_visible_known_food',np.array([r['label']<0 and not r['annotation']['known_labels'] for r in rows])),('unknown_with_visible_known_food',np.array([r['label']<0 and bool(r['annotation']['known_labels']) for r in rows]))]:
        take=(y>=0)|mask;result=evaluate(z[take],y[take],scores['embedding_distance'][take],identity['cutoff'],identity['temperature']);subgroups.append(dict(subgroup=label,**result))
    for multi in (False,True):
        take=(y>=0)&np.array([r['annotation']['multiple_foods']==multi for r in rows]);subgroups.append(dict(subgroup='known_multiple_food' if multi else 'known_single_food',**evaluate(z[take],y[take],scores['embedding_distance'][take],identity['cutoff'],identity['temperature'])))
    write(folder/'subgroups.json',subgroups)
    calibration=[]
    for label,t in [('raw',1.),('frozen_development',identity['temperature']),('new_development_candidate',selection['exploratory_temperature'])]:
        result=evaluate(z,y,scores['embedding_distance'],identity['cutoff'],t);calibration.append(dict(condition=label,temperature=t,nll=result['nll'],brier=result['brier'],ece=result['ece'],scope='New temperature fitted on external development before confirmation. Original served temperature unchanged.'))
    write(folder/'calibration_shift.json',calibration)
    # Coarse localization diagnostics use pre-inference boxes, not expert detection ground truth.
    localization=[]
    for row,item in zip(rows,items):
        gt=row['annotation']['primary_box']
        if gt is None:continue
        box=item['region_box'];intersection=max(0,min(gt[2],box[2])-max(gt[0],box[0]))*max(0,min(gt[3],box[3])-max(gt[1],box[1]));area=(gt[2]-gt[0])*(gt[3]-gt[1])+(box[2]-box[0])*(box[3]-box[1])-intersection
        cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2
        localization.append(dict(sample_id=row['sample_id'],source_class=row['source_class'],reference=gt,proposal=box.tolist(),iou=float(intersection/max(area,1e-12)),proposal_center_in_target=bool(gt[0]<=cx<=gt[2] and gt[1]<=cy<=gt[3]),image_center_in_target=bool(gt[0]<=.5<=gt[2] and gt[1]<=.5<=gt[3]),scope='Coarse single-AI-reviewer box; source-target diagnostic, not bounding-box AP or trained object detection.'))
    write(folder/'localization_diagnostics.json',localization)
    # Historical frozen outputs are augmented without changing their evidence.
    old=[]
    for arch in ('swin_t','convnext_tiny','efficientnet_v2_s','dinov2_vits14'):
        for seed in (42,43,44):
            path=Path(f'research/results/phase2_v1/{arch}/head_seed{seed}');r=read(path/'report.json');a=arrays(path/'predictions.npz');take=a['role']=='audit'
            for method,cut in r['thresholds'].items():
                metric=evaluate(a['logits'][take],a['labels'][take],a[method][take],cut,r['temperature']);old.append(dict(experiment='phase2_frozen_head_audit',dataset='food101_official_training_source_audit',architecture=arch,seed=seed,method=method,cutoff=cut,temperature=r['temperature'],evaluation_scope='Historical development audit, not independent confirmation',evidence=(path/'predictions.npz').as_posix(),configuration='research/results/phase2_v1/protocol.json',**scalar(metric)))
    table(PUBLIC/'baseline_comparison.csv',old+comparisons);table(PUBLIC/'external_evaluation.csv',comparisons)
    robust=[];robustdir=ROOT/'robustness';clean=arrays(robustdir/'clean.npz')
    for condition in read(ROOT/'protocol.json')['robustness']['conditions']:
        a=arrays(robustdir/(condition+'.npz'));np.testing.assert_array_equal(a['sample_ids'],clean['sample_ids']);metric=evaluate(a['logits'],a['labels'],a['embedding_distance'],identity['cutoff'],identity['temperature'])
        delta=paired_intervals(dict(logits=a['logits'],score=a['embedding_distance']),dict(logits=clean['logits'],score=clean['embedding_distance']),a['labels'],a['source_classes'],identity['cutoff'],identity['cutoff'])
        target=PUBLIC/'robustness'/condition;target.mkdir(parents=True,exist_ok=True);shutil.copy2(robustdir/(condition+'.npz'),target/'predictions.npz');write(target/'report.json',dict(metrics=metric,paired_difference_vs_clean=delta,scope='Paired artificial perturbations of 100 real historical official photos. Not an independent test or natural-background study.'))
        robust.append(dict(experiment='phase4_severity_sweep',dataset='historically_inspected_official_stratified100',architecture='dinov2_vits14',seed=42,sampling_seed=20261221,condition=condition,evidence=(target/'predictions.npz').as_posix(),configuration='research/results/phase4_v1/protocol.json',**scalar(metric)))
    table(PUBLIC/'robustness_results.csv',robust);copy(Path('robustness')/'records.json')
    # Keep external author/license metadata separate from software licensing.
    table(PUBLIC/'external_attribution.csv',[dict(sample_id=r['sample_id'],role=r['role'],source_class=r['source_class'],artist=r['provenance']['artist'],license=r['provenance']['license'],license_url=r['provenance']['license_url'],source_url=r['provenance']['page_url'],download_url=r['provenance']['download_url'],image_sha256=r['sha256'],capture_date=r['provenance']['capture_date'],capture_evidence=r['provenance']['capture_evidence']) for r in read(ROOT/'external_development.json')+rows])
    print('New fixed confirmation and robustness evidence analyzed',flush=True)


if __name__=='__main__':run()
