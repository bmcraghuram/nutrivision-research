"""Reproduce the score audit: python analyze.py /path/to/upload /path/to/output.
No TensorFlow, model weights, or image downloads required. Test-derived thresholds
are exploratory diagnostics only, never replacements for the frozen policy.
"""
import csv, hashlib, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(path, rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)
def main(source,output):
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=list(csv.DictReader((source/'manifest.csv').open()));test=[r for r in manifest if r['split']=='test']
    frozen=json.loads((source/'frozen_development.json').read_text());report=json.loads((source/'rejection_report.json').read_text())
    assert sha(source/'manifest.csv')==frozen['dataset_manifest_sha256']
    assert sha(source/'frozen_development.json')==report['frozen_policy_sha256']
    assert len(manifest)==900 and len(test)==450
    for key in ['sample_id','sha256','pixel_sha256','source_image_sha256']:
        assert len({r[key] for r in manifest})==len(manifest),f'Duplicates: {key}'
    assert set(r['class_name'] for r in manifest if r['split']=='development' and r['is_id']=='0').isdisjoint(
        r['class_name'] for r in test if r['is_id']=='0')
    classes=sorted(frozen['protocol']['known']);seeds=[42,43,44];methods={'baseline':'calibrated_msp','candidate':'prototype_cosine'}
    arrays={}; summary=[]; class_rows=[];confusions=[];exploratory=[]
    truth=np.array([classes.index(r['class_name']) if r['is_id']=='1' else -1 for r in test]);known=truth>=0
    for seed in seeds:
        with np.load(source/f'test_seed{seed}.npz',allow_pickle=False) as z: d={k:z[k].copy() for k in z.files}
        assert set(d)=={'prediction','truth','known','baseline','candidate'}
        assert all(v.shape==(450,) for v in d.values())
        assert np.array_equal(d['truth'],truth) and np.array_equal(d['known'],known)
        assert d['known'].dtype==bool and np.issubdtype(d['prediction'].dtype,np.integer)
        assert ((d['prediction']>=0)&(d['prediction']<len(classes))).all()
        for name in methods:assert np.isfinite(d[name]).all()
        assert ((d['baseline']>=0)&(d['baseline']<=1)).all()
        assert ((d['candidate']>=-1.000001)&(d['candidate']<=1.000001)).all()
        arrays[seed]=d
        for name,method in methods.items():
            score=d[name];threshold=frozen['policies'][str(seed)][method];accepted=score>=threshold
            accepted_id=known&accepted;wrong=d['prediction']!=truth
            result=dict(seed=seed,method=method,n_id=int(known.sum()),n_ood=int((~known).sum()),
                accuracy_id=float((~wrong[known]).mean()),coverage_id=float(accepted[known].mean()),
                acceptance_rate_ood=float(accepted[~known].mean()),error_rate_accepted_id=float(wrong[accepted_id].mean()),
                accepted_id=int(accepted_id.sum()),accepted_id_mistakes=int((accepted_id&wrong).sum()),
                accepted_ood=int((accepted&~known).sum()))
            exported=next(r for r in report['results'] if r['seed']==seed and r['method']==method)
            assert threshold==exported['threshold']
            for k in ['accuracy_id','coverage_id','acceptance_rate_ood','error_rate_accepted_id']:
                assert math.isclose(result[k],exported[k],abs_tol=1e-12)
            summary.append(result)
            for label in sorted({r['class_name'] for r in test}):
                ix=np.array([r['class_name']==label for r in test]);is_id=bool(known[ix][0])
                class_rows.append(dict(seed=seed,method=method,class_name=label,is_id=int(is_id),n=int(ix.sum()),
                    accepted=int(accepted[ix].sum()),acceptance_rate=float(accepted[ix].mean()),
                    correct=int((~wrong[ix]).sum()) if is_id else '',
                    accuracy=float((~wrong[ix]).mean()) if is_id else '',
                    accepted_wrong=int((accepted[ix]&wrong[ix]).sum()) if is_id else ''))
            # Test-label-dependent threshold, strictly exploratory (not deployable).
            diagnostic_threshold=float(np.sort(score[known])[40]);accept=score>=diagnostic_threshold
            exploratory.append(dict(seed=seed,method=method,diagnostic_test_threshold=diagnostic_threshold,
                actual_test_coverage=float(accept[known].mean()),acceptance_rate_ood=float(accept[~known].mean()),
                accepted_id_error=float(wrong[known&accept].mean()),status='EXPLORATORY: fitted using final-test known labels'))
        for (true,pred),count in Counter(zip(truth[known],d['prediction'][known])).items():
            if true!=pred:confusions.append(dict(seed=seed,true_class=classes[true],predicted_class=classes[pred],count=count))
    per_image=[]
    for i,r in enumerate(test):
        record=dict(sample_id=r['sample_id'],image_path=r['path'],class_name=r['class_name'],is_id=r['is_id'])
        wrongs=[];ba=[];ca=[]
        for seed,d in arrays.items():
            wrong=bool(known[i] and d['prediction'][i]!=truth[i]);wrongs.append(wrong)
            baseline_accepted=d['baseline'][i]>=frozen['policies'][str(seed)]['calibrated_msp'];ba.append(bool(baseline_accepted))
            candidate_accepted=d['candidate'][i]>=frozen['policies'][str(seed)]['prototype_cosine'];ca.append(bool(candidate_accepted))
            record.update({f'predicted_seed{seed}':classes[int(d['prediction'][i])],f'wrong_seed{seed}':int(wrong),
                f'baseline_probability_seed{seed}':float(d['baseline'][i]),f'baseline_accepted_seed{seed}':int(baseline_accepted),
                f'candidate_similarity_seed{seed}':float(d['candidate'][i]),f'candidate_accepted_seed{seed}':int(candidate_accepted)})
        record.update(wrong_seed_count=sum(wrongs),baseline_accept_seed_count=sum(ba),candidate_accept_seed_count=sum(ca),
            baseline_wrong_accepted_seed_count=sum(w and a for w,a in zip(wrongs,ba)),
            candidate_wrong_accepted_seed_count=sum(w and a for w,a in zip(wrongs,ca)),
            mean_baseline_probability=float(np.mean([d['baseline'][i] for d in arrays.values()])))
        if not known[i]: priority=1 if all(ba) else 2 if all(ca) else 4
        else:priority=1 if record['baseline_wrong_accepted_seed_count']==3 else 2 if record['candidate_wrong_accepted_seed_count']==3 else 3 if all(wrongs) else 4
        record.update(review_priority=priority,review_label_issue='',review_multiple_foods='',review_crop_or_quality='',review_notes='')
        per_image.append(record)
    per_image.sort(key=lambda r:(r['review_priority'],-r['mean_baseline_probability']))
    write_csv(output/'image_review.csv',per_image);write_csv(output/'class_results.csv',class_rows)
    write_csv(output/'seed_results.csv',summary);write_csv(output/'confusions.csv',confusions)
    write_csv(output/'exploratory_equal_test_coverage.csv',exploratory)
    persistent={}
    for label in classes:
        ix=np.array([r['class_name']==label for r in test]);wrong=np.stack([d['prediction'][ix]!=truth[ix] for d in arrays.values()])
        persistent[label]=dict(mean_accuracy=float(1-wrong.mean()),wrong_all_three=int(wrong.all(axis=0).sum()))
    audit=dict(checks='Manifest hash, frozen-policy hash, exact row-aligned truths/known masks, score validity and reported point metrics verified.',
        limits='NPZ lacks sample IDs; alignment uses the frozen manifest order and matching truth/mask arrays. Same-class permutations cannot be independently ruled out. Image bytes were not supplied; no visual review, rehashing or capture-group audit performed.',
        manifest_counts=dict(Counter(f"{r['split']}/is_id={r['is_id']}" for r in manifest)),
        input_sha256={p.name:sha(p) for p in [source/'manifest.csv',source/'frozen_development.json',source/'rejection_report.json']+[source/f'test_seed{s}.npz' for s in seeds]},
        known_class_errors=persistent,
        persistent_ood_accepted={name:sum(r['is_id']=='0' and r[f'{name}_accept_seed_count']==3 for r in per_image) for name in methods},
        persistent_wrong_id_accepted={name:sum(r['is_id']=='1' and r[f'{name}_wrong_accepted_seed_count']==3 for r in per_image) for name in methods})
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    avg=lambda method,key:np.mean([r[key] for r in summary if r['method']==method])
    comparison=table(['Metric (mean across three seeds)','Probability baseline','Feature distance'],[
        ['Known-food accuracy',f"{avg('calibrated_msp','accuracy_id'):.1%}",f"{avg('prototype_cosine','accuracy_id'):.1%}"],
        ['Known-food acceptance',f"{avg('calibrated_msp','coverage_id'):.1%}",f"{avg('prototype_cosine','coverage_id'):.1%}"],
        ['Unfamiliar-food acceptance',f"{avg('calibrated_msp','acceptance_rate_ood'):.1%}",f"{avg('prototype_cosine','acceptance_rate_ood'):.1%}"],
        ['Error among accepted known images',f"{avg('calibrated_msp','error_rate_accepted_id'):.1%}",f"{avg('prototype_cosine','error_rate_accepted_id'):.1%}"]])
    unknown_table=table(['Unfamiliar class (50 images each)','Probability acceptance','Feature-distance acceptance'],[
        [label]+[f"{np.mean([r['acceptance_rate'] for r in class_rows if r['class_name']==label and r['method']==method]):.1%}" for method in methods.values()]
        for label in sorted({r['class_name'] for r in test if r['is_id']=='0'})])
    equal_table=table(['Exploratory diagnostic at 80% test coverage','Probability','Feature distance'],[
        ['Unfamiliar acceptance']+[f"{np.mean([r['acceptance_rate_ood'] for r in exploratory if r['method']==method]):.1%}" for method in methods.values()],
        ['Accepted known-prediction error']+[f"{np.mean([r['accepted_id_error'] for r in exploratory if r['method']==method]):.1%}" for method in methods.values()]])
    doc=f'''# NutriVision rejection experiment and error analysis

Prepared 6 October 2026. This report describes the uploaded local three-seed experiment, not the originally packaged seed 42 model. No image inspection or new training was performed.

## Research question

Can confidence, logit energy, or similarity to training-class feature means distinguish familiar food classes from unfamiliar classes, while retaining useful known-food predictions?

## Design

The pinned Food-101 mirror revision is {frozen['protocol']['revision']}. The extension manifest contains 900 images: 200 known development, 250 unknown development, 200 known final test, and 250 unknown final test. Development and test unfamiliar classes are disjoint. All three seeds share the same 450 test images; they are not 1,350 independent image observations.

Known development images came from the official training source and known final-test images from the official test source under the notebook protocol. Original pilot training images alone formed class feature means. Stored hash fields contain no repeats across the extension. Hashes cannot validate unseen image bytes; perceptual duplicate screening was declared by the downloader but was not independently rerun here.

Methods were calibrated maximum softmax probability, negative logit energy with T=1, and maximum cosine similarity to normalized class feature means. Thresholds retained 80% of known development images. Feature distance was selected as the better of the two alternatives; the rule did not require beating probability. Development mean unknown acceptance: probability 30.4%, feature distance 31.1%, energy 36.8%. Probability also had lower accepted-known error (5.2% versus 9.0% for feature distance). The alternative was a comparator, not an established upgrade.

## Frozen final-test results

{comparison}

Mean AUROC was 0.810 for probability and 0.831 for feature distance. Each reported per-seed paired AUROC 95% interval includes zero difference. This does not establish a reliable AUROC improvement. Bootstrap intervals assume independent images; class and capture clustering were not accounted for. They condition on the chosen development policy and do not measure policy-selection uncertainty.

The methods achieved different final known-food coverage despite the same development target. The higher feature-distance unfamiliar acceptance at this operating point must be read with its higher known coverage. Classification accuracy is identical because the classifier predictions are unchanged.

## Class-specific unfamiliar-food failures

{unknown_table}

Ceviche is the most frequently accepted unfamiliar class for both scores. Feature distance rejects panna cotta much more effectively, but accepts more bibimbap, ceviche and gnocchi. These are numerical patterns, not visual or causal explanations. Every unknown class has just 50 images.

Probability accepts {audit['persistent_ood_accepted']['baseline']} of 250 unfamiliar images under all three seeds; feature distance accepts {audit['persistent_ood_accepted']['candidate']}. Probability repeatedly accepts {audit['persistent_wrong_id_accepted']['baseline']} incorrect known-food images under all seeds; feature distance repeatedly accepts {audit['persistent_wrong_id_accepted']['candidate']}.

## Known-class errors

'''+table(['Known class','Mean accuracy','Same images wrong in all three seeds'],[[label,f"{v['mean_accuracy']:.1%}",v['wrong_all_three']] for label,v in sorted(persistent.items(),key=lambda x:x[1]['mean_accuracy'])])+f'''

These results identify images to inspect. They do not show whether the error comes from labeling, image quality, semantic similarity, or learned features.

## Exploratory coverage diagnostic — not a new tested policy

For diagnosis only, thresholds were computed from known final-test scores to make each score accept exactly 80% of known test images. This uses final-test labels and must never be presented as a prospective deployment policy, a frozen primary result, or proof that a tuned method generalizes.

{equal_table}

At the same diagnostic coverage, feature distance accepts fewer unfamiliar foods, but it still accepts more incorrect known predictions. This changes the interpretation: score ranking has useful class-dependent information, while development-to-test threshold transfer and prediction reliability need separate study. The higher unknown acceptance at the original operating point does not imply universally worse OOD separation.

## Integrity and practical limits

The uploaded manifest matches the frozen manifest hash. The uploaded frozen policy matches the hash in the final report. NPZ truths and known/unknown masks align with test rows in manifest order; scores are finite and valid. Recomputed point metrics match the final report. NPZ files lack sample IDs; a permutation within one class cannot be ruled out from labels alone. Future exports should include sample IDs and image hashes.

Model weights, registries, image bytes and development NPZ files were not supplied. Their stored hashes and execution chronology cannot be independently verified. The local seed 42 model-file hash differs from the earlier packaged seed 42 artifact; retraining or re-saving must be clarified before combining those histories. The report records Python {report['software']['python']}, TensorFlow {report['software']['tensorflow']}, and NumPy {report['software']['numpy']}; preserve this environment with the experiment.

This remains a small same-domain food pilot. ImageNet pretraining overlap is unaudited. There is no nonfood evaluation, portion/nutrition estimation, or explanation-faithfulness experiment. No new-method novelty is claimed.

## Image review and follow-up

Use image_review.csv and Review_Failures.ipynb with your existing local image folder. Priority 1 includes unfamiliar images accepted by probability under all seeds and known images incorrectly accepted by probability under all seeds. Priority 2 includes additional persistent feature-distance failures. Review images to record ambiguous labels, multiple foods, crop/quality issues, and notes. Preserve original labels and frozen outputs; any corrections create a new explicitly versioned analysis.

First inspect ceviche and gnocchi unfamiliar acceptance, persistent ice-cream/omelette errors, and the disagreement between the two methods on panna cotta. Then form one specific hypothesis from that review. A useful possible direction is whether development threshold transfer can be improved while limiting accepted-known error; this is a future question, not an established solution. Any follow-up should choose methods and operating constraints on development data and reserve fresh class/image groups for final evaluation. Do not optimize this final test repeatedly.

For PhD materials, describe this as a reproducible comparison of established rejection scores with three training seeds and a documented negative operating-point result. The concrete contribution is measurement and analysis, not proof of a novel reliable detector.

## Reproducing the audit

Place manifest.csv, frozen_development.json, rejection_report.json and all three test_seed*.npz files in one input folder. Run `python analyze.py INPUT_FOLDER OUTPUT_FOLDER` with NumPy installed. The script performs no training, changes no input files, and does not load pickled NumPy objects.
'''
    (output/'Experiment_Report.md').write_text(doc)
    print(json.dumps(audit['persistent_ood_accepted']));print('Audit and report generated.')
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
