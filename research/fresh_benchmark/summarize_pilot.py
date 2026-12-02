"""Publish lightweight evidence from completed pilots; never manufacture missing results."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    from report import report
    report('runs/cpu_pilot_v1',replicates=1000,development=True)
    output=Path('research/results/cpu_pilot');output.mkdir(parents=True,exist_ok=True)
    all_rows=[];artifacts=[];counts={};protocols={};phase_outcomes=[];initializations=[]
    for name,root in [('baseline',Path('runs/cpu_pilot_v1')),('no_augmentation',Path('runs/cpu_pilot_noaug_v1')),('zero_label_smoothing',Path('runs/cpu_pilot_nols_v1'))]:
        summary=root/'development_summary.json'
        if not summary.exists():continue
        protocol=json.loads((root/'protocol.json').read_text());protocols[name]=protocol
        counts[name]={k:len(v) for k,v in protocol['split'].items()}
        runs=json.loads(summary.read_text())
        dst=output/name;dst.mkdir(exist_ok=True)
        for filename in ['protocol.json','development_summary.json','development_analysis.json','development_ablation.csv','development_diagnostics.pdf','development_diagnostics.png','training_trajectories.pdf','training_trajectories.png','development_model_comparison.csv','development_paired_bootstrap.json']:
            if (root/filename).is_file():shutil.copy2(root/filename,dst/filename)
        for r in runs:
            folder=root/f"{r['architecture']}_seed{r['seed']}";target=dst/folder.name;target.mkdir(exist_ok=True)
            initializations.append(dict(experiment=name,**json.loads((folder/'initialization.json').read_text())))
            for filename in ('initialization.json','history.json','frozen_policy.json','failure_review.csv','calibration_predictions.npz','development_predictions.npz'):
                if (folder/filename).is_file():shutil.copy2(folder/filename,target/filename)
            for filename in ('model.pt','last.pt','calibration_predictions.npz','development_predictions.npz'):
                p=folder/filename
                if not p.is_file():raise FileNotFoundError(p)
                artifacts.append(dict(experiment=name,path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
            all_rows.append(dict(experiment=name,architecture=r['architecture'],seed=r['seed'],**r['validation']))
            head=[h for h in r['history'] if h['phase']=='head'];fine=[h for h in r['history'] if h['phase']=='finetune']
            best=max(r['history'],key=lambda h:h['val_macro_f1'])
            phase_outcomes.append(dict(experiment=name,architecture=r['architecture'],seed=r['seed'],selected_phase=best['phase'],head_validation_macro_f1=head[-1]['val_macro_f1'],final_finetune_validation_macro_f1=fine[-1]['val_macro_f1'],final_minus_head_macro_f1=fine[-1]['val_macro_f1']-head[-1]['val_macro_f1']))
    if not all_rows:raise RuntimeError('No completed real-data pilot; refusing to produce results')
    with (output/'validation_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    (output/'artifact_manifest.json').write_text(json.dumps(dict(scope='Locally retained artifacts, not distributed binaries; hashes identify exact evidence',artifacts=artifacts),indent=2))
    (output/'phase_outcomes.json').write_text(json.dumps(dict(scope='Within-run developmental head-to-fine-tuning trajectory, not a causal estimate of a single mechanism',runs=phase_outcomes),indent=2))
    baseline_heads={(r['architecture'],r['seed']):r['initial_head_sha256'] for r in initializations if r['experiment']=='baseline'}
    for arch in {a for a,s in baseline_heads}:
        hashes=[v for (a,s),v in baseline_heads.items() if a==arch]
        if len(set(hashes))!=len(hashes):raise ValueError('Baseline seeds reused initial heads')
    for r in initializations:
        if r['initial_head_sha256']!=baseline_heads[r['architecture'],r['seed']]:raise ValueError('Ablation initialization differs from paired baseline seed')
    (output/'initialization_checks.json').write_text(json.dumps(dict(status='passed',scope='Baseline seeds have distinct fresh heads; each ablation matches its paired baseline initial head exactly',runs=initializations),indent=2))
    acquisition=json.loads(Path('data/acquisition.json').read_text())
    validation=json.loads(Path('runs/cpu_pilot_v1/dataset_validation.json').read_text())
    (output/'dataset_summary.json').write_text(json.dumps(dict(acquisition=acquisition,decoded_images=validation['images'],classes=validation['classes'],cross_split_exact_duplicates=validation['cross_split_exact_duplicates'],retained_development_counts=counts,limitations=validation['limitations']),indent=2))
    shutil.copy2('data/pretrained/provenance.json',output/'pretrained_provenance.json')
    table=[];reliability_table=[]
    for name,arch in sorted({(r['experiment'],r['architecture']) for r in all_rows}):
        rows=[r for r in all_rows if r['experiment']==name and r['architecture']==arch]
        def cell(key):
            values=[r[key] for r in rows if r[key] is not None]
            if not values:return 'undefined'
            return f"{np.mean(values):.4f} ± {np.std(values,ddof=1):.4f}" if len(values)>1 else f"{values[0]:.4f} (one seed)"
        table.append(f"| {name} | {arch} | {len(rows)} | {cell('macro_f1')} | {cell('accuracy')} | {cell('nll')} | {cell('known_coverage')} | {cell('unknown_acceptance')} |")
        reliability_table.append(f"| {name} | {arch} | {cell('known_coverage')} | {cell('accepted_known_error')} | {cell('unknown_acceptance')} | {cell('ood_auroc')} |")
    baseline=protocols['baseline']
    text='''# NutriVision: executed CPU pilot research report

## Status and research scope

These are actual newly optimized classifiers on official Food-101 images, initialized from pretrained backbones. They are a bounded development pilot, not the full primary benchmark, final test results, or evidence of a strongest deployable model. Historical studies remain separate and unchanged. Synthetic software checks are not included in the performance table.

The question is whether pretrained systems differ in classification and rejection behavior under the same small training budget, and whether calibration, rejection scores and training regularization have consistent effects. The contribution is reproducible evaluation and careful interpretation of established methods; no new architecture or original detector is claimed.

## Data and executed budget

'''
    text+=f"The official archive contains {acquisition['bytes']:,} bytes; MD5 `{acquisition['md5']}` and SHA-256 `{acquisition['sha256']}`. All {validation['images']:,} images were decoded, with 101 categories and verified official source counts. Pilot development counts after exact/pixel/dHash screening: `{counts}`. See saved protocols for every index and exclusion. Test images were fingerprinted for contamination screening, but no final test predictions were made.\n\n"
    text+='Pillow emitted a truncated-metadata-read warning during the audit; all RGB image decodes completed. The initial validator did not associate that warning with a specific image ID, which limits metadata-quality diagnosis. The warning is preserved in the training log.\n\n'
    text+=f"Each run used {baseline['args']['head_epochs']} head epoch(s) and {baseline['args']['epochs']} fine-tuning epoch(s), up to {baseline['args']['pilot_per_class']} images per category in each development partition before screening, batch size {baseline['args']['batch_size']}, independent seeds {baseline['args']['seeds']}, and CPU float32. The full planned budget is five head and fifteen fine-tuning epochs on the retained large training split. Pilot training cannot establish convergence or extrapolate learning curves.\n\n"
    text+='''## Validation results

Cells give mean ± sample SD across training seeds. These are proportions, not percentages; NLL is in nats. All seeds share the same images. Temperature and acceptance thresholds were fit only on known calibration images. Unfamiliar acceptance uses the five development unfamiliar categories. Results are conditional on this very small sample and checkpoint selection using the same validation set.

| Experiment | Architecture | Seeds | Macro-F1 | Accuracy | NLL | Known coverage | Unfamiliar acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
'''+ '\n'.join(table)+'\n\n'
    text+='''| Experiment | Architecture | Known coverage | Accepted known error | Unfamiliar acceptance | OOD AUROC (known positive) |
| --- | --- | --- | --- | --- | --- |
'''+ '\n'.join(reliability_table)+'\n\n'
    text+='''## Calibration, selective prediction and ablations

Saved `development_ablation.csv` files compare raw and temperature-scaled probabilities and three fixed rejection scores at calibration-derived operating points. `development_analysis.json` contains paired, within-class image-bootstrap NLL differences, per-category error/acceptance summaries, confusion matrices and threshold-respecting risk–coverage curves. A separate exploratory calibration bootstrap refits temperature and threshold in 100 class-stratified calibration samples while holding each model and validation sample fixed; it measures conditional policy-sampling sensitivity. It was added after the pilot began and is not a primary confirmatory endpoint. No score is promoted based on this development analysis. Temperature-boundary diagnostics flag unstable estimates. Reduced NLL does not imply better unknown rejection or guaranteed calibration transfer.

No-augmentation and zero-label-smoothing runs, when present in the table, change only the named setting relative to EfficientNetV2-S baseline; the same split, seeds, optimizer, epochs and batch size are retained. Report all three seeds and negative or mixed effects. Very short budgets make these sensitivity measurements, not reliable recommendations about optimal regularization.

![Development diagnostics](../research/results/cpu_pilot/baseline/development_diagnostics.png)

The figure is exploratory development evidence. Image intervals condition on fixed trained models, classes and calibration policies. They omit training-population, calibration-estimation and capture-cluster uncertainty. Seed SD measures observed optimization variability but three seeds provide weak evidence about its population distribution. No multiplicity-adjusted significance or superiority claim is made.

Architecture differences in accuracy, macro-F1, coverage, accepted error and unfamiliar acceptance have paired, class-stratified image-bootstrap intervals in [development_paired_bootstrap.json](../research/results/cpu_pilot/baseline/development_paired_bootstrap.json). Each resampled image retains its three seed predictions together. These intervals additionally condition on checkpoint selection using this same validation set, and do not nominate a final model.

## Failure analysis and application validation

Per-category diagnostics and ranked failure-review CSVs identify high-confidence mistakes and accepted unfamiliar images. Blank review fields are unannotated, not evidence of visual inspection. The dominant numerical failures and any actually inspected images should be discussed in the [execution findings](CPU_Pilot_Findings.md). Original labels and outputs remain unchanged.

The FastAPI adapter uses the same resize, center crop and ImageNet normalization as benchmark evaluation, verifies checkpoint hashes, and returns the established response schema. A real-checkpoint/image integration report, if present, verifies each architecture using development images in a temporary app instance. This does not deploy a pilot as the final selected model. The export gate rejects pilot, random-init and development-only runs. Final deployment must wait for complete validation-first primary selection and frozen test evaluation.

## Limitations and outstanding primary experiments

This environment exposes CPU only (8 logical cores, approximately 16 GB RAM), so the full twelve-run, twenty-epoch comparison has not been completed. Pilot samples are tiny and same-source; hyperparameter and pretrained-corpus differences confound architectural interpretation. Official training labels contain noise. dHash screening changes the population and may miss related captures. ImageNet/DINOv2 pretraining overlap is unaudited. Food-101 is not a nonfood or clinical nutrition evaluation. Historical raw predictions and weights remain missing; historical summary claims have not been freshly replicated.

Complete the full protocol on suitable available compute, repeat controlled ablations at that budget, validate annotation/grouping assumptions, freeze the validation-selected individual model, then evaluate once on the retained official test subset and integrate that artifact. No paid compute was provisioned. A full-run accuracy table, final winner and final test claims are deliberately absent because they are unsupported.

## Reproducibility and provenance

See [protocol](Research_Protocol.md), [source audit](Source_and_Methodology_Audit.md), [runbook](../REPRODUCIBILITY.md), training logs and the artifact SHA-256 manifest. Large checkpoints and official image bytes remain in ignored local run/data directories; back them up before moving machines. Compact calibration/development NPZ arrays are versioned with IDs and image hashes, so numerical results and intervals can be recomputed without the images or checkpoint binaries. Training and real-model inference reproduction still require the original data and model artifacts. Epoch recovery persists optimizer, scheduler, scaler and RNG state. AI assisted this implementation, audit and report; the applicant must independently understand and verify all claims and distinguish their own contributions.
'''
    head_selected=sum(r['selected_phase']=='head' for r in phase_outcomes)
    phase_text=f"Across all completed pilot/ablation runs, {head_selected} of {len(phase_outcomes)} validation-selected checkpoints came from the head stage. The saved fine-tuning trajectories are real executed optimization, even when the final selected checkpoint retained the frozen backbone. See [phase outcomes](../research/results/cpu_pilot/phase_outcomes.json) and [training trajectories](../research/results/cpu_pilot/baseline/training_trajectories.png). A decline after fine-tuning does not isolate its cause: extra updates, BatchNorm statistics, learning rate, stochastic augmentation and the tiny sample are possible contributors. A separately controlled frozen-BatchNorm follow-up is a hypothesis, not an established explanation.\n\n"
    text=text.replace('## Calibration, selective prediction and ablations',phase_text+'## Calibration, selective prediction and ablations')
    Path('docs/CPU_Pilot_Research_Report.md').write_text(text,encoding='utf-8')


if __name__=='__main__':main()
