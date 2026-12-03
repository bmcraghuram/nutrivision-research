"""Structured technical handoff, not a manuscript, poster or presentation."""
from datetime import datetime,timezone
from pathlib import Path
import csv
import json
import shutil
import time
import numpy as np
from research.phase4.common import ROOT,PUBLIC,HANDOFF,read,write,sha,arrays,frozen_identity
from research.phase4.analyze import table,scalar
from research.phase4.metrics import evaluate


def text(name,value):
    HANDOFF.mkdir(exist_ok=True);(HANDOFF/name).write_text(value.strip()+'\n',encoding='utf-8',newline='\n')


def loadcsv(path):
    with Path(path).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))


def generate():
    while not (PUBLIC/'adaptation_statistics.json').exists():time.sleep(5)
    while not (PUBLIC/'rank_ablation_statistics.json').exists():time.sleep(5)
    identity=frozen_identity();report=read(PUBLIC/'external_confirmation/report.json');extended=report['primary_extended'];selection=read(ROOT/'frozen_selection.json');adapt=read(PUBLIC/'adaptation_statistics.json');HANDOFF.mkdir(exist_ok=True)
    final=[]
    for phase,cohort,path,scope in [('phase3','official',Path('research/results/phase3_v1/official'),'Reserved official; historical exposure'),('phase3','external',Path('research/results/phase3_v1/external'),'Previously inspected 98-photo independent-source cohort'),('phase4','external_confirmation',PUBLIC/'external_confirmation','156 new-source confirmation photos; capture-session split before inference')]:
        a=arrays(path/'predictions.npz');m=evaluate(a['logits'],a['labels'],a['embedding_distance'],identity['cutoff'],identity['temperature']);r=read(path/'report.json')
        final.append(dict(experiment=phase+'_'+cohort,dataset=cohort,model='dinov2_vits14_frozen_head_seed42',seed=42,model_sha256=identity['model_sha256'],policy_sha256=identity['deployment_sha256'],method='embedding_distance',threshold=identity['cutoff'],temperature=identity['temperature'],evaluation_scope=scope,evidence=(path/'predictions.npz').as_posix(),predictions_sha256=sha(path/'predictions.npz'),configuration='research/results/phase2_v1/candidate/deployment.json',**scalar(m)))
    table(HANDOFF/'FINAL_MODEL_METRICS.csv',final)
    for source,target in [('baseline_comparison.csv','BASELINE_COMPARISON.csv'),('external_evaluation.csv','EXTERNAL_EVALUATION.csv'),('robustness_results.csv','ROBUSTNESS_RESULTS.csv')]:
        rows=loadcsv(PUBLIC/source)
        for row in rows:
            row['supporting_predictions_sha256']=sha(row['evidence'])
            supporting=Path(row['evidence']).parent/'report.json';row['supporting_model_report']=supporting.as_posix() if supporting.exists() else row['configuration']
        table(HANDOFF/target,rows)
    ablations=loadcsv(PUBLIC/'adaptation_results.csv')+loadcsv(PUBLIC/'region_comparison.csv')+loadcsv(PUBLIC/'rank_ablation_results.csv')
    for row in ablations:row['supporting_predictions_sha256']=sha(row['evidence'])
    table(HANDOFF/'ABLATION_RESULTS.csv',ablations)
    inventory=[]
    # Each record identifies its source; rows are not interchangeable independent fits.
    for phase in ('phase2_v1','phase3_v1','phase4_v1'):
        base=Path('research/results')/phase
        for file in sorted(base.rglob('report.json')):
            if 'application_evaluations' in file.parts:continue
            r=read(file);config=r.get('configuration',r);arch=config.get('architecture',r.get('architecture','dinov2_vits14' if phase in ('phase3_v1','phase4_v1') else 'see configuration'));seed=config.get('seed',r.get('seed',42 if phase in ('phase3_v1','phase4_v1') else 'see configuration'))
            prediction=next((file.parent/p for p in ('audit_predictions.npz','predictions.npz','selected_predictions.npz') if (file.parent/p).exists()),None)
            inventory.append(dict(experiment=phase+'/'+file.parent.relative_to(base).as_posix(),phase=phase,model=arch,seed=seed,evaluation_scope=r.get('scope','Historical development; see source report'),source_report=file.as_posix(),source_report_sha256=sha(file),configuration=(file.parent/'configuration.json').as_posix() if (file.parent/'configuration.json').exists() else file.as_posix(),predictions=prediction.as_posix() if prediction else 'see source report',status='actual retained report'))
    for condition in ('baseline','no_augmentation','zero_label_smoothing'):
        folder=Path('research/results/cpu_pilot')/condition
        for file in sorted(folder.glob('*_seed*/report.json')):
            r=read(file);inventory.append(dict(experiment='cpu_pilot/'+condition+'/'+file.parent.name,phase='cpu_pilot',model=r.get('architecture',file.parent.name),seed=r.get('seed','see report'),evaluation_scope='Preliminary development pilot, not final benchmark',source_report=file.as_posix(),source_report_sha256=sha(file),configuration=file.as_posix(),predictions=(file.parent/'development_predictions.npz').as_posix(),status='actual retained report'))
        if not any(r['experiment'].startswith('cpu_pilot/'+condition+'/') for r in inventory):
            summary=folder/'development_summary.json'
            for r in read(summary):
                name=f"{r['architecture']}_seed{r['seed']}";inventory.append(dict(experiment='cpu_pilot/'+condition+'/'+name,phase='cpu_pilot',model=r['architecture'],seed=r['seed'],evaluation_scope='Preliminary development pilot',source_report=summary.as_posix(),source_report_sha256=sha(summary),configuration=(folder/'protocol.json').as_posix(),predictions=(folder/name/'development_predictions.npz').as_posix(),status='actual retained summary'))
    for item in inventory:
        item['dataset']='Food101 development' if item['phase'] in ('cpu_pilot','phase2_v1') else 'See sealed cohort in supporting source report'
        if item['phase']=='phase4_v1' and any(x in item['experiment'] for x in ('/adaptation/','/rank_ablation/')):item['dataset']='Food101 official training-source development audit;380 known photos'
        elif item['phase']=='phase4_v1' and '/external_confirmation' in item['experiment']:item['dataset']='Commons Phase4 session-disjoint confirmation;156 photos'
        if item['model']=='see configuration':item['model']=next((a for a in ('swin_t','convnext_tiny','efficientnet_v2_s','dinov2_vits14') if a in item['experiment']),'see source report')
    for csvname in ('robustness_results.csv','region_comparison.csv','external_evaluation.csv'):
        for row in loadcsv(PUBLIC/csvname):
            experiment=row['experiment']+'/'+row.get('condition',row.get('method','single'))
            inventory.append(dict(experiment=experiment,phase='phase4_v1',model=row['architecture'],seed=row['seed'],dataset=row['dataset'],evaluation_scope=row.get('evaluation_scope','Paired stress experiment on historically inspected photos; not independent confirmation'),source_report=(PUBLIC/'external_confirmation/report.json').as_posix() if csvname!='robustness_results.csv' else (PUBLIC/csvname).as_posix(),configuration=row.get('configuration',(PUBLIC/'protocol.json').as_posix()),predictions=row['evidence'],predictions_sha256=sha(row['evidence']),status='actual retained per-image predictions'))
    for item in inventory:
        if Path(item.get('predictions','')).is_file():item['predictions_sha256']=sha(item['predictions'])
        if Path(item.get('configuration','')).is_file():item['configuration_sha256']=sha(item['configuration'])
    table(HANDOFF/'EXPERIMENT_INVENTORY.csv',inventory)
    statistical=dict(primary_model=identity,new_confirmation=report,expanded_uncertainty=read(PUBLIC/'expanded_uncertainty.json'),adaptation=adapt,rank_ablation=read(PUBLIC/'rank_ablation_statistics.json'),
        calibration_shift=read(PUBLIC/'external_confirmation/calibration_shift.json'),multilabel=read(PUBLIC/'external_confirmation/multilabel_results.json'),localization=read(PUBLIC/'external_confirmation/localization_diagnostics.json'),
        interpretation='Conditional paired image intervals and separate seed variability. No population guarantee, pseudo-independent seed/image pooling, multiplicity-adjusted significance or clinical safety claim.')
    write(HANDOFF/'STATISTICAL_ANALYSIS.json',statistical)
    app=read(ROOT/'application/result.json');services=read(ROOT/'application/service_validation.json');clean=read(ROOT/'clean_install_validation.json');barcode=read(ROOT/'application/barcode_cv_validation.json')
    application=dict(browser_http=app,live_offline_targeted=services,corrected_barcode_fallback=barcode,clean_installed_wheel=clean,
        camera_package_functional_check=read(ROOT/'application/camera_barcode_validation.json'),pipeline_http_parity=read(ROOT/'pipeline_parity/report.json'),
        prior_attempts_retained=['runs/phase4_v1/application/attempt1_result.json','runs/phase4_v1/application/service_validation_initial.json'],
        skipped_or_blocked=[dict(test='Docker image build/runtime',status='blocked',reason='Docker executable/engine unavailable; corrected Dockerfile not runtime-validated'),dict(test='Representative camera-package barcode accuracy benchmark',status='not executed',reason='One genuine licensed package photograph passed both decoders; purposive retrospective functional check only'),dict(test='Hosted private GitHub CI',status='skipped',reason='No paid compute authorized; public-only guard plus optional manual self-hosted workflow'),dict(test='Independent expert recipe/box adjudication',status='not available',reason='Annotations are from one AI-assisted reviewer, not independent human experts')])
    write(HANDOFF/'APPLICATION_TEST_RESULTS.json',application)
    hypotheses=[dict(hypothesis='Single-image official performance transfers unchanged to independent-source photos',status='unsupported',evidence='FINAL_MODEL_METRICS.csv',note='Observed known accuracy drops from97.60% reserved official to76.0% new external; category composition and labels differ.'),
        dict(hypothesis='Averaging/crop/patch primary recognition passes the predefined development improvement safeguards',status='unsupported',evidence='research/results/phase4_v1/development_region_results.json',note='Single-image recipe retained; no post-confirmation replacement.'),
        dict(hypothesis='Region-label unions recover more visible foods',status='exploratory support on weak labels',evidence='research/results/phase4_v1/expanded_uncertainty.json',note='Point micro-F1 gains with paired conditional intervals; no development-selected multi-label winner, expert labels or multiplicity-adjusted confirmation claim.'),
        dict(hypothesis='Prior temperature scaling remains well calibrated under new shift',status='unsupported',evidence='research/results/phase4_v1/external_confirmation/calibration_shift.json',note='Raw T=1 outperforms old fitted temperature on new NLL/Brier/ECE. New-development fitted T helps relative to old T, still worse than raw point estimates; original served policy preserved.'),
        dict(hypothesis='Zero observed nonfood acceptances establishes reliable open-world rejection',status='inconclusive',evidence='research/results/phase4_v1/external_confirmation/subgroups.json',note='0/21 nonfood acceptances with nonzero Wilson uncertainty; 9/60 unfamiliar foods accepted.'),
        dict(hypothesis='Frozen-prefix caching preserves the intended computation',status='supported by numerical/invariant checks',evidence='research/results/phase4_v1/adaptation_validation.json',note='Forward parity and unchanged frozen tensors verified. No isolated wall-clock speedup estimate claimed.')]
    for row in adapt:
        if row['method']=='frozen':continue
        d=row['paired_difference_vs_frozen'];status='development improvement' if d['lower_95']>0 else 'development degradation' if d['upper_95']<0 else 'inconclusive'
        hypotheses.append(dict(hypothesis=row['method']+' improves warm-start development audit F1 over frozen',status=status,evidence='research/results/phase4_v1/adaptation_statistics.json',difference=d,note='Three optimization seeds, shared pretrained/head initialization, inspected development audit. Not independent confirmation or convergence.'))
    write(HANDOFF/'HYPOTHESIS_STATUS.json',hypotheses)
    text('PROJECT_SUMMARY.md',f'''# NutriVision technical handoff

This is the CPU technical release of an unpublished empirical project, not a prepared manuscript, poster or presentation. All figures/tables reference executed experiments. The original selected DINOv2 model and decision policy remain unchanged.

The new acquisition retrieved 342 candidates and retained 208 photographs after blinded source/visual review: 52 development and 156 confirmation, with no shared photographer/date capture session. New confirmation contains 75 known, 60 unfamiliar-food and 21 nonfood images across all ten known classes. Known accuracy is {extended['accuracy']:.4f}, macro-F1 {extended['macro_f1']:.4f}, coverage {extended['known_coverage']:.4f}, accepted-known error {extended['accepted_known_error']:.4f}, and pooled unknown acceptance {extended['unknown_acceptance']:.4f}. Six of 44 accepted known predictions are wrong; nine of 60 unfamiliar foods and zero of 21 nonfoods are accepted. These are small convenience-cohort results with weak single-reviewer labels.

Region methods failed the primary development-selection safeguards, so single-image inference remained selected. Region-label unions show exploratory weak-label gains; no new multi-label winner was selected before confirmation or promoted. Old temperature scaling degrades external probability quality; the new-development scalar candidate helps relative to it but does not beat raw T=1 point estimates. Model/threshold changes after test inspection are forbidden.

The extension executes 18 warm-start adaptation fits (six recipes x three optimization seeds; 250 train, 150 select, 380 inspected development audit; eight epochs), plus six additional LoRA rank 2/8 fits compared with three reused rank 4 controls. This rank study was added after confirmation inspection and is explicitly exploratory on development data only. It also executes 23 paired stress conditions on 100 real source photos, actual local HTTP/Chromium checks and a clean installed-wheel reconstruction test. Exact frozen-prefix caching avoids recomputing unchanged blocks; no isolated wall-clock speedup is claimed. No GPU or paid computing was used. Full end-to-end convergence across all architectures remains unestablished.

Use the CSV inventory for experiment/configuration/seed/evidence identity, the statistical JSON for conditional intervals and hypotheses, and `research/results/phase4_v1/figures` for actual PNG/SVG/PDF figures. The separate report/poster/presentation assistant should write only claims supported by these records. Repository ownership does not certify applicant authorship or independent expert annotation.
''')
    text('MODEL_ARCHITECTURE.md',f'''# Model architecture and deployment contract

Selected model: DINOv2 ViT-S/14, pinned revision7764ea0f912e53c92e82eb78a2a1631e92725fc8,384-dimensional class token,12 transformer blocks,14-pixel patches (16x16 patch grid plus CLS at224x224). Official pretrained encoder remains frozen. A learned384->10 linear head uses L2-normalized CLS features. Preprocessing is validated JPEG/PNG/WebP -> EXIF transpose -> RGB -> resize shorter side256 -> center crop224 -> ImageNet normalization. The upstream model card describes LVD-142M pretraining; corpus overlap cannot be exhaustively audited.

Class order: {', '.join(identity['classes'])}. Temperature{identity['temperature']}; prototype cutoff{identity['cutoff']}; fixed secondary MSP cutoff{identity['confidence_cutoff']}. Acceptance uses maximum cosine to training-only normalized class means, independently of whether the calibrated top probability exceeds MSP. Scores equal to a cutoff are accepted. Neither class scores nor acceptance establish correctness, ingredients, portions or nutrients.

Model SHA256 `{identity['model_sha256']}`; deployment metadata SHA256 `{identity['deployment_sha256']}`; geometry SHA256 `{identity['geometry_sha256']}`. The original bundle is preserved. Optional `NUTRIVISION_EXPECTED_POLICY_SHA256` pins metadata to a trusted deployment hash; the Phase4 launcher pins the original author bundle. Geometry/model hashes are always checked at load. Reconstructed serialization/metadata digests can differ while verified tensors/predictions agree; use that bundle's own trusted hash.

Mahalanobis uses training-only PCA64, per-class means and a tied Ledoit-Wolf residual precision matrix. Nearest-neighbor score is cosine similarity to the10th nearest training reference. Energy is raw-logit logsumexp (temperature1); inverse entropy is1-H/log10; calibrated confidence uses the frozen scalar. Higher scores indicate known-like inputs for every method. Detector-specific thresholds were fixed on development. FPR95 is a descriptive ROC functional, never a new deployment cutoff.

LoRA: rank4,alpha8, final-two-block qkv; adapters:384->16->384 GELU residual after final two blocks, zero-up initialization. This simplified placement is not the full Houlsby recipe. Both update the head. Partial/progressive/rate recipes and the exact balanced batches are in `research/phase4/adapt.py`; progressive unfreezes last2 blocks after two head-only epochs and last6 after epoch5. All18 runs warm-start the same already trained seed42 head; optimization seeds change ordering/PEFT initialization, not pretraining.

```mermaid
flowchart LR
  A[Image upload] --> B[EXIF RGB preprocessing]
  B --> C[Frozen DINOv2 CLS]
  C --> D[Linear head and fixed temperature]
  C --> E[Training-only prototypes]
  D --> F[Class probabilities]
  E --> G[Fixed acceptance rule]
  F --> H[Response and metadata history]
  G --> H
  I[Explicit package barcode or search] --> J[Open Food Facts]
  J --> K[Product nutrition per recorded basis]
```

Nutrition lookup is separate from food-category recognition. No Grad-CAM is available for this selected model. Spatial patch/crop outputs are experimental localization/recognition diagnostics, not explanation faithfulness or a trained food detector.
''')
    text('DATASET_PROVENANCE.md','''# Dataset provenance and split documentation

Food-101: official ETH distribution,101,000 images /101 categories, with750 train and250 test images per source category. This project evaluates ten known categories and designated unfamiliar classes, not a101-class leaderboard. The complete image byte audit was rerun;505 RGB/dHash fingerprints were independently spot-checked. Archive checksums and official metadata pins remain in previous evidence. The dataset's noisy training labels and historical test exposure remain limitations. Original images are not redistributed or relicensed by this repository; consult the dataset distribution and image-source terms.

New Commons acquisition: fixed intitle recipe/object queries, newest-upload ordering, bounded pages, own-work metadata, post-2023 capture date, minimum256-pixel side and a CC0/CC BY/CC BY-SA whitelist. Full source records, per-file authors/licenses/URLs, raw API metadata, hashes and exclusions are in `research/results/phase4_v1`.342 candidates ->208 retained after visual/metadata review. Wrong referents, illustrations, unfinished/uncertain dishes and visibly redundant prior/current views were excluded. Greek salad/frozen yogurt remained unavailable in the bounded eligible pool; some known classes are sparse. Regional unfamiliar categories include dosa,idli,biryani,samosa,pad thai and bibimbap. English title/own-work-string retrieval creates availability/language bias.

The reviewer saw images/descriptions but no new prediction outputs. Review was not blind to the model identity or earlier-study findings and was not independent expert adjudication. Labels include primary source class, visible known-label set, multiple-food flag, ambiguity eligibility and selected coarse target boxes. Those boxes and labels are weak annotations, not detection gold standards. Source-category unknowns may contain known side foods; the strict known-absent subset is reported separately. Multi-label results exclude explicitly ambiguous eligibility cases.

Photographer/date sessions are assigned before inference by SHA256(author|capture_date|phase4_salt), first8 hex modulo4:0 development, otherwise confirmation.52 development /156 confirmation have zero shared capture-session identifiers. The same photographer, recipe or object may recur on another date; this is not photographer-disjoint or a representative population sample. Third-party camera/page dates and own-work claims are not cryptographic authenticity guarantees. Post-2023 dates reduce pretraining-overlap risk but do not prove complete pretraining disjointness.

Byte SHA256, canonical RGB and dHash<=4 screening covers all Food-101 images, prior external candidate references and current candidates. Manual review additionally excluded visually redundant scenes. This does not exhaust all semantic/crop/instance duplicates. All208 retained file fingerprints and license/date metadata were independently revalidated.

Exact labels and selection records precede confirmation. A retrospective check of actual saved-output filesystem times supports that chronology; it is not an invented earlier start record or an independently registered preregistration. The original protocol/model/policy remain immutable. Raw photos, contact sheets and full banks stay local with source/license records and need separate backup. Statistical figures contain no third-party photos; application screenshots have explicit photo attribution in their directory.
''')
    text('RESEARCH_LIMITATIONS.md','''# Research limitations

- Ten known classes; no complete101-class or converged multi-seed full-data fine-tuning benchmark. CPU optimization is real, but finite warm-start runs do not establish backbone convergence.
- Official test data have historical exposure. Previously inspected external data are development/historical only in this extension. New confirmation is a small, imbalanced Commons convenience sample with limited photographer/category diversity.
- Recipe/class mappings, multi-food flags and coarse boxes have one AI-assisted reviewer. Independent expert adjudication is absent. Food-class granularity, regional variants, composite dishes and hidden ingredients introduce ambiguity.
- Capture sessions are disjoint, not all photographers/objects across dates. Metadata dates and pretraining overlap cannot be fully authenticated. dHash screening is not exhaustive semantic deduplication.
- Region recipe selection uses development only and retains single inference. Multi-label unions have exploratory weak-label gains but no preselected multi-label winner, expert ground truth or general object-detection claim. They were not promoted after confirmation.
- Model/calibration/threshold uncertainty, label uncertainty, unseen classes and population shift are not covered by fixed-cohort image intervals. Seed SD has only three optimization seeds sharing the same pretrained/head initialization. Avoid pseudo-replication and universal significance claims.
- Raw T=1 beats both old and newly fitted temperature point estimates on this confirmation cohort. External calibration/rejection remains unresolved. Zero observed nonfood acceptances is not zero risk.
- Robustness transformations are artificial paired manipulations of real source photos. Center occlusion/border changes do not establish natural occlusion, background or lighting invariance; border changes also alter foreground scale.
- CPU latency/RSS were sampled during other research work; sampled RSS is not a continuously measured peak. No internet-hosted production load test or Docker runtime execution was possible without an installed engine.
- Barcode decoding passed a generated EAN software fixture and one licensed genuine package photograph with both decoding backends. The photograph was chosen purposively after review and is a retrospective functional check, not a blinded or representative barcode accuracy benchmark. Live nutrition services were intermittent; failures and actual retries remain logged. Offline food inference assumes all model/code assets are cached.
- Full checkpoints/raw photos remain local and require independent backup. Hash registries are not backups. Clean installation/reconstruction was tested on Windows Python3.14 CPU; other platforms and exact binary serialization are not guaranteed.
- Food recognition does not estimate nutrients, portion mass, allergens or clinical safety. No new architecture, algorithmic novelty, peer-reviewed publication or applicant-only authorship is claimed.
''')
    text('CONTRIBUTION_RECORD.md','''# Contributions and AI assistance

This release was extensively AI assisted: source/research auditing, acquisition and duplicate checks, the first visual/metadata annotation pass, exact frozen-prefix engineering, training/inference orchestration, bug fixes, statistical code, software/browser/clean-install validation, figures and technical handoff preparation. The single AI-assisted annotation pass is not independent human/expert adjudication.

The repository contains user-supplied historical source/evidence and subsequent AI-assisted implementation. Ownership, Git identity and execution logs do not establish which lines the applicant personally authored. No new applicant-authored work is independently certified here. The applicant should personally verify and explain the code, hypotheses, data splits, licenses, uncertainty and negative findings and disclose assistance under institutional requirements.

Architectures/pretrained encoders, temperature scaling, entropy/energy/prototype/Mahalanobis/nearest-neighbor scoring, bootstrap, LoRA and adapters are established methods. The defensible contributions are empirical comparisons, controlled investigations, negative results, traceable artifacts and research software engineering. The after-block adapter and patch-component heuristic are implementation variants, not evidence of an original validated algorithm. No manuscript/poster/presentation was produced for this phase; a separate assistant is responsible for academic deliverables.
''')
    text('REPRODUCIBILITY.md','''# Reproduction and backup commands

Run from a repository checkout. Use Python>=3.12; author verification used Python3.14.8/Windows and torch2.15 CPU. Install the recorded dependencies, then validate:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -e '.[benchmark,dev,barcode-cv,validation]'
.venv/Scripts/python -m pip check
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m unittest discover -s research/fresh_benchmark -p 'test_*.py' -v
node --check nutrivision/web/app.js
.venv/Scripts/python -m research.phase4.verify_release
```

Offline numerical verification needs committed compact predictions/head/geometry, not source photos or full model downloads. Historical Phase2 and Phase3 reanalysis commands remain available and preserve old evidence. The original pilot verifier now accepts `--scratch` and `--output` so a fresh recomputation does not overwrite old checks.

For model reconstruction, use the pinned official encoder plus published Phase2 learned head/geometry:

```powershell
New-Item -ItemType Directory -Force data/pretrained | Out-Null
$env:TORCH_HOME=(Resolve-Path data/pretrained).Path
python -m research.phase2.reconstruct --output runs/reconstructed_selected
$env:NUTRIVISION_RUN='runs/reconstructed_selected'
python -m research.phase4.server
```

Default Phase4 author launch uses `runs/phase2_v1/deployment` and pins its trusted metadata hash. For a reconstructed bundle, set `NUTRIVISION_EXPECTED_POLICY_SHA256` to its own trusted metadata SHA256 if pinning is desired. Serialization/deployment digests can differ while numerical tensors/policy match; retain reconstruction provenance. Offline operation requires pretrained code/weights to be cached; `NUTRIVISION_OFFLINE=1` disables external nutrition calls, not local classification. Set `OFF_USER_AGENT` for genuine nutrition requests.

The executable CPU-validation notebook reads real committed artifacts and reruns numerical checks; it does not fabricate or retrain missing experiments. See `research/phase4/README.md` for acquisition/review/sealing, inference, adaptation, robustness and analysis commands. Do not rerun blinded annotation decisions over a sealed cohort or tune on inspected confirmation. A fresh live Commons search is a new acquisition, not exact historical reproduction.

Large raw photos, prefix banks, full selected/last checkpoint and optimizer/RNG states remain under ignored data/runs directories. Back up those directories to independent storage, together with the checkpoint registry. Compact frozen/LoRA/adapter tensors are versioned; full partial/progressive/discriminative recovery weights are local. Epoch recovery was actually exercised; no bitwise uninterrupted-control guarantee is claimed. Preserve all prior phase directories and commits.

Dockerfile uses CPU PyTorch and the selected schema2 application, with model and pretrained-cache volumes required. No Docker executable/engine was available, so build/run are unverified. The manual GitHub workflow requires an owner-managed `nutrivision-cpu` runner and does not provision one or consume hosted minutes. Keep the repository private.
''')
    text('REFERENCE_SOURCES.md','''# Primary reference sources

- Food-101 official dataset/paper: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/ — Bossard, Guillaumin and Van Gool, ECCV2014; source split and label-noise description.
- DINOv2 pinned source/model card: https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/MODEL_CARD.md —384-dimensional ViT-S,14-pixel patches, CLS/patch outputs, LVD-142M pretraining and Apache2 model-card license.
- DINOv2 paper: https://arxiv.org/abs/2304.07193 — established pretrained representation, not this project's original architecture.
- LoRA: https://arxiv.org/abs/2106.09685 — Hu et al.; frozen base with trained low-rank updates.
- Adapters: https://proceedings.mlr.press/v97/houlsby19a.html — Houlsby et al.; this project's after-block placement is simplified, not an exact replication.
- Temperature calibration: https://proceedings.mlr.press/v70/guo17a.html — Guo et al.; scalar scaling is established.
- Wikimedia Commons reuse: https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia — each file's credit/license conditions apply. Individual source-page/license links and actual metadata are in external_attribution.csv and dataset manifests.
- Creative Commons BY-SA4: https://creativecommons.org/licenses/by-sa/4.0/ — credit, modification notice and applicable share-alike requirements; do not relicense source photos under the software license.
- Open Food Facts API documentation: https://openfoodfacts.github.io/openfoodfacts-server/api/ref-v2/ — product/search service used in actual lookup checks.
- OpenCV barcode API: https://docs.opencv.org/4.x/dc/df7/classcv_1_1barcode_1_1BarcodeDetector.html — CPU typed barcode decoder and detector scales.

Authoritative experimental sources are the committed per-image arrays, configurations, immutable selection records, model/head/geometry hashes, actual training logs and application validation records. No unsupported citation, algorithmic novelty or external performance figure is supplied.
''')
    text('AUDIT_FINDINGS.md','''# Implemented audit corrections

1. The pilot numeric verifier previously refused an already existing scratch directory and wrote its check into historical public evidence. New scratch/output arguments support an independent rerun without overwriting that history; byte-identical pilot tables were reproduced.
2. Temperature fitting now promotes stored float32 logits to float64 before scalar optimization, avoiding dtype-dependent objective behavior in future fits. Historical fitted values/models were not recalibrated or rewritten.
3. Cached and full-backbone adaptation batch boundaries were initially inconsistent. The discriminative comparator was corrected before it began; the trainer was actually interrupted after a cached-method checkpoint and resumed. Shared exact batches are now used. No existing result was silently reinterpreted as a different training recipe.
4. Image fingerprint calculation was separated from the external256-pixel eligibility rule. Valid smaller official Food-101 images can be fingerprinted; external acquisition retains its minimum-size rule. Full image hashes and independent RGB/dHash checks pass.
5. Selected prototype inference previously computed unused Mahalanobis/nearest-neighbor scores. The API requests only the needed score with identical numerical output and unchanged model/policy artifacts.
6. Optional trusted metadata-hash pinning rejects changed decision policies; model/geometry load hashes remain enforced. A disposable reconstructed bundle is used for real tamper checks.
7. Barcode outputs now use product-compatible lengths. An actual OpenCV fallback was added for unavailable ZBar; its first resolution-sensitive fixture failure was preserved and corrected with a bounded detector pyramid/scales. Small images return no decoded codes rather than a resize error. This is a software fixture, not a camera benchmark.
8. Product HTTP404 maps to not found rather than an upstream outage. Explicit offline mode keeps local recognition available. Transient upstream errors have one bounded retry; persistent errors remain visible and are logged without credential values. Actual service failures/retries are retained.
9. History's probability column is labeled Confidence, mobile buttons avoid awkward wrapping, and evaluation records include the newly confirmed cohort. Actual Chromium uploads/export, responsive layouts, failures and history are tested.
10. Docker configuration now installs CPU PyTorch and research packages needed by schema2 inference. Runtime remains blocked by the absent engine. Clean installed-wheel dependency checking exposed an overly broad manual Pillow install; the project constraint was applied, pip check passed and reconstructed real-photo parity was validated outside the checkout.

Final source snapshots and tests bind the release implementation. Historical notebooks/experimental artifacts retain machine paths as provenance; active source uses relative/configurable paths. No credential-pattern matches were found by the static scan; that is not an exhaustive security guarantee.
''')
    print('Structured technical handoff generated from verified results',flush=True)


if __name__=='__main__':generate()
