"""Generate research tables and consolidated prose only from published measurements."""
from pathlib import Path
import csv
from research.phase3.common import PUBLIC,read


def pct(value):return f'{100*value:.2f}%'


def ci(value):return f"{pct(value['estimate'])} [{pct(value['lower_95'])}, {pct(value['upper_95'])}]"


def run():
    official=read(PUBLIC/'official/report.json');external=read(PUBLIC/'external/report.json');extra=read(PUBLIC/'supplementary_analysis.json');protocol=read(PUBLIC/'protocol.json');identity=protocol['identity']
    text='''# NutriVision: selective food recognition under distribution shift

## Abstract

This unpublished empirical research project asks when adapting a pretrained food classifier helps, when it degrades, and when the classifier should abstain. Phase 2 compared EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny and DINOv2 with independently optimized heads, three seeds, nested data-size experiments, six rejection scores and controlled small-budget adaptation. Development selection chose one frozen DINOv2 ViT-S/14 classifier and class-prototype cosine policy. Phase 3 preserved that candidate and evaluated a sealed reserved official cohort and independently acquired, license-screened external photographs. The external results expose a substantial generalization gap. Contributions are the controlled empirical investigation, negative results, provenance and reproducible implementation; no original algorithm is claimed.

## Research design and evidence boundaries

The official Food-101 archive was acquired and checksum validated; the complete 101,000-image audit is preserved. This experiment is **ten-known-class recognition**, with ten designated Food-101 unfamiliar categories in the reserved evaluation. It is not a 101-class Food-101 leaderboard result. The official split has historical NutriVision exposure. The newly sealed run uses a frozen prospective decision rule, but cannot erase that history or establish newly untouched test independence.

Phase 2 used only official training-source images: 5,993 training, 750 validation (370 selection / 380 audit), 750 calibration and 3,743 unfamiliar development images (1,871 selection / 1,872 audit). Twelve independent heads trained for 100 epochs across four pretrained systems and three seeds; 36 matched heads trained on nested 100/500/1,500-image subsets. Twenty-one one-seed, 100-image, eight-epoch adaptation runs, eight ridge fits and 30 archived-checkpoint reference/intervention conditions supplement the comparison. These are different experimental units and budgets, not 107 interchangeable replications. The [Phase 2 report](Phase2_Research_Report.md) contains the complete architectural comparison and sample-efficiency evidence. Swin and ConvNeXt received execution priority; DINOv2 nevertheless won the predeclared development criterion. Pretraining corpora and objectives differ, so this is a pretrained-system comparison, not isolated architecture causality.

Selection was finalized on development selection data before the development audit, reserved official inference or external inference. Temperature was fit on known calibration images; the rejection cutoff targets known calibration coverage. No unfamiliar test image, external label or confirmation result was used to fit the encoder, head, prototypes, temperature or thresholds. The source protocol, audit timestamps, inference-start records, image hashes and complete per-image outputs are versioned.

## Frozen artifact audit

'''
    text+=f'''The encoder/head weight SHA256 is `{identity['model_sha256']}`; deployment metadata SHA256 is `{identity['deployment_sha256']}`. The geometry hash is `{identity['geometry_sha256']}`. The existing Phase 2 bundle remains byte-identical. Temperature is **{identity['temperature']:.16g}**, prototype maximum-cosine cutoff **{identity['cutoff']:.16g}**, and fixed secondary maximum-probability cutoff **{identity['confidence_cutoff']:.16g}**. Scores at or above the cutoff are accepted. Prototypes are training-only normalized class means; the linear head operates on normalized pretrained embeddings. This is an established cosine/prototype baseline, not a new rejection algorithm.

The reserved manifest contains **{official['n']:,} images**, {official['n_known']:,} known and {official['n_unfamiliar_food']:,} unfamiliar. Its exact byte, canonical RGB and dHash-distance-at-most-four screening found no conflicts against the 11,236 Phase 2 fitting/development records. Every inference upload is checked against its sealed image SHA256. All saved logits were independently reconstructed from public learned head tensors and embeddings; prototype and probability scores and primary/secondary metrics were independently recomputed. Full pretrained-encoder image inference still requires the separately downloaded official weights.

## Fixed-policy confirmation results

All classification metrics below use every known image, including abstained images. Selective error is conditional on accepted known images. Unknown acceptance pools unfamiliar foods and nonfood only in the external column; those cohorts are separated below. Brackets are 95% within-source-category image-bootstrap intervals (2,000 draws), conditional on the fitted model, policy and available category mix.

| Metric | Reserved official | Independent-source external |
|---|---:|---:|
'''
    for key,label in [('accuracy','Known accuracy'),('macro_f1_all10','Macro-F1 over ten classes'),('known_coverage','Known coverage'),('accepted_known_error','Accepted known error'),('unknown_acceptance','Unknown acceptance')]:text+=f"| {label} | {ci(official['image_intervals'][key])} | {ci(external['image_intervals'][key])} |\n"
    text+='\n| Fixed policy | Cohort | Known coverage | Accepted known error | Unknown acceptance | Known-vs-unknown AUROC |\n|---|---|---:|---:|---:|---:|\n'
    for name,r in [('Official',official),('External',external)]:
        for key,label in [('primary','Selected prototype'),('fixed_confidence_secondary','Prior fixed confidence')]:
            p=r[key];text+=f"| {label} | {name} | {pct(p['known_coverage'])} | {pct(p['accepted_known_error'])} | {pct(p['unknown_acceptance'])} | {p['ood_auroc']:.4f} |\n"
    text+='\nThe prototype policy reduces unfamiliar acceptance on the official cohort but accepts more erroneous known predictions than fixed confidence at similar coverage. On the small external cohort it accepts four unknowns versus three for confidence. Neither observation authorizes policy reselection. There is no universal dominance and no established external rejection improvement. Risk–coverage curves are descriptive diagnostics, not new threshold choices.\n\n'
    for name,r in [('Official',official),('External',external)]:
        w=r['wilson_reference'];text+=f"{name} counts: {w['known_coverage']['events']}/{w['known_coverage']['total']} known images accepted; {w['accepted_known_error']['events']}/{w['accepted_known_error']['total']} accepted known predictions wrong; {w['unknown_acceptance']['events']}/{w['unknown_acceptance']['total']} unknown images accepted.\n\n"
    text+='''## External acquisition, licensing and independence

The source is Wikimedia Commons, independently retrieved after freezing the model. Fixed recipe/object queries, newest-upload retrieval order, a minimum 256-pixel side, declared own-work provenance, a post-2023 capture date and a CC0/CC BY/CC BY-SA version whitelist govern acquisition. Date evidence is recorded as matching camera/page year or page-declared date only. Later validation rejects impossible/future dates and conflicting camera years; all retained cached metadata passed. The first search used an upload-date operator and produced inadequate coverage; a documented second retrieval removed that search operator while retaining the capture-date eligibility requirement, before any external inference. No selection used model confidence, errors or acceptance scores.

The second acquisition collected 199 candidate photographs/files. One AI-assisted reviewer inspected all 199 contact-sheet images and source descriptions before inference. The first 8 eligible known / 4 eligible other images per category were retained in retrieval order, replacing excluded search hits from the already acquired reserve. Wrong referents, composites, uncertain dishes and visually redundant scenes were excluded. All decisions and omissions remain logged. A manifest hash and label seal precede the external inference-start record. No post-outcome relabeling was performed.

The resulting cohort contains **98 photographs: 63 known foods, 20 unfamiliar foods and 15 nonfood images**. All ten known classes are represented, but imbalanced (3–8 images, with apple pie at 6). Available unfamiliar classes are croissant (1), donut (4), Greek salad (4), hot dog (3), ramen (4) and spaghetti carbonara (4). Sashimi and frozen yogurt had no suitable reviewed photograph in the bounded pool. Nonfood classes are bicycle (3), building (3), car (2), cat (1), dog (2), flower (4). These availability limitations prevent broad claims about unfamiliar cuisine diversity.

Byte, canonical RGB and dHash<=4 matching screened against the full Food-101 audit and previously retained external candidates. Manual review additionally rejected visibly redundant views; residual same-session dependence remains and is represented in photographer/date group identifiers. This is not an exhaustive semantic near-duplicate search. Post-2023 capture metadata supports temporal independence from the 2023 DINOv2 release, but third-party dates and own-work declarations are not cryptographic proof. The underlying pretraining corpus is not fully accessible for an exhaustive overlap audit. This evidence supports an independently sourced external cohort, not guaranteed universal pretraining disjointness.

Every retained file has an [attribution and license record](../research/results/phase3_v1/external_attribution.csv), source-page and original-image URL, declared original SHA1, downloaded-image SHA256, capture metadata, class mapping and blinded annotation. Files are locally retained thumbnails; changed source bytes cause reproduction to fail closed. Raw photos and contact sheets are not redistributed in Git. CC BY credit and CC BY-SA attribution/share-alike requirements continue to apply to later redistribution or adapted-image publication. The source photo license does not imply endorsement or grant all personality/trademark rights. The software license does not relicense the dataset. See [Commons licensing](https://commons.wikimedia.org/wiki/Commons:Licensing).

This is a small, search-convenience sample with source-supported, single-reviewer labels, not an expert-adjudicated benchmark. Recipe variants such as Danish apple desserts, regional curries and omelette platters broaden the mapping but introduce label ambiguity. Camera-supported and page-date-only subsets are reported separately; neither was selected after looking at outcomes.

## External unfamiliarity, co-occurrence and failure analysis

'''
    for kind in ('unfamiliar','nonfood'):
        p=external[kind+'_rejection'];w=binomial_for_kind(external,kind);text+=f"{kind.title()} acceptance is {w['events']}/{w['total']} = {ci(w)} (Wilson reference). Known-vs-{kind} score AUROC is {p['auroc_against_known']:.4f}.\n\n"
    text+='No accepted nonfood image among 15 is encouraging but does not imply zero nonfood risk. Visually similar unfamiliar foods remain harder than nonfood: three carbonara images are accepted as spaghetti bolognese, and one Greek salad as Caesar salad. Similar coarse appearance can mask recipe identity. Category-level denominators, accepted predicted classes and exact failure IDs are retained, including the following accepted unknowns and known errors:\n\n| Source image | Source class | Predicted class | Accepted? | Prototype score |\n|---|---|---|---|---:|\n'
    lookup={r['sample_id']:r for r in read(PUBLIC/'external_manifest.json')}
    for failure in external['failures']:
        row=lookup[failure['sample_id']];text+=f"| [{failure['sample_id']}]({row['provenance']['page_url']}) | {failure['source_class']} | {failure['predicted_class']} | {failure['accepted']} | {failure['score']:.4f} |\n"
    text+='\nBlinded flags identify food co-occurrence before inference. Descriptive subgroup results follow; they are confounded by recipe/category, photographer, presentation and image quality. They do not establish a causal effect of adding a side dish. Source-category unknowns with a visible known side food are explicitly separated; image-level rejection is not equivalent to detecting whether any known food is present.\n\n| Subgroup | n | Accuracy (Wilson 95%) | Acceptance (Wilson 95%) |\n|---|---:|---|---|\n'
    for r in extra['external']['subsets']:text+=f"| {r['subset']} | {r['n']} | {ci(r['accuracy']) if r['accuracy'] else 'not defined'} | {ci(r['acceptance'])} |\n"
    text+='''
## Calibration and uncertainty

Temperature and decision thresholds are unchanged from development. NLL and multiclass Brier assess known-class probabilities; ECE uses 15 equal-width confidence bins and is sample/bin dependent. No external recalibration is performed.

| Cohort | Temperature | NLL | Brier | ECE |
|---|---|---:|---:|---:|
'''
    for name,r in [('Official',official),('External',external)]:
        for key,label in [('calibration_raw','1.0'),('primary','Development-fitted')]:
            p=r[key];text+=f"| {name} | {label} | {p['nll']:.4f} | {p['brier']:.4f} | {p['ece']:.4f} |\n"
    text+='\nScaling substantially improves official calibration. External NLL and Brier point estimates improve only slightly, while ECE worsens; the development temperature does not guarantee calibration under shift. Supplementary JSON includes conditional 2,000-draw NLL/Brier/ECE intervals. These are descriptive percentile intervals, not unbiased ECE confidence guarantees or a paired significance test of recalibration.\n\nExternal photographer/capture-session group bootstrap intervals additionally account for repeated available groups:\n\n| Metric | Group-bootstrap 95% interval |\n|---|---|\n'
    for key,value in external['group_intervals'].items():text+=f'| {key} | {ci(value)} |\n'
    text+='''
Image intervals condition on the fixed model, threshold, existing classes and cohort composition; group intervals still condition on the available photographers/sessions. Neither includes model-selection uncertainty, pretraining uncertainty, a new seed, recipe-label uncertainty or unseen cuisine populations. Zero-event percentile intervals can collapse; Wilson references preserve nonzero uncertainty. Subgroups and stress results are exploratory with no multiplicity-adjusted confirmatory claims. Interval width alone cannot repair convenience sampling or historical test exposure.

## Paired degradation and lighting exploration

A protocol-seeded subset takes five images from each of the ten known and ten unfamiliar official categories (100 images). Conditions are clean, brightness x0.4/x1.6, warm channel multipliers [1.2, 1, 0.75], Gaussian blur radius 2, JPEG quality 20 and 56-pixel downsampling followed by restoration of image size. The exact source IDs and transformation implementation are retained. These are artificial perturbations of real photos, **not additional independently acquired observations** and not substitutes for the external evaluation. All 700 actual forward passes were executed with the frozen model. There is no fitting.

| Condition | Known accuracy | Known coverage | Unknown acceptance |
|---|---:|---:|---:|
'''
    with (PUBLIC/'stress_metrics.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):text+=f"| {row['condition']} | {pct(float(row['accuracy']))} | {pct(float(row['known_coverage']))} | {pct(float(row['unknown_acceptance']))} |\n"
    text+='''
Severe downsampling reduces known accuracy from 50/50 to 42/50 and coverage from 39/50 to 23/50. Mild brightness conditions preserve accuracy in this small subset; this does not establish real-world lighting invariance. Blur introduces one classification error and increases unknown acceptance from 1/50 to 3/50. The paired 2,000-draw category-stratified delta intervals are saved per condition. Clean accuracy at a ceiling, a single transformation severity and only five images per category limit sensitivity and generalization.

## Parameter-efficient adaptation and fine-tuning degradation

New LoRA and simplified after-block residual adapters use only Phase 2 train/selection images: 100 training and 100 selection, seed 42, eight epochs, batch 8, AdamW, LR 0.0003, weight decay 0.01, label smoothing 0.1 and cosine schedule. They start from the same official encoder and trained seed-42 head as the archived Phase 2 adaptation experiments. Last-two-block qkv LoRA has rank 4 / alpha 8; last-two-block adapters use a 384->16->384 GELU bottleneck. Encoder stochastic/statistical layers stay in eval mode; trainable PEFT parameters and the head still receive gradients. Initial outputs agree with the unmodified model and archived frozen baseline within numerical tolerance. Fresh optimizer, scheduler, generator/RNG state, selected and last weights, all losses, gradient norms and predictions are retained for interruption recovery. LoRA is [Hu et al.](https://arxiv.org/abs/2106.09685); the residual adapter is inspired by established adapters but does not replicate the full [Houlsby placement recipe](https://proceedings.mlr.press/v97/houlsby19a.html).

| Strategy | Trainable parameters (new PEFT + head) | Initial selection F1 | Final selection F1 | Best epoch selection F1 | Final raw NLL |
|---|---:|---:|---:|---:|---:|
'''
    with (PUBLIC/'exploratory_adaptation.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):text+=f"| {row['method']} | {row['trainable_parameters'] or 'see Phase 2'} | {float(row['initial_macro_f1']):.4f} | {float(row['final_macro_f1']):.4f} | {float(row['selected_macro_f1']):.4f} | {float(row['final_nll']):.4f} |\n"
    text+='''
LoRA preserves the 1.0 selection-F1 ceiling but does not improve on frozen-head training; its final raw NLL is slightly worse. The adapter degrades final F1 to 0.9704. Full fine-tuning degrades much more in the matched archived comparison. These are one-seed small-data development observations, not independent tests or evidence that LoRA wins a full-budget benchmark. Selection scores are optimistic because epochs are chosen on that set. No new PEFT calibration/rejection bank was fitted; no PEFT model was evaluated on confirmation data or promoted to deployment.

The earlier EfficientNet degradation investigation found a substantial BatchNorm running-statistics contribution in archived pilot conditions; restoring initial statistics recovered performance, whereas a naive train-only reset did not. DINOv2 readout refitting recovered only part of its archived degradation, consistent with representation change as well as head mismatch. These controlled interventions support specific mechanisms under their budgets, not a universal explanation. Phase 2 also retains frozen, partial, progressive, discriminative-LR and full-fine-tuning comparisons for all systems. The present PEFT extension does not supersede that evidence or resolve optimization at larger budgets.

## Application and reproducibility

The existing FastAPI inference service uses the same normalized DINOv2 features, learned head, temperature and prototype decision score. The original deployment metadata remains a historical development artifact. Separate completed official/external evaluation records are displayed by the application; status text now describes the frozen candidate without falsely saying test evaluation is pending. A localhost uvicorn subprocess validates actual real-photo uploads against saved logits, probabilities, image hashes, scores, cutoff and decisions, plus health/static/API docs, history, evaluation reports and invalid input handling. See the separately versioned `application_validation.json` for its executed outcome. This validates local deployment, not an internet-hosted production installation, clinician review or a live third-party nutrition database.

All models ran on the available CPU; no GPU or paid resource was provisioned. Full checkpoints and optimizer/RNG recovery states remain local with a SHA256 registry. The portable selected model uses the published learned head/geometry plus the pinned official DINOv2 encoder. Compact PEFT delta weights are separately exported. Predictions, numerical tables, figures in PNG/SVG/PDF, normalized logs with raw-log hashes, source snapshots and an artifact evidence manifest are committed. Raw external photos remain local with per-file links/licenses; the original Food-101 distribution must be acquired separately. See [reproduction instructions](../REPRODUCIBILITY.md) and the [Phase 3 implementation guide](../research/phase3/README.md).

## Contributions, limitations and next studies

The defensible contribution is an empirical research artifact: systematic pretrained-system comparison, hypothesis-driven degradation interventions, sample-efficiency experiments, fixed-policy evaluation with independent-source photos, explicit external failures and artifact-bound application deployment. The architectures, temperature scaling, prototype distance, energy, entropy, Mahalanobis, nearest-neighbor rejection, LoRA and adapters are established methods. This work does not claim a new architecture, original rejection algorithm or statistically established general-purpose superiority.

AI-assisted development supplied code, execution orchestration, debugging, image/metadata review, analysis prose and figures. The same AI-assisted reviewer produced external labels and failure descriptions; independent expert recipe adjudication and human authorship verification remain necessary before scholarly submission. Source licenses and model-card restrictions must accompany reuse. [DINOv2 model documentation](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) describes its pretrained setting; transfer results do not prove a model learned only from Food-101.

Important remaining limitations are ten known categories, historical official-test exposure, a small imbalanced external convenience cohort, only 20 unfamiliar-food and 15 nonfood images, missing external sashimi/frozen-yogurt classes, third-party metadata uncertainty, imperfect near-duplicate screening, source-label ambiguity and food co-occurrence, pretrained-data opacity, single-reviewer annotations and one-seed PEFT adaptation. The full-data, adequately optimized multi-seed end-to-end benchmark remains incomplete. Image-level food recognition does not estimate portions, ingredients, allergens or nutrient quantities and does not establish clinical safety.

The next preregistered study should acquire independently adjudicated multi-site photographs with larger category/session counts, define image-level versus object-level known-food semantics, and reserve a new untouched cohort. A separate development cohort could examine calibration under shift and PEFT schedules with several seeds and adequate training budgets. These proposed changes must not tune on the present official or external outcomes; the current frozen candidate remains preserved.

## Figures and evidence

The [figure directory](../research/results/phase3_v1/figures) contains confirmation operating points, raw/scaled reliability plots, selective trade-offs, external categories, known-class confusion matrices, paired degradation and exploratory adaptation trajectories. All values come from committed real-image predictions or actual optimization histories. Plot uncertainty is conditional as described above; figures do not imply independently repeated models or new categories. The [evidence directory](../research/results/phase3_v1) includes machine-readable provenance and numerical results.
'''
    Path('docs/Consolidated_Research_Report.md').write_text(text,encoding='utf-8',newline='\n')


def binomial_for_kind(report,kind):
    from research.phase2.analyze import binomial_interval
    rows=[r for r in report['per_category'] if r['kind']==kind];total=sum(r['n'] for r in rows);events=sum(round(r['n']*r['acceptance']) for r in rows)
    return binomial_interval(events,total)


if __name__=='__main__':run()
