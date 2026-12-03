"""Write the completed development report from verified numerical evidence."""
import csv
from pathlib import Path
import numpy as np
from research.phase2.analyze import ARCHITECTURES, METHODS, SEEDS, load
from research.phase2.figures import LABELS


def generate(root=Path('research/results/phase2_v1')):
    root=Path(root);selection=load(root/'selection.json');analysis=load(root/'analysis.json');protocol=load(root/'protocol.json')
    with (root/'metrics.csv').open() as stream:metrics=list(csv.DictReader(stream))
    with (root/'calibration.csv').open() as stream:calibration=list(csv.DictReader(stream))
    def mean_sd(values,precision=4):return f'{np.mean(values):.{precision}f} ± {np.std(values,ddof=1):.{precision}f}'
    def ci(value,precision=4):return f"{value['estimate']:.{precision}f} [{value['lower_95']:.{precision}f}, {value['upper_95']:.{precision}f}]"
    def top_prediction(row):
        counts=row['accepted_predicted_class_counts'];label=max(counts,key=counts.get)
        return f'{label} ({counts[label]})' if counts[label] else 'none accepted'
    def table(headers,rows):return '\n'+' | '.join(headers)+'\n'+' | '.join(['---']*len(headers))+'\n'+'\n'.join(' | '.join(map(str,row)) for row in rows)+'\n'
    def values(arch,method,role,key):return [float(r[key]) for r in metrics if r['architecture']==arch and r['method']==method and r['role']==role]
    counts={part:sum(r['partition']==part for r in protocol['records']) for part in ('train','valid','calibration','ood_dev')}
    roles={role:sum(r.get('development_role')==role for r in protocol['records']) for role in ('select','audit')}
    text='''# NutriVision: larger-data frozen representations and adaptation diagnostics

This is an executed **development study**, not the final benchmark. It extends the preserved CPU pilot using actual Food-101 images and fresh head optimization. No final-test image was inferred on, no full 101-class benchmark was completed, and no paid computing resource was used. The application serves a development candidate with explicit stage metadata; final model selection and independent final evaluation remain pending.

## Research questions and status

1. Does the pilot fine-tuning collapse follow backbone changes, classifier changes, or normalization statistics? Parameter interventions identify fixed-checkpoint mechanisms, with substantial architecture differences.
2. How well do four official pretrained representations transfer when substantially more known training data is available? Independent 100-epoch linear probes test this efficiently on CPU.
3. Do geometry-based unfamiliar-food scores improve on confidence at the same *calibration* coverage target? Six fixed methods are compared; actual development coverage may differ.
4. Do partial/progressive unfreezing and discriminative rates stabilize adaptation? A bounded, one-seed stress study tests these choices without pretending that its budget establishes full fine-tuning convergence.
5. Does additional data help under a fixed representation and training recipe? A separate nested training-size ablation controls the recipe and epoch count.

Architectures, temperature scaling, uncertainty scores, PCA, pooled shrinkage Mahalanobis distance, nearest-neighbor scoring, unfreezing and bootstrap methods are established. The project's contribution is comparative evidence, negative results and traceable research engineering. No new detector or architecture is claimed. Codex assisted implementation, orchestration, analysis and writing; applicant review and an accurate account of personal contributions are required.

## Data, compute and selection safeguards

The official archive and historical 101,000-image decode/fingerprint audit remain unchanged. Metadata hashes and each extracted image's bytes were checked. Development uses only official training-source images. Exact, pixel and perceptual-hash screening follows the original protocol, using reserved test fingerprints without new test decoding. Pretraining overlap is not audited. The task uses ten known categories and five unfamiliar development categories; it is not 101-class classification.

The original benchmark protocol records historical inspection of subsets of the official test split. This study performs no new test inference or fitting, but cannot make that split newly untouched. Missing historical image-level artifacts prevent a complete overlap audit against prior work. A new external confirmation set is needed for a strong independent-evaluation claim.

The official training source deliberately retains label noise, as documented by the [dataset authors](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/). Consequently, this study's training-source validation/calibration/audit labels are not an independently adjudicated clean reference. Source-category OOD also does not guarantee that no known food appears elsewhere in a multi-food photo. Metrics retain the published labels; visual review must not silently relabel failures or refit policy.
'''
    text+=table(['Partition','Images'],[[k,v] for k,v in counts.items()])
    text+=f'\nSelection contains {roles["select"]:,} known/unfamiliar development images; the audit role contains {roles["audit"]:,}. Known validation and unfamiliar development were stratified within category into those roles. Calibration is separate and known-only. The audit is additional inspected development evidence, **not an untouched confirmation**: some source development images/categories were already inspected in the pilot. Official test data remain reserved.\n'
    text+='''
An Intel i7-8550U with 16 GB RAM and no CUDA GPU ran the experiments. One deterministic raw feature bank per architecture avoids repeated expensive image forwards. Unit vectors feed independently initialized linear heads (seeds 42/43/44), trained for 100 epochs with AdamW, LR .003, weight decay .01, label smoothing .1, batch 256 and cosine decay. Checkpoints use known selection macro-F1, earliest tie. Frozen encoders are tensor-identical to the official cached pretrained initialization. The fixed common crop/normalization compares pretrained systems rather than equalizing their pretraining datasets or native recipes.

Architecture is chosen by mean known selection macro-F1. Within it, scores need mean known selection coverage ≥.75 and accepted-known error ≤.10; lowest unfamiliar selection acceptance wins, with specified ties. The individual head is chosen by known selection F1. Thresholds use only 750 known calibration images at ≥80% empirical coverage, retaining ties. The selector freezes before audit interpretation. Geometry uses training images only. All secondary ablations are ineligible for primary reselection. See [prospective protocol](Phase2_Protocol.md) and the saved selection manifest.

## Larger-data architecture comparison

Three seeds mean three independent classifier optimizations on a shared fixed encoder and split. Their SD is not independent encoder-training uncertainty. Audit intervals resample the same images jointly across heads and architectures.
'''
    comparisons={r['architecture']:r for r in analysis['architecture_comparisons']}
    text+=table(['Pretrained system','Selection macro-F1, mean ± seed SD','Audit macro-F1 [image CI]','Audit difference vs Swin [image CI]'],[
        [LABELS[a],mean_sd(values(a,'confidence','select','macro_f1')),ci(comparisons[a]['audit_macro_f1']),ci(comparisons[a]['difference_vs_swin'])] for a in selection['architecture_ranking']])
    text+=f'\nFrozen candidate: **{LABELS[selection["architecture"]]}, seed {selection["seed"]}, {selection["method"]} rejection**. This is a development candidate within the fixed-encoder scope; adaptation models are not eligible without a consistent rebuilt feature bank and detector evaluation.\n'
    text+='\n![Architecture results](../research/results/phase2_v1/figures/architecture_quality.png)\n\n![100-epoch head training](../research/results/phase2_v1/figures/head_training.png)\n'
    text+='''
## Unfamiliar-food rejection and selective prediction

All six scores increase toward known food: calibrated maximum probability; calibrated normalized inverse entropy; raw-logit logsumexp (negative energy, fixed temperature 1); maximum cosine to training class prototypes; negative minimum PCA64 pooled Ledoit–Wolf Mahalanobis distance; and tenth-nearest training-vector cosine. PCA dimension and k were fixed before inspection. The Mahalanobis baseline omits original multi-layer fusion/input perturbation. Geometry is shared across heads: repeated geometry AUROCs are not independent replicates. Full per-architecture/seed/method results are in metrics.csv.
'''
    arch=selection['architecture'];policies={r['method']:r for r in analysis['policy_comparisons']}
    text+='\nThe detector table averages the three fixed heads in the selected architecture, retaining all heads together within each sampled image. These are not three independent geometry fits. Selected-individual-head event counts and reference intervals are shown separately below.\n'
    text+=table(['Score','Audit known coverage [CI]','Accepted-known error [CI]','Unfamiliar acceptance [CI]','AUROC, mean ± head SD'],[
        [m,ci(policies[m]['known_coverage']),ci(policies[m]['accepted_known_error']),ci(policies[m]['unknown_acceptance']),mean_sd(values(arch,m,'audit','ood_auroc'))] for m in METHODS])
    selected=policies[selection['method']]
    audit_lowest=min(METHODS,key=lambda m:policies[m]['unknown_acceptance']['estimate'])
    if audit_lowest!=selection['method']:
        text+=f'\nThe lowest audit point unfamiliar-acceptance rate belongs to {audit_lowest}, while the frozen selection chose {selection["method"]}. The policy remains frozen from selection data. This ordering reversal is a development observation; small point differences do not establish method dominance.\n'
    text+=f'\nSelected-policy unfamiliar acceptance difference versus confidence: **{ci(selected["unknown_acceptance_difference_vs_confidence"])}**, conditional paired image interval. This is a post-selection descriptive comparison, without multiplicity correction; it cannot establish a general detector improvement. Thresholds share a calibration target, not guaranteed equal audit coverage.\n'
    text+='''
High unfamiliar-food acceptance can arise because these categories share visual food, plating and texture features with known foods; maximum softmax is a relative closed-set score and is not an unfamiliarity probability. Geometry can also overlap across categories. The observed score distributions, rank discrimination and category acceptance below distinguish representation overlap from merely an operating-threshold choice. These are interpretations of development evidence, not causal claims about all future foods. Food-101 category OOD is a narrow test of unfamiliarity and does not establish nonfood or deployment safety.
'''
    text+=table(['Unfamiliar category','Audit images','Acceptance, selected head/policy','Most frequent accepted known label (count)'],[[r['category'],r['n'],f"{r['acceptance']:.4f}",top_prediction(r)] for r in analysis['category_results'] if not r['known']])
    text+='\n![Score overlap](../research/results/phase2_v1/figures/score_distributions.png)\n\n![Selective prediction and rejection](../research/results/phase2_v1/figures/selective_rejection.png)\n'
    text+='''
The failure register in analysis.json lists high-scoring known classification errors and accepted unfamiliar foods by original sample ID, source class, predicted class and score. Selection of these extreme examples is descriptive and biased toward failures; it supplies neither prevalence estimates nor causal explanations. Category acceptance for all ten known and five unfamiliar categories is retained.

The separate [visual case review](Phase2_Visual_Failure_Review.md) examines all three selected-head accepted known errors and a high-scoring unfamiliar example per category. Multiple foods, shared shape/texture and uncertain primary subjects are visible. A falafel-labeled photo contains fries, illustrating the distinction between source-category OOD and absence of known food. Labels and metrics remain unchanged; this purposive review does not estimate prevalence or identify causal model attention.

![Systematic failure confusion](../research/results/phase2_v1/figures/failure_confusion.png)

## Calibration and uncertainty

Temperature scaling is fit to known calibration logits only. ECE uses 15 equal-width bins in the numerical table; the descriptive reliability figure uses ten bins. Calibration can alter probability scale without repairing class errors or resolving feature overlap.
'''
    text+=table(['Architecture','Raw NLL → scaled NLL','Raw Brier → scaled Brier','Raw ECE → scaled ECE'],[[LABELS[a],*[
        f'{np.mean([float(r[k]) for r in calibration if r["architecture"]==a and r["condition"]=="raw"]):.4f} → {np.mean([float(r[k]) for r in calibration if r["architecture"]==a and r["condition"]=="temperature_scaled"]):.4f}' for k in ('nll','brier','ece')]] for a in ARCHITECTURES])
    text+='\n![Reliability](../research/results/phase2_v1/figures/calibration.png)\n'
    text+='\nAll image intervals use 1,000 within-source-category paired bootstrap samples, percentile 95% endpoints. They condition on fitted models, the inspected development sample and policy. They exclude pretraining, architecture-selection and new-category uncertainty. Unrecognized capture groups can make image intervals too narrow; duplicates were screened heuristically and capture dependence remains unaudited. Shared heads stay together within each sampled image. These are descriptive intervals, not significance tests.\n'
    text+='\nA separate calibration-image bootstrap resamples categories within known calibration, with temperature, fitted models and audit images fixed; it measures quantile-threshold uncertainty only:\n'
    text+=table(['Quantity','Estimate [conditional calibration-image CI]'],[[k,ci(v)] for k,v in analysis['threshold_uncertainty'].items()])
    text+='\nZero observed errors can produce a degenerate [0,0] nonparametric bootstrap interval, which does **not** establish zero future risk. The selected individual head therefore also has [Wilson reference intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm), under a pooled-binomial approximation. These supplement the paired bootstrap; they do not account for capture groups, inspected selection, label noise or new categories:\n'
    text+=table(['Score','Accepted known errors / accepted known images','Known error Wilson 95% reference interval'],[
        [m,f"{analysis['single_head_binomial_intervals'][m]['accepted_known_error']['events']} / {analysis['single_head_binomial_intervals'][m]['accepted_known_error']['total']}",ci(analysis['single_head_binomial_intervals'][m]['accepted_known_error'])] for m in METHODS])
    text+='''
## Why the original full fine-tuning degraded

These interventions use the original 100-training/100-validation-image pilot checkpoints for all three seeds. Learned tensors are held fixed except the named head/backbone swaps; EfficientNet additionally restores old running statistics or recomputes statistics using the original training images. Raw NLL is computed stably without clipping, exposing severe overconfidence.
'''
    interventions=load(root/'pilot_interventions.json')['results']
    text+=table(['Architecture / intervention','Macro-F1, mean ± head SD','Raw NLL mean','Difference vs head stage [paired image CI]'],[[LABELS[r['architecture']]+' / '+r['intervention'],f"{r['macro_f1_mean']:.4f} ± {r['head_seed_sd']:.4f}",f"{r['nll_mean']:.4f}",ci(r['difference_vs_head'])] for r in interventions])
    text+='''
EfficientNet's restored original BatchNorm statistics largely recover the loss while retaining fine-tuned weights. This supports normalization-statistic drift as an important mechanism in these specific checkpoints. DINOv2 has no corresponding BatchNorm intervention; restoring its old backbone while keeping the fine-tuned head recovers the head-stage score, while the changed backbone with the old head remains degraded. This places the fixed-model degradation on the backbone side rather than the head update. It does not prove which training hyperparameter caused it or predict large-data behavior.

**Negative result:** resetting EfficientNet BatchNorm and recomputing cumulative statistics from only 100 class-ordered training images is unstable and can produce catastrophic NLL. It is not a recommended repair. Small data, class ordering and minibatch statistics constrain this intervention; it should not be generalized to all normalization recalibration methods.

![Pilot interventions](../research/results/phase2_v1/figures/pilot_interventions.png)

## Linear accessibility after the backbone changes

The swap interventions alone cannot distinguish loss of task information from a changed feature basis that the classifier failed to track. A post-selection diagnostic refits fixed-lambda (.01) ridge readouts using unit features, training-only feature/one-hot centering and the original 100 training/100 inspected validation images. These are deterministic closed-form fits, not calibrated probability models. The frozen-encoder reference is shared; fine-tuned encoders come from the three archived pilot seeds. Normal equations, predictions and metrics are independently checked from the saved feature arrays. No probe is eligible for primary candidate reselection.
'''
    readouts=load(root/'readout_analysis.json')['results']
    text+=table(['Architecture','Frozen ridge F1 (shared reference)','Fine-encoder ridge F1, mean ± encoder seed SD','Fine − frozen [paired image CI]'],[
        [LABELS[r['architecture']],f"{r['frozen_ridge_macro_f1']:.4f}",f"{r['fine_ridge_macro_f1_mean']:.4f} ± {r['fine_encoder_seed_sd']:.4f}",ci(r['difference'])] for r in readouts])
    text+='''
Readout recovery supports retained linear accessibility under this specific fitting rule, not complete preservation of every useful representation property. A remaining gap can depend on regularization and the 100-image training sample; failure does not establish destruction of all class information. These are additional post hoc development observations and cannot establish population-level causality. The shared frozen reference is not counted as three independent models.

## Controlled adaptation stress study

All strategies start from the same architecture-specific official encoder and the seed-42 head already trained on 5,993 images. Fresh optimizers adapt on 100 training images for eight epochs; 100 known selection images supply diagnostics. Main strategies hold encoder normalization statistics and stochastic layers in evaluation mode, allowing gradients through selected parameters. Frozen, partial, progressive, discriminative-rate and full learning differ only in unlocked parameter groups/rates under that shared recipe. EfficientNet additionally tests training BatchNorm statistics. Logs record exact module schedule, trainable parameter counts, group rates, gradients, loss, NLL and elapsed time.

These are one-seed, small adaptation interventions. They do not establish sufficiently trained full backbones or an architecture ranking. Final epoch is the fixed-budget comparison; selected epoch is separately reported and optimistic on this inspected sample. Best-epoch scores cover epochs 1–8; the initial model at epoch zero is shown separately. Paired image intervals do not cover training/model-selection uncertainty. No adaptation checkpoint replaces the primary frozen model.
'''
    adapt=[];adapt_intervals={(r['architecture'],r['strategy']):r for r in load(root/'adaptation_analysis.json')['results']}
    for a in ARCHITECTURES:
        for r in load(root/'adaptation'/f'{a}_summary.json'):
            adapt.append([LABELS[a],r['strategy'],f"{r['initial']['macro_f1']:.4f}",f"{r['final']['macro_f1']:.4f}",f"{r['selected_macro_f1']:.4f}",ci(adapt_intervals[(a,r['strategy'])]['difference_vs_initial']),max(h['trainable_parameters'] for h in r['history'])])
    text+=table(['Architecture','Strategy','Initial F1','Final F1','Best-epoch F1','Final − initial [paired image CI]','Max trainable parameters'],adapt)
    text+='\n![Adaptation trajectories](../research/results/phase2_v1/figures/adaptation_trajectories.png)\n'
    text+='''
## Matched training-size ablation

The 100, 500 and 1,500-image subsets are nested and fixed across head seeds. Encoders, initialization seeds, normalization, optimizer, label smoothing, 100-epoch schedule and checkpoint criterion match the 5,993-image runs. Equal epochs imply unequal optimization steps and data exposures; these are learning curves under a fixed recipe, not compute-matched scaling laws. All secondary models were trained after the primary candidate was frozen and cannot replace it.
'''
    ablations=load(root/'data_ablation/summary.json');rows=[]
    for a in ARCHITECTURES:
        for n in (100,500,1500,5993):
            reports=[r for r in ablations if r['architecture']==a and r['training_images']==n] if n!=5993 else load(root/a/'heads_summary.json')
            rows.append([LABELS[a],n,mean_sd([r['results']['confidence']['select']['macro_f1'] if n==5993 else r['results']['select']['macro_f1'] for r in reports]),mean_sd([r['results']['confidence']['audit']['macro_f1'] if n==5993 else r['results']['audit']['macro_f1'] for r in reports])])
    text+=table(['Architecture','Training images','Selection macro-F1, mean ± head SD','Audit macro-F1, mean ± head SD'],rows)
    text+='\n![Matched training-size ablation](../research/results/phase2_v1/figures/data_learning_curves.png)\n'
    text+='''
## Application, evidence and reproducibility

The schema-2 FastAPI adapter binds the selected classifier, encoder lineage, geometry bank, preprocessing, temperature and arbitrary-score cutoff with hashes. Its `acceptance_score`, `acceptance_threshold` and `acceptance_method` are authoritative for the decision; the legacy probability `threshold` remains available for compatibility. The browser displays the actual score and development stage. Geometry changes require re-extraction/recalibration, and tampered models/banks fail closed at load. No Grad-CAM is claimed.

Real-image verification compares saved probabilities and all six scores on four development-audit photos (24 direct score checks), exercises four selected-policy HTTP predictions and history persistence, and checks model/geometry tampering. This is a pipeline contract check, not a performance estimate. Separate verification confirms all frozen encoder tensors equal official pretrained initialization, training-only reference banks, saved head-logit parity and official training-source IDs. Software fixtures are explicitly separate from real experimental evidence.

Compact logits/scores, labels, IDs/hashes, per-epoch logs, numerical tables, PDF/SVG/PNG figures, calibration settings, frozen selection and verification logs are versioned in `research/results/phase2_v1`. Large feature banks, all selected weights, intervention weights and optimizer/RNG recovery states remain local and ignored; `local_artifacts.json` records their hashes and sizes. They need separate backup and are **not publicly downloadable simply because their hashes are committed**. Reanalysis requires only NumPy; image training requires benchmark dependencies and the verified dataset/pretrained cache. [Runbook](../REPRODUCIBILITY.md) contains exact commands.

The portable `candidate` bundle additionally ships the selected learned head arrays and training-derived rejection bank. `python -m research.phase2.reconstruct --output runs/published_candidate` combines these with the separately downloaded official encoder, requiring neither Food-101 images nor optimization. Encoder identity, head tensors and real-development-photo prediction parity are verified. A new serialization can change file/policy hashes; reconstruction records its own hashes and source lineage while preserving the mathematical model and decision policy.

## Limitations and next decisive experiment

The CPU feature study is substantial real training but keeps encoders frozen. The adaptation study is underpowered and does not satisfy a full-budget, multi-seed fine-tuning benchmark. Three classifier seeds share an encoder and split; unknown categories number only five; inspected development results and model selection are optimistic; pretraining leakage is unaudited. Common crops do not equalize pretraining advantages. Threshold bootstrap fixes temperature and model selection. No medical/nutrition-quantity performance or robust deployment guarantee follows.

Next, obtain approved GPU access, run versioned multi-seed adaptation with substantially more images/epochs and matched augmentation/normalization policies, and rebuild detector banks for every changed encoder. Freeze the complete individual model and policy using development data, then conduct one official test evaluation on reserved known images and unfamiliar categories. Any later revision requires new independent confirmation. No GPU purchase or final-test use was performed here.

Primary method references: [EfficientNetV2](https://proceedings.mlr.press/v139/tan21a.html), [ConvNeXt](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html), [Swin](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html), [DINOv2](https://arxiv.org/abs/2304.07193), [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html), [energy OOD](https://arxiv.org/abs/2010.03759), [Mahalanobis OOD](https://arxiv.org/abs/1807.03888), [nearest-neighbor OOD](https://proceedings.mlr.press/v162/sun22d.html). These references establish methods, not the project's numerical results.
'''
    destination=Path('docs/Phase2_Research_Report.md');destination.write_text(text,encoding='utf-8');print('Wrote',destination,flush=True)


if __name__=='__main__':generate()
