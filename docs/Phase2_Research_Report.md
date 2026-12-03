# NutriVision: larger-data frozen representations and adaptation diagnostics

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

Partition | Images
--- | ---
train | 5993
valid | 750
calibration | 750
ood_dev | 3743

Selection contains 2,241 known/unfamiliar development images; the audit role contains 2,252. Known validation and unfamiliar development were stratified within category into those roles. Calibration is separate and known-only. The audit is additional inspected development evidence, **not an untouched confirmation**: some source development images/categories were already inspected in the pilot. Official test data remain reserved.

An Intel i7-8550U with 16 GB RAM and no CUDA GPU ran the experiments. One deterministic raw feature bank per architecture avoids repeated expensive image forwards. Unit vectors feed independently initialized linear heads (seeds 42/43/44), trained for 100 epochs with AdamW, LR .003, weight decay .01, label smoothing .1, batch 256 and cosine decay. Checkpoints use known selection macro-F1, earliest tie. Frozen encoders are tensor-identical to the official cached pretrained initialization. The fixed common crop/normalization compares pretrained systems rather than equalizing their pretraining datasets or native recipes.

Architecture is chosen by mean known selection macro-F1. Within it, scores need mean known selection coverage ≥.75 and accepted-known error ≤.10; lowest unfamiliar selection acceptance wins, with specified ties. The individual head is chosen by known selection F1. Thresholds use only 750 known calibration images at ≥80% empirical coverage, retaining ties. The selector freezes before audit interpretation. Geometry uses training images only. All secondary ablations are ineligible for primary reselection. See [prospective protocol](Phase2_Protocol.md) and the saved selection manifest.

## Larger-data architecture comparison

Three seeds mean three independent classifier optimizations on a shared fixed encoder and split. Their SD is not independent encoder-training uncertainty. Audit intervals resample the same images jointly across heads and architectures.

Pretrained system | Selection macro-F1, mean ± seed SD | Audit macro-F1 [image CI] | Audit difference vs Swin [image CI]
--- | --- | --- | ---
DINOv2 ViT-S/14 | 0.9667 ± 0.0015 | 0.9553 [0.9342, 0.9760] | 0.0343 [0.0081, 0.0604]
ConvNeXt-Tiny | 0.9333 ± 0.0017 | 0.9181 [0.8918, 0.9436] | -0.0029 [-0.0280, 0.0214]
Swin-Tiny | 0.9258 ± 0.0016 | 0.9210 [0.8947, 0.9448] | 0.0000 [0.0000, 0.0000]
EfficientNetV2-S | 0.9100 ± 0.0000 | 0.9104 [0.8817, 0.9353] | -0.0106 [-0.0344, 0.0130]

Frozen candidate: **DINOv2 ViT-S/14, seed 42, embedding_distance rejection**. This is a development candidate within the fixed-encoder scope; adaptation models are not eligible without a consistent rebuilt feature bank and detector evaluation.

![Architecture results](../research/results/phase2_v1/figures/architecture_quality.png)

![100-epoch head training](../research/results/phase2_v1/figures/head_training.png)

## Unfamiliar-food rejection and selective prediction

All six scores increase toward known food: calibrated maximum probability; calibrated normalized inverse entropy; raw-logit logsumexp (negative energy, fixed temperature 1); maximum cosine to training class prototypes; negative minimum PCA64 pooled Ledoit–Wolf Mahalanobis distance; and tenth-nearest training-vector cosine. PCA dimension and k were fixed before inspection. The Mahalanobis baseline omits original multi-layer fusion/input perturbation. Geometry is shared across heads: repeated geometry AUROCs are not independent replicates. Full per-architecture/seed/method results are in metrics.csv.

The detector table averages the three fixed heads in the selected architecture, retaining all heads together within each sampled image. These are not three independent geometry fits. Selected-individual-head event counts and reference intervals are shown separately below.

Score | Audit known coverage [CI] | Accepted-known error [CI] | Unfamiliar acceptance [CI] | AUROC, mean ± head SD
--- | --- | --- | --- | ---
confidence | 0.7860 [0.7465, 0.8246] | 0.0000 [0.0000, 0.0000] | 0.1214 [0.1084, 0.1343] | 0.8985 ± 0.0006
inverse_entropy | 0.7798 [0.7395, 0.8193] | 0.0000 [0.0000, 0.0000] | 0.1179 [0.1049, 0.1302] | 0.9021 ± 0.0004
energy | 0.7702 [0.7307, 0.8114] | 0.0000 [0.0000, 0.0000] | 0.1093 [0.0976, 0.1214] | 0.9097 ± 0.0009
embedding_distance | 0.7921 [0.7526, 0.8316] | 0.0100 [0.0000, 0.0229] | 0.0726 [0.0604, 0.0839] | 0.9240 ± 0.0000
mahalanobis | 0.8079 [0.7684, 0.8422] | 0.0098 [0.0000, 0.0221] | 0.0705 [0.0593, 0.0823] | 0.9330 ± 0.0000
nearest_neighbor | 0.7842 [0.7447, 0.8237] | 0.0067 [0.0000, 0.0171] | 0.0726 [0.0614, 0.0833] | 0.9202 ± 0.0000

The lowest audit point unfamiliar-acceptance rate belongs to mahalanobis, while the frozen selection chose embedding_distance. The policy remains frozen from selection data. This ordering reversal is a development observation; small point differences do not establish method dominance.

Selected-policy unfamiliar acceptance difference versus confidence: **-0.0488 [-0.0641, -0.0335]**, conditional paired image interval. This is a post-selection descriptive comparison, without multiplicity correction; it cannot establish a general detector improvement. Thresholds share a calibration target, not guaranteed equal audit coverage.

High unfamiliar-food acceptance can arise because these categories share visual food, plating and texture features with known foods; maximum softmax is a relative closed-set score and is not an unfamiliarity probability. Geometry can also overlap across categories. The observed score distributions, rank discrimination and category acceptance below distinguish representation overlap from merely an operating-threshold choice. These are interpretations of development evidence, not causal claims about all future foods. Food-101 category OOD is a narrow test of unfamiliarity and does not establish nonfood or deployment safety.

Unfamiliar category | Audit images | Acceptance, selected head/policy | Most frequent accepted known label (count)
--- | --- | --- | ---
beignets | 374 | 0.0053 | apple_pie (2)
caprese_salad | 375 | 0.1067 | caesar_salad (32)
churros | 375 | 0.1413 | french_fries (50)
dumplings | 374 | 0.0080 | caesar_salad (2)
falafel | 374 | 0.1016 | hamburger (24)

![Score overlap](../research/results/phase2_v1/figures/score_distributions.png)

![Selective prediction and rejection](../research/results/phase2_v1/figures/selective_rejection.png)

The failure register in analysis.json lists high-scoring known classification errors and accepted unfamiliar foods by original sample ID, source class, predicted class and score. Selection of these extreme examples is descriptive and biased toward failures; it supplies neither prevalence estimates nor causal explanations. Category acceptance for all ten known and five unfamiliar categories is retained.

The separate [visual case review](Phase2_Visual_Failure_Review.md) examines all three selected-head accepted known errors and a high-scoring unfamiliar example per category. Multiple foods, shared shape/texture and uncertain primary subjects are visible. A falafel-labeled photo contains fries, illustrating the distinction between source-category OOD and absence of known food. Labels and metrics remain unchanged; this purposive review does not estimate prevalence or identify causal model attention.

![Systematic failure confusion](../research/results/phase2_v1/figures/failure_confusion.png)

## Calibration and uncertainty

Temperature scaling is fit to known calibration logits only. ECE uses 15 equal-width bins in the numerical table; the descriptive reliability figure uses ten bins. Calibration can alter probability scale without repairing class errors or resolving feature overlap.

Architecture | Raw NLL → scaled NLL | Raw Brier → scaled Brier | Raw ECE → scaled ECE
--- | --- | --- | ---
Swin-Tiny | 0.3966 → 0.2778 | 0.1565 → 0.1172 | 0.1523 → 0.0288
ConvNeXt-Tiny | 0.3952 → 0.2670 | 0.1590 → 0.1214 | 0.1513 → 0.0223
EfficientNetV2-S | 0.4052 → 0.2990 | 0.1600 → 0.1297 | 0.1392 → 0.0470
DINOv2 ViT-S/14 | 0.2588 → 0.1283 | 0.0915 → 0.0618 | 0.1320 → 0.0202

![Reliability](../research/results/phase2_v1/figures/calibration.png)

All image intervals use 1,000 within-source-category paired bootstrap samples, percentile 95% endpoints. They condition on fitted models, the inspected development sample and policy. They exclude pretraining, architecture-selection and new-category uncertainty. Unrecognized capture groups can make image intervals too narrow; duplicates were screened heuristically and capture dependence remains unaudited. Shared heads stay together within each sampled image. These are descriptive intervals, not significance tests.

A separate calibration-image bootstrap resamples categories within known calibration, with temperature, fitted models and audit images fixed; it measures quantile-threshold uncertainty only:

Quantity | Estimate [conditional calibration-image CI]
--- | ---
threshold | 0.5936 [0.5818, 0.6078]
known_coverage | 0.7921 [0.7737, 0.8053]
accepted_known_error | 0.0100 [0.0067, 0.0100]
unknown_acceptance | 0.0726 [0.0588, 0.0823]

Zero observed errors can produce a degenerate [0,0] nonparametric bootstrap interval, which does **not** establish zero future risk. The selected individual head therefore also has [Wilson reference intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm), under a pooled-binomial approximation. These supplement the paired bootstrap; they do not account for capture groups, inspected selection, label noise or new categories:

Score | Accepted known errors / accepted known images | Known error Wilson 95% reference interval
--- | --- | ---
confidence | 0 / 296 | 0.0000 [0.0000, 0.0128]
inverse_entropy | 0 / 294 | 0.0000 [0.0000, 0.0129]
energy | 0 / 292 | 0.0000 [0.0000, 0.0130]
embedding_distance | 3 / 301 | 0.0100 [0.0034, 0.0289]
mahalanobis | 3 / 307 | 0.0098 [0.0033, 0.0283]
nearest_neighbor | 2 / 298 | 0.0067 [0.0018, 0.0241]

## Why the original full fine-tuning degraded

These interventions use the original 100-training/100-validation-image pilot checkpoints for all three seeds. Learned tensors are held fixed except the named head/backbone swaps; EfficientNet additionally restores old running statistics or recomputes statistics using the original training images. Raw NLL is computed stably without clipping, exposing severe overconfidence.

Architecture / intervention | Macro-F1, mean ± head SD | Raw NLL mean | Difference vs head stage [paired image CI]
--- | --- | --- | ---
EfficientNetV2-S / fine_backbone_old_head | 0.4264 ± 0.0190 | 2.0360 | -0.1675 [-0.2261, -0.1166]
EfficientNetV2-S / full_final | 0.4315 ± 0.0219 | 2.0325 | -0.1624 [-0.2215, -0.1093]
EfficientNetV2-S / full_recalibrate_bn_training_only | 0.2610 ± 0.0272 | 104.1191 | -0.3329 [-0.4021, -0.2759]
EfficientNetV2-S / full_restore_bn_statistics | 0.6100 ± 0.0969 | 1.8492 | 0.0161 [-0.0063, 0.0411]
EfficientNetV2-S / head_stage | 0.5939 ± 0.0813 | 1.8677 | 0.0000 [0.0000, 0.0000]
EfficientNetV2-S / old_backbone_fine_head | 0.5927 ± 0.0832 | 1.8647 | -0.0012 [-0.0099, 0.0072]
DINOv2 ViT-S/14 / fine_backbone_old_head | 0.4049 ± 0.1306 | 1.6570 | -0.2952 [-0.3523, -0.2426]
DINOv2 ViT-S/14 / full_final | 0.4060 ± 0.1314 | 1.6569 | -0.2941 [-0.3515, -0.2408]
DINOv2 ViT-S/14 / head_stage | 0.7001 ± 0.0527 | 1.0221 | 0.0000 [0.0000, 0.0000]
DINOv2 ViT-S/14 / old_backbone_fine_head | 0.7001 ± 0.0527 | 1.0094 | 0.0000 [0.0000, 0.0000]

EfficientNet's restored original BatchNorm statistics largely recover the loss while retaining fine-tuned weights. This supports normalization-statistic drift as an important mechanism in these specific checkpoints. DINOv2 has no corresponding BatchNorm intervention; restoring its old backbone while keeping the fine-tuned head recovers the head-stage score, while the changed backbone with the old head remains degraded. This places the fixed-model degradation on the backbone side rather than the head update. It does not prove which training hyperparameter caused it or predict large-data behavior.

**Negative result:** resetting EfficientNet BatchNorm and recomputing cumulative statistics from only 100 class-ordered training images is unstable and can produce catastrophic NLL. It is not a recommended repair. Small data, class ordering and minibatch statistics constrain this intervention; it should not be generalized to all normalization recalibration methods.

![Pilot interventions](../research/results/phase2_v1/figures/pilot_interventions.png)

## Linear accessibility after the backbone changes

The swap interventions alone cannot distinguish loss of task information from a changed feature basis that the classifier failed to track. A post-selection diagnostic refits fixed-lambda (.01) ridge readouts using unit features, training-only feature/one-hot centering and the original 100 training/100 inspected validation images. These are deterministic closed-form fits, not calibrated probability models. The frozen-encoder reference is shared; fine-tuned encoders come from the three archived pilot seeds. Normal equations, predictions and metrics are independently checked from the saved feature arrays. No probe is eligible for primary candidate reselection.

Architecture | Frozen ridge F1 (shared reference) | Fine-encoder ridge F1, mean ± encoder seed SD | Fine − frozen [paired image CI]
--- | --- | --- | ---
EfficientNetV2-S | 0.7486 | 0.6521 ± 0.0272 | -0.0965 [-0.1881, -0.0089]
DINOv2 ViT-S/14 | 0.8788 | 0.6741 ± 0.1369 | -0.2047 [-0.2764, -0.1402]

Readout recovery supports retained linear accessibility under this specific fitting rule, not complete preservation of every useful representation property. A remaining gap can depend on regularization and the 100-image training sample; failure does not establish destruction of all class information. These are additional post hoc development observations and cannot establish population-level causality. The shared frozen reference is not counted as three independent models.

## Controlled adaptation stress study

All strategies start from the same architecture-specific official encoder and the seed-42 head already trained on 5,993 images. Fresh optimizers adapt on 100 training images for eight epochs; 100 known selection images supply diagnostics. Main strategies hold encoder normalization statistics and stochastic layers in evaluation mode, allowing gradients through selected parameters. Frozen, partial, progressive, discriminative-rate and full learning differ only in unlocked parameter groups/rates under that shared recipe. EfficientNet additionally tests training BatchNorm statistics. Logs record exact module schedule, trainable parameter counts, group rates, gradients, loss, NLL and elapsed time.

These are one-seed, small adaptation interventions. They do not establish sufficiently trained full backbones or an architecture ranking. Final epoch is the fixed-budget comparison; selected epoch is separately reported and optimistic on this inspected sample. Best-epoch scores cover epochs 1–8; the initial model at epoch zero is shown separately. Paired image intervals do not cover training/model-selection uncertainty. No adaptation checkpoint replaces the primary frozen model.

Architecture | Strategy | Initial F1 | Final F1 | Best-epoch F1 | Final − initial [paired image CI] | Max trainable parameters
--- | --- | --- | --- | --- | --- | ---
Swin-Tiny | frozen | 0.9294 | 0.9198 | 0.9198 | -0.0095 [-0.0303, 0.0000] | 7690
Swin-Tiny | partial | 0.9294 | 0.9100 | 0.9304 | -0.0193 [-0.0680, 0.0272] | 14193082
Swin-Tiny | progressive | 0.9294 | 0.9100 | 0.9213 | -0.0193 [-0.0680, 0.0272] | 26034754
Swin-Tiny | discriminative | 0.9294 | 0.9100 | 0.9318 | -0.0193 [-0.0680, 0.0272] | 27527044
Swin-Tiny | full | 0.9294 | 0.9093 | 0.9301 | -0.0201 [-0.0684, 0.0240] | 27527044
ConvNeXt-Tiny | frozen | 0.9293 | 0.9202 | 0.9293 | -0.0091 [-0.0291, 0.0000] | 7690
ConvNeXt-Tiny | partial | 0.9293 | 0.9189 | 0.9492 | -0.0104 [-0.0488, 0.0198] | 14298634
ConvNeXt-Tiny | progressive | 0.9293 | 0.9194 | 0.9293 | -0.0099 [-0.0419, 0.0203] | 26297098
ConvNeXt-Tiny | discriminative | 0.9293 | 0.9201 | 0.9492 | -0.0092 [-0.0508, 0.0327] | 27827818
ConvNeXt-Tiny | full | 0.9293 | 0.9088 | 0.9302 | -0.0205 [-0.0613, 0.0163] | 27827818
EfficientNetV2-S | frozen | 0.9092 | 0.9092 | 0.9092 | 0.0000 [0.0000, 0.0000] | 12810
EfficientNetV2-S | partial | 0.9092 | 0.8378 | 0.8566 | -0.0714 [-0.1326, -0.0196] | 14904882
EfficientNetV2-S | progressive | 0.9092 | 0.8681 | 0.9092 | -0.0411 [-0.0928, -0.0005] | 18368722
EfficientNetV2-S | discriminative | 0.9092 | 0.8468 | 0.8664 | -0.0624 [-0.1240, -0.0110] | 20190298
EfficientNetV2-S | full | 0.9092 | 0.8594 | 0.8594 | -0.0499 [-0.1104, 0.0085] | 20190298
EfficientNetV2-S | full_train_bn | 0.9092 | 0.6045 | 0.7459 | -0.3047 [-0.4005, -0.2240] | 20190298
DINOv2 ViT-S/14 | frozen | 1.0000 | 1.0000 | 1.0000 | 0.0000 [0.0000, 0.0000] | 3850
DINOv2 ViT-S/14 | partial | 1.0000 | 0.9704 | 0.9704 | -0.0296 [-0.0688, 0.0000] | 3555082
DINOv2 ViT-S/14 | progressive | 1.0000 | 0.9602 | 1.0000 | -0.0398 [-0.0803, -0.0100] | 10656010
DINOv2 ViT-S/14 | discriminative | 1.0000 | 0.9508 | 0.9508 | -0.0492 [-0.0904, -0.0100] | 22060426
DINOv2 ViT-S/14 | full | 1.0000 | 0.8497 | 0.8627 | -0.1503 [-0.2217, -0.0826] | 22060426

![Adaptation trajectories](../research/results/phase2_v1/figures/adaptation_trajectories.png)

## Matched training-size ablation

The 100, 500 and 1,500-image subsets are nested and fixed across head seeds. Encoders, initialization seeds, normalization, optimizer, label smoothing, 100-epoch schedule and checkpoint criterion match the 5,993-image runs. Equal epochs imply unequal optimization steps and data exposures; these are learning curves under a fixed recipe, not compute-matched scaling laws. All secondary models were trained after the primary candidate was frozen and cannot replace it.

Architecture | Training images | Selection macro-F1, mean ± head SD | Audit macro-F1, mean ± head SD
--- | --- | --- | ---
Swin-Tiny | 100 | 0.8101 ± 0.0014 | 0.7861 ± 0.0031
Swin-Tiny | 500 | 0.8711 ± 0.0016 | 0.8510 ± 0.0192
Swin-Tiny | 1500 | 0.8904 ± 0.0017 | 0.8970 ± 0.0017
Swin-Tiny | 5993 | 0.9258 ± 0.0016 | 0.9210 ± 0.0026
ConvNeXt-Tiny | 100 | 0.8022 ± 0.0071 | 0.7939 ± 0.0052
ConvNeXt-Tiny | 500 | 0.8688 ± 0.0058 | 0.8664 ± 0.0017
ConvNeXt-Tiny | 1500 | 0.8973 ± 0.0000 | 0.8790 ± 0.0002
ConvNeXt-Tiny | 5993 | 0.9333 ± 0.0017 | 0.9181 ± 0.0001
EfficientNetV2-S | 100 | 0.7649 ± 0.0027 | 0.7478 ± 0.0077
EfficientNetV2-S | 500 | 0.8401 ± 0.0031 | 0.8565 ± 0.0015
EfficientNetV2-S | 1500 | 0.8653 ± 0.0014 | 0.8807 ± 0.0062
EfficientNetV2-S | 5993 | 0.9100 ± 0.0000 | 0.9104 ± 0.0027
DINOv2 ViT-S/14 | 100 | 0.9308 ± 0.0017 | 0.9084 ± 0.0045
DINOv2 ViT-S/14 | 500 | 0.9401 ± 0.0027 | 0.9238 ± 0.0014
DINOv2 ViT-S/14 | 1500 | 0.9495 ± 0.0016 | 0.9354 ± 0.0014
DINOv2 ViT-S/14 | 5993 | 0.9667 ± 0.0015 | 0.9553 ± 0.0000

![Matched training-size ablation](../research/results/phase2_v1/figures/data_learning_curves.png)

## Application, evidence and reproducibility

The schema-2 FastAPI adapter binds the selected classifier, encoder lineage, geometry bank, preprocessing, temperature and arbitrary-score cutoff with hashes. Its `acceptance_score`, `acceptance_threshold` and `acceptance_method` are authoritative for the decision; the legacy probability `threshold` remains available for compatibility. The browser displays the actual score and development stage. Geometry changes require re-extraction/recalibration, and tampered models/banks fail closed at load. No Grad-CAM is claimed.

Real-image verification compares saved probabilities and all six scores on four development-audit photos (24 direct score checks), exercises four selected-policy HTTP predictions and history persistence, and checks model/geometry tampering. This is a pipeline contract check, not a performance estimate. Separate verification confirms all frozen encoder tensors equal official pretrained initialization, training-only reference banks, saved head-logit parity and official training-source IDs. Software fixtures are explicitly separate from real experimental evidence.

Compact logits/scores, labels, IDs/hashes, per-epoch logs, numerical tables, PDF/SVG/PNG figures, calibration settings, frozen selection and verification logs are versioned in `research/results/phase2_v1`. Large feature banks, all selected weights, intervention weights and optimizer/RNG recovery states remain local and ignored; `local_artifacts.json` records their hashes and sizes. They need separate backup and are **not publicly downloadable simply because their hashes are committed**. Reanalysis requires only NumPy; image training requires benchmark dependencies and the verified dataset/pretrained cache. [Runbook](../REPRODUCIBILITY.md) contains exact commands.

The portable `candidate` bundle additionally ships the selected learned head arrays and training-derived rejection bank. `python -m research.phase2.reconstruct --output runs/published_candidate` combines these with the separately downloaded official encoder, requiring neither Food-101 images nor optimization. Encoder identity, head tensors and real-development-photo prediction parity are verified. A new serialization can change file/policy hashes; reconstruction records its own hashes and source lineage while preserving the mathematical model and decision policy.

## Limitations and next decisive experiment

The CPU feature study is substantial real training but keeps encoders frozen. The adaptation study is underpowered and does not satisfy a full-budget, multi-seed fine-tuning benchmark. Three classifier seeds share an encoder and split; unknown categories number only five; inspected development results and model selection are optimistic; pretraining leakage is unaudited. Common crops do not equalize pretraining advantages. Threshold bootstrap fixes temperature and model selection. No medical/nutrition-quantity performance or robust deployment guarantee follows.

Next, obtain approved GPU access, run versioned multi-seed adaptation with substantially more images/epochs and matched augmentation/normalization policies, and rebuild detector banks for every changed encoder. Freeze the complete individual model and policy using development data, then conduct one official test evaluation on reserved known images and unfamiliar categories. Any later revision requires new independent confirmation. No GPU purchase or final-test use was performed here.

Primary method references: [EfficientNetV2](https://proceedings.mlr.press/v139/tan21a.html), [ConvNeXt](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html), [Swin](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html), [DINOv2](https://arxiv.org/abs/2304.07193), [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html), [energy OOD](https://arxiv.org/abs/2010.03759), [Mahalanobis OOD](https://arxiv.org/abs/1807.03888), [nearest-neighbor OOD](https://proceedings.mlr.press/v162/sun22d.html). These references establish methods, not the project's numerical results.
