# Larger frozen-feature and transfer-adaptation development study

The original CPU pilots remain preliminary and immutable. This second study is also development research, not the final full-fine-tuning benchmark. No final test inference is authorized by its runners. All approaches are established methods or explicitly simplified baselines; no detector or architectural novelty is claimed. AI assists implementation and interpretation.

## Data and efficient computation

Use the full ten-known-class training partition from the official archive, with the original split seed and category groups. Reuse the verified 101,000-image fingerprint audit, verify official metadata hashes, and apply the same exact/pixel/dHash exclusion priority before extraction. Each extracted image is rehashed against that audit. Actual counts are saved in `runs/phase2_v1/protocol.json`; nominal known training size is 6,000 rather than the pilot's 100. Official test IDs are reserved but test pixels are not decoded or passed to models by these runners.

Extract deterministic pretrained representations once per image: Swin-Tiny and ConvNeXt-Tiny first, EfficientNetV2-S and DINOv2 comparison baselines next. Use identical EXIF/RGB/resize256/center224/ImageNet preprocessing, preserving the existing pinned DINO source and official weight provenance. Cache raw vectors as float32, with batch-level flush/recovery and complete-file hashes. This common recipe compares pretrained systems and does not equalize their pretraining data or native resolution recipes.

Normalize vectors to unit length and train independent ten-way linear classifiers for seeds 42, 43, 44: 100 epochs, AdamW, LR .003, weight decay .01, label smoothing .1, batch 256, cosine schedule. Checkpoint by known selection macro-F1, earliest tie. No encoder optimization or image augmentation occurs in cached linear-probe training. Every epoch and optimizer/generator state is saved. Three heads share one pretrained encoder and image split; their variation is head optimization uncertainty, not independent encoder training.

Split known validation and unfamiliar development images within category into selection and audit roles using seed 20261204. Calibration remains separate and known-only. The audit role is an additional development check: some source development images/categories were inspected in the prior pilot, so it is not an untouched external confirmation. Reserve final official test evaluation until a complete candidate and policy have been frozen.

The original benchmark protocol also records historical inspection of subsets of the official test split. This phase preserves it from new inference and fitting; it does not establish that the split is newly untouched. Missing historical image-level evidence limits exact overlap auditing. A newly collected external confirmation set is required for the strongest independent-evaluation claim.

The [dataset authors](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) note that training labels retain noise. Development/calibration drawn from that source inherits this limitation. Source-category unfamiliarity does not establish absence of known foods elsewhere in the photo. Keep original labels for the numerical evaluation; visual case review is descriptive and must not silently relabel errors or refit policies. Record known confusion and accepted-unfamiliar destination labels systematically.

## Six rejection baselines

All scores increase toward familiarity, and every threshold targets at least 80% empirical known calibration coverage, preserving ties. Temperature is fit only to known calibration logits.

1. Calibrated maximum softmax confidence.
2. Normalized inverse entropy of calibrated probabilities.
3. Negative energy, `logsumexp(raw_logits)`, fixed energy temperature 1.
4. Embedding distance: maximum cosine similarity to training-only normalized class means.
5. Mahalanobis: training-only PCA64 on unit vectors, class means and a pooled residual covariance with Ledoit–Wolf shrinkage; score is negative minimum squared Mahalanobis distance.
6. Nearest neighbor: cosine similarity to the tenth nearest training-only unit vector, equivalent in ranking to negative unit-vector Euclidean distance.

PCA dimension and neighbor k are fixed before results, not optimized on unfamiliar labels. These are single-layer baselines; the Mahalanobis implementation omits the original multi-layer fusion and input perturbation. Geometry is fit once per frozen encoder, so its rejection scores and AUROCs repeat across the three head seeds. Do not count those as independent detector replicates.

Select architecture by mean known selection macro-F1 across heads, lexical ties. Within that architecture, eligible decision scores must achieve mean selection known coverage >=.75 and accepted-known error <=.10. Select the eligible score with lowest mean unfamiliar selection acceptance, then lower accepted-known error, then lexical tie. Select the individual head by known selection macro-F1, smaller seed ties. If no score satisfies the constraints, record failure and do not claim a qualifying policy. The selector must read selection fields only and freeze its result before the audit interpretation. No test thresholds, architecture choices or policy fitting.

## Investigating fine-tuning degradation

First perform parameter interventions on the original EfficientNet/DINO pilot checkpoints for all three seeds: head-stage model, final fine-tuned model, old-head/fine-backbone and fine-head/old-backbone hybrids. For EfficientNet additionally restore original BatchNorm running statistics, and separately recalculate BatchNorm statistics with only the original training images, all other modules in evaluation mode. Record raw NLL, accuracy, macro-F1, embedding cosine drift, predictions and every intervention checkpoint. These post hoc, fixed-model interventions isolate tensor substitutions on the inspected pilot sample; they do not establish a population-level cause.

A separate bounded adaptation stress study compares frozen, partial, progressive, discriminative-LR and full adaptation, initializing each from the same larger-data trained head and official encoder. Default CPU stress budget: seed 42, 100 training and 100 known selection images, eight epochs, center-crop inputs and fresh optimizers. The 100 training images are drawn only from the larger training partition; all starting heads have already learned from that full partition. This is an intervention study, not sufficient evidence of large-data backbone convergence. All five strategies use the same images, initialized tensors and epoch budget within architecture. Prioritize Swin and ConvNeXt execution. Report the one-seed limitation explicitly; larger adaptation budgets require a new versioned run.

After primary selection freezes, additionally refit linear ridge readouts on original pilot features before and after fine-tuning. Fix unit-vector features, training-only feature/one-hot centering, and lambda .01 before extracting these outcomes. Use the original 100 training/100 inspected validation images; fit a shared frozen-encoder reference for each architecture and separate readouts on the three archived fine-tuned EfficientNet/DINO encoders. Closed-form fits, batch-resumable feature caches, predictions and weights are saved. Check the primal normal equation independently of the dual solver and report paired image intervals. Recovery would support preserved linear accessibility despite readout misalignment; failure would not prove destruction of all task information. These post hoc probes are not primary candidates and do not access test data.

Partial adaptation unlocks the final feature stage (and final normalization), progressive adaptation starts head-only for two epochs, unlocks the final stage for three epochs, then expands to earlier stages for three epochs. See `adapt.stages` for the exact architecture-specific modules. Discriminative adaptation uses lower early-backbone learning rates, and full adaptation unlocks the entire encoder. All five main strategies keep encoder normalization statistics and stochastic modules in evaluation mode while allowing gradients through unlocked parameters. An additional EfficientNet `full_train_bn` strategy enables BatchNorm training statistics only, holding other stochastic modules in evaluation mode. Log exact trainable parameter counts, group learning rates and stage transitions.

## Secondary training-size ablation

After freezing the primary architecture/policy, train additional independent heads on nested class-balanced subsets of 100, 500 and 1,500 images, comparing with the existing 5,993-image heads. Subsets are fixed across head seeds by sampling seed 20261208. Keep the same unit features, 100 epochs, optimizer, initialization seed, learning rates, batch size, label smoothing and selection criterion. This controls the recipe and epoch count, not optimization steps or compute. Save per-epoch logs, selected weights, resume state and all development predictions. These secondary models are ineligible for primary candidate reselection; audit findings remain development evidence.

## Evidence and uncertainty

Save encoder/head weights, feature matrices and recovery states locally; publish compact per-image logits/scores/IDs/hashes and numeric reports. Report head-seed means/SDs, class-stratified paired image bootstrap differences conditional on fixed models/policies, and category-specific unfamiliar acceptance. Capture dependence, pretraining overlap, calibration-sample uncertainty, inspected development selection and the limited five unfamiliar development categories constrain inference. Do not infer general OOD safety from Food-101 rates.

References: [nearest-neighbor OOD](https://proceedings.mlr.press/v162/sun22d.html), [Mahalanobis detector](https://arxiv.org/abs/1807.03888), [feature normalization and Mahalanobis](https://proceedings.mlr.press/v267/muller25a.html), [fine-tuning feature distortion / LP-FT](https://openreview.net/forum?id=UYneFzXSJWh). The latter motivates a trained-head initialization before adaptation; its distribution-shift findings do not establish the cause of this project's known-validation collapse. These methods motivate baselines, not the project's numerical claims.
