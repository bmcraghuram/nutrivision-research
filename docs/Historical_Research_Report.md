# NutriVision

Food recognition, unfamiliar-food rejection and a fresh evaluation of averaged image views

Research project report | Raghu Ram BMC | 6 October 2026 | Unpublished technical report

## Abstract

This project studies whether a food classifier can retain useful known-food predictions while rejecting unfamiliar food categories. Three fixed local model artifacts were evaluated with calibrated maximum softmax probability, logit energy and cosine similarity to training-class feature means. An initial 450-image held-out evaluation showed that the selected feature alternative accepted more known images but also more incorrect known predictions and unfamiliar foods than the probability baseline at transferred development thresholds. A post hoc visual review motivated a composition hypothesis and a fixed view ablation. Averaging full-image and 80% center-crop probabilities reduced mean accepted-known error from 5.21% to 4.17% on development data. On a fresh 1,000-image evaluation with frozen thresholds, the reduction was only 0.19 percentage points, with a reported paired 95% bootstrap interval from -0.93 to +0.49 points. Unknown acceptance increased from 36.00% to 37.20%. The fresh evaluation therefore did not establish the prespecified improvement. The contribution is a documented evaluation workflow, failure analysis and negative replication result, rather than a new detector or demonstrated deployment reliability.

## Research questions

1. How do established rejection scores trade off known-food coverage, accepted-known error and unfamiliar-food acceptance? 2. Is food composition associated with classifier failures within known classes? 3. Does a label-independent fixed crop, or averaging it with the full image, improve accepted-prediction reliability on fresh images?

## Scope and evidence

Known foods are apple pie, Caesar salad, chicken curry, French fries, hamburger, ice cream, omelette, pizza, spaghetti Bolognese and sushi. Unknown means outside these ten classifier categories but still a Food-101 food image. Non-food rejection, portion size, nutrition estimation and explanation faithfulness were not evaluated. Experiment summaries, frozen policies and initial/development per-image exports were audited. Fresh predictions and the fresh image manifest were not uploaded; fresh bootstrap intervals and duplicate screening remain reported execution outputs rather than independently reproduced findings.

## 1. Data, model provenance and metrics

Food-101 is the source dataset [1]. The workflows use the ethz/food101 mirror pinned to revision 83488de741c1bd1ce27aa6a2b33e19c7bdf92ca9. The mirror calls the official test source validation. New extension development images use the training source; both held-out evaluations use the official test source. Fixed class quotas and buffer-shuffled streaming selection define the retained samples; this is not a claim of population-random sampling.

| Stage | Known / unknown | Role |
| --- | --- | --- |
| Original pilot | 900 total: 480 train, 60 calibration, 60 validation, 300 test | Training and earlier pilot; old seed-42 history kept separate |
| Rejection development | 200 / 250 | Thresholds and alternative-score selection |
| Initial held-out test | 200 / 250 | Frozen rejection comparison; subsequently inspected |
| Fresh held-out evaluation | 500 / 500 | Frozen full-image versus averaged-view replication |

The view ablation reuses the 450 rejection-development images; it does not add a separate sample. Seeds 42, 43 and 44 share the images in each evaluation. Thus the fresh run has 1,000 images, not 3,000 independent observations. Under the download protocol, retained images are screened against earlier pilot and extension images using source/PNG hashes, decoded RGB pixel hashes and dHash Hamming distance at most four. dHash is a heuristic with possible misses and false exclusions. The initial 450 test PNG hashes were checked against the manifest; fresh exclusion execution has not been independently audited.

The project training protocol identifies an ImageNet-initialized EfficientNetV2B0 backbone [2] with a ten-logit head, RGB 224 x 224 input and two-stage fine-tuning. The evaluation notebooks load saved weights rather than retraining. Architecture, learning-rate schedules, early stopping and the realized training histories were not reconstructed from weights or logs in this audit. Saved calibration temperatures are reused. The local seed-42 file hash differs from the earlier packaged seed-42 artifact; older packaged-model scores are not pooled with this study. Whether the difference reflects retraining or re-saving remains unresolved.

Definitions: known accuracy = correct known predictions / all known images; coverage = accepted known / all known; accepted-known error = incorrect accepted known / accepted known; unknown acceptance = accepted unfamiliar / all unfamiliar. Lower accepted error and unknown acceptance are preferable, but must be interpreted alongside coverage. AUROC summarizes rejection-score ranking, not classifier accuracy. All percentages in result tables are arithmetic means of per-seed rates unless stated otherwise.

## 2. Rejection methods and selection

Calibrated MSP takes the maximum softmax probability after dividing logits by the saved temperature [3]. Negative energy is log-sum-exp of raw logits with temperature one, so higher scores mean more familiar [4]. Prototype cosine is the maximum cosine similarity between a normalized pooled image feature and normalized class-mean features computed from original pilot training images only. This is a simple prototype baseline, not Mahalanobis distance. Each score receives a development threshold retaining at least 80% of known images.

The initial rule selected the better of energy and prototype cosine by mean development unknown acceptance; it did not require beating MSP. Development unknown acceptance was 30.40% for MSP, 36.80% for energy and 31.07% for prototype cosine. Prototype cosine was therefore the selected alternative, not the winning method overall.

## 3. Initial held-out results and exploratory review

| Mean across seeds | MSP baseline | Prototype cosine |
| --- | --- | --- |
| Known accuracy | 86.17% | 86.17% |
| Known coverage | 77.50% | 88.50% |
| Accepted-known error | 6.02% | 11.11% |
| Unknown acceptance | 38.13% | 45.73% |
| Rejection AUROC | 0.810 | 0.831 |

The prototype method changed acceptance but not classifier predictions. It accepted more known images at transferred thresholds and consequently cannot be compared as though test coverage were matched. Each reported per-seed paired AUROC interval included zero difference. An explicitly post hoc diagnostic set thresholds using test labels to obtain 80% test coverage: unknown acceptance was 43.07% for MSP and 31.73% for prototype cosine, while accepted-known error was 6.67% versus 11.67%. This diagnostic is not a frozen deployment policy or a validated gain.

All 450 uploaded test images were screened on contact sheets; nineteen selected originals, including all seven MSP accepted-known mistakes persistent across seeds, were inspected. Screening flagged 153 images with substantial side foods or competing components, nineteen uncertain labels and one likely pizza-label mismatch showing a hamburger with fries. Original labels and primary results were retained. Some confidently wrong ice-cream cases showed isolated scoops, so multiple foods cannot explain every error. These were AI visual observations, not expert label adjudication or causal evidence about model attention.

## Within-class composition association: exploratory only

For the 200 known test images, seven of ten classes had lower mean accuracy in the group tagged with side foods, two were unchanged and apple pie went in the opposite direction. Equal class weighting yielded 93.83% without obvious separate sides and 71.93% with sides: a -21.90-point descriptive difference, with a conditional exploratory image-bootstrap interval of [-31.93, -11.75] points. The annotations were post hoc and predictions were visible; crop, lighting, recipe variants, label concerns and observer bias remain possible explanations.

| Class | No-side n / accuracy | Side-food n / accuracy |
| --- | --- | --- |
| Caesar salad | 14 / 100.0% | 6 / 55.6% |
| Chicken curry | 11 / 93.9% | 9 / 55.6% |
| Ice cream | 11 / 90.9% | 9 / 55.6% |
| Omelette | 5 / 100.0% | 15 / 71.1% |
| Apple pie (counterexample) | 9 / 70.4% | 11 / 84.8% |

The table illustrates selected patterns rather than all ten classes; complete values are retained in the analysis archive. Pizza with sides (n=3), French fries with sides (n=4) and hamburger without sides (n=4) are sparse cells. Excluding the likely mismatch left a -20.23-point difference; also excluding visually uncertain known labels left -18.16 points. These subjective sensitivity analyses do not replace the unchanged primary labels.

## 4. Development review and fixed view ablation

All 450 development PNG hashes matched the supplied manifest. Images were screened with predictions hidden and class labels visible; nine selected originals were inspected. The prior test informed the hypothesis, so this was not an independent blinded study. The explicit rubric counts substantial separate foods, while excluding integrated sandwich/salad/pizza ingredients, small garnishes, drinks and dipping sauces. Tags were 82 yes, 359 no obvious side and nine unsure; 54 known images had side-food tags. Rubric clarification means the earlier test and development annotations are not identical measurements.

The candidate views were the full image, a centered crop retaining 80% of width and height, and their equal probability average. The crop is a geometry ablation, not main-food detection or segmentation. Both views use the original RGB/Lanczos 224 x 224 preprocessing and saved temperature. Crop or averaged probabilities are not claimed to be newly calibrated. No new model training or label-dependent crop selection occurred.

Thresholds separately retained 80% of known development images. A candidate was eligible only if unknown acceptance did not exceed full-image acceptance in any seed. The eligible method with lowest mean accepted-known error was selected, with ties favoring the full image. This rule allowed the baseline to win.

| Development mean | Full image | Center crop | Averaged views |
| --- | --- | --- | --- |
| Known accuracy | 87.50% | 86.00% | 87.83% |
| Known coverage | 80.00% | 80.00% | 80.00% |
| Accepted-known error | 5.21% | 4.17% | 4.17% |
| Unknown acceptance | 30.40% | 35.87% | 29.73% |

Averaged views were selected. Accepted-known mistake counts decreased from 8 to 7, 8 to 5 and 9 to 8 for seeds 42, 43 and 44. Center crop alone failed the unknown-acceptance constraint. The per-image audit verified sample IDs, labels, composition alignment, probability averaging, all nine summary rows and all 576 subgroup rows. The supplied paired accuracy interval for averaged minus full was [-0.83, +1.50] points around a +0.33-point estimate. The development-selected result was not a confirmatory gain.

## 5. Fresh evaluation design

Before new predictions, the averaged method, crop size, temperatures, model/calibration identities and thresholds were fixed. The retained sample comprised 500 known and 500 unfamiliar images, fifty per class. New unknown classes were cheesecake, chocolate cake, club sandwich, cup cakes, fried rice, grilled salmon, hot dog, lasagna, nachos and pancakes; they are disjoint from the fifteen unknown classes previously used. No threshold refitting occurred. The fixed sample size was not backed by a prospective power calculation.

The primary endpoint was averaged minus full-image mean per-seed accepted-known error. A 5,000-replicate paired bootstrap resampled images within class, keeping each image’s three seed predictions together and holding thresholds fixed. Directional support required the primary 95% interval’s upper bound to be below zero. Secondary intervals describe coverage, unfamiliar acceptance and accuracy. No fresh composition images were annotated (reviewed = 0), so this evaluation does not confirm the composition mechanism.

## 6. Fresh results: the primary improvement was not established

| Mean across three seeds | Full image | Averaged views |
| --- | --- | --- |
| Known accuracy | 87.53% | 88.40% |
| Known coverage | 78.40% | 78.80% |
| Accepted-known error | 4.42% | 4.23% |
| Unknown acceptance | 36.00% | 37.20% |

| Seed | Full: wrong / accepted known | Average: wrong / accepted known | Unknown accepted: full / average |
| --- | --- | --- | --- |
| 42 | 14 / 389 | 16 / 397 | 190 / 193 |
| 43 | 19 / 391 | 19 / 395 | 178 / 186 |
| 44 | 19 / 396 | 15 / 390 | 172 / 179 |

![Fresh uncertainty](fresh_uncertainty.png)

Figure 1. Reported fresh paired point differences and 95% bootstrap intervals. Every interval includes zero. Lower is preferable for the first two metrics; higher for the last two. Intervals condition on fixed classes/images and do not cover training or annotation uncertainty.

Accepted-known error changed by -0.19 points, interval [-0.93, +0.49]. The primary support criterion failed. Unknown acceptance changed by +1.20 points, interval [-0.67, +3.00], and increased in each seed. Coverage changed by +0.40 points, interval [-1.13, +1.87]; known accuracy changed by +0.87 points, interval [-0.20, +2.00]. These intervals do not establish equivalence or prove that averaging can never help. They do not justify replacing the full-image reference baseline in this workflow.

Development and fresh unknown rates must not be read as a before/after improvement because their unfamiliar categories differ. Likewise the earlier rejection test and the fresh evaluation are separate samples with different unknown classes. Changes across stages are not treatment effects. Fresh CSV/report calculations, exact dataset-freeze hash, embedded normalized policy-text hash, model/calibration identities and unchanged thresholds were checked. The fresh manifest, images and NPZ predictions were unavailable for independently rerunning image alignment, duplicate screening or bootstrap intervals.

## 7. Limitations and next research steps

This is a small, same-source study with fixed classes. The retained samples and dHash exclusions may introduce selection effects; class-level and capture clustering are not modeled. All seeds share images and the bootstrap does not model training uncertainty. Threshold selection and the view candidate were conditioned on development observations. No fresh composition review or causal intervention measured whether side foods drive errors. Saved temperature scaling does not establish calibration for cropped or averaged predictions. ImageNet pretraining overlap is unaudited. The original seed-42 artifact discrepancy limits claims about the training history.

The current result supports retaining a full-image reference and reporting the averaged-view ablation as a negative fresh replication. Further work should first complete provenance and label adjudication, preserve the present final set, and establish an independently reviewed development annotation protocol. A future region-based intervention would require a specified localization method, appropriate training/development data and an untouched evaluation sample. A fixed center crop cannot serve as evidence for successful main-food localization. Choose one primary reliability endpoint and practical coverage/unknown-acceptance constraints before evaluating a new intervention; plan sample size using paired disagreement information rather than repeatedly drawing tests until a positive result appears.

## 8. Reproducibility and audit status

| Evidence | Audit status |
| --- | --- |
| Initial rejection outputs | Metrics reproduced from uploaded per-image arrays; no sample IDs in those exports, so within-class permutations cannot be ruled out |
| Initial test images | 450 PNG hashes checked; contact screening and selected originals reviewed |
| View-development outputs | All IDs and group tags aligned; nine summary and 576 group rows reproduced |
| Fresh summaries and frozen state | Counts, arithmetic, policy/model identities and unchanged thresholds verified |
| Fresh per-image data and duplicate screen | Not independently reproduced; source files remain on the user’s machine |

Keep the original pilot/rejection manifests, trained models, calibration registries, frozen_development.json, frozen_followup.json, fresh protocol and frozen_dataset.json. Also retain fresh manifest snapshots, completion markers, fresh_seed42/43/44.npz, prediction_hashes.json and composition_review.csv. Windows checkpoint repair writes new immutable manifest snapshots instead of replacing a locked file; hashes protect resume integrity. It changes storage behavior, not sample selection or the frozen thresholds. The reported execution environment was Python 3.14.8, TensorFlow 2.22.0-rc0 and NumPy 2.4.4; this records the actual environment rather than a recommended installation.

## 9. Research positioning

A defensible description is: “I developed and evaluated a food-recognition workflow with unfamiliar-food rejection, compared established confidence and feature-based baselines across three seeds, and used visual failure analysis to motivate a fixed view ablation. I separated exploratory findings from a fresh frozen evaluation, which did not establish the anticipated reliability gain.” Do not describe these results as a novel detector, a proven robust nutrition system, a publication or a causal finding. The substantive research practice is forming a testable hypothesis, preserving data and policies, auditing outputs and reporting a negative result accurately.

## References and evidence

[1] Bossard, L., Guillaumin, M., and Van Gool, L. (2014). Food-101: Mining Discriminative Components with Random Forests. ECCV. https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/

[2] Tan, M., and Le, Q. (2021). EfficientNetV2: Smaller Models and Faster Training. ICML, PMLR 139. https://proceedings.mlr.press/v139/tan21a.html

[3] Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML, PMLR 70. https://proceedings.mlr.press/v70/guo17a.html

[4] Liu, W., Wang, X., Owens, J., and Li, Y. (2020). Energy-based Out-of-distribution Detection. NeurIPS 33. https://papers.neurips.cc/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html

Numerical evidence: uploaded rejection_report.json, rejection_results.csv, manifest.csv and initial test arrays; completed visual-review and within-class analysis outputs; frozen_followup.json, development_view_results.csv, composition_results.csv and development view arrays; fresh_report.json, fresh_results.csv and frozen_dataset.json. Detailed hashes and compact source files are included in the accompanying archive. References support background methods, not the project’s numerical outcomes.