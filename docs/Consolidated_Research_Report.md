# NutriVision: selective food recognition under distribution shift

## Abstract

This unpublished empirical research project asks when adapting a pretrained food classifier helps, when it degrades, and when the classifier should abstain. Phase 2 compared EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny and DINOv2 with independently optimized heads, three seeds, nested data-size experiments, six rejection scores and controlled small-budget adaptation. Development selection chose one frozen DINOv2 ViT-S/14 classifier and class-prototype cosine policy. Phase 3 preserved that candidate and evaluated a sealed reserved official cohort and independently acquired, license-screened external photographs. The external results expose a substantial generalization gap. Contributions are the controlled empirical investigation, negative results, provenance and reproducible implementation; no original algorithm is claimed.

## Research design and evidence boundaries

The official Food-101 archive was acquired and checksum validated; the complete 101,000-image audit is preserved. This experiment is **ten-known-class recognition**, with ten designated Food-101 unfamiliar categories in the reserved evaluation. It is not a 101-class Food-101 leaderboard result. The official split has historical NutriVision exposure. The newly sealed run uses a frozen prospective decision rule, but cannot erase that history or establish newly untouched test independence.

Phase 2 used only official training-source images: 5,993 training, 750 validation (370 selection / 380 audit), 750 calibration and 3,743 unfamiliar development images (1,871 selection / 1,872 audit). Twelve independent heads trained for 100 epochs across four pretrained systems and three seeds; 36 matched heads trained on nested 100/500/1,500-image subsets. Twenty-one one-seed, 100-image, eight-epoch adaptation runs, eight ridge fits and 30 archived-checkpoint reference/intervention conditions supplement the comparison. These are different experimental units and budgets, not 107 interchangeable replications. The [Phase 2 report](Phase2_Research_Report.md) contains the complete architectural comparison and sample-efficiency evidence. Swin and ConvNeXt received execution priority; DINOv2 nevertheless won the predeclared development criterion. Pretraining corpora and objectives differ, so this is a pretrained-system comparison, not isolated architecture causality.

Selection was finalized on development selection data before the development audit, reserved official inference or external inference. Temperature was fit on known calibration images; the rejection cutoff targets known calibration coverage. No unfamiliar test image, external label or confirmation result was used to fit the encoder, head, prototypes, temperature or thresholds. The source protocol, audit timestamps, inference-start records, image hashes and complete per-image outputs are versioned.

## Frozen artifact audit

The encoder/head weight SHA256 is `75d32955460430de19e8577a113d521a0c5d0ea2cd35809a0d94a4ee9e9bda34`; deployment metadata SHA256 is `665d9556b3bc73689ba29647910fb565f4285635c383a725039523d11806a98a`. The geometry hash is `2081f15a9e3215226d94264f7279a1f64232db768649b29eef9c1c9b902a728b`. The existing Phase 2 bundle remains byte-identical. Temperature is **0.5250806451285579**, prototype maximum-cosine cutoff **0.5935642667626342**, and fixed secondary maximum-probability cutoff **0.9749241185140224**. Scores at or above the cutoff are accepted. Prototypes are training-only normalized class means; the linear head operates on normalized pretrained embeddings. This is an established cosine/prototype baseline, not a new rejection algorithm.

The reserved manifest contains **4,997 images**, 2,498 known and 2,499 unfamiliar. Its exact byte, canonical RGB and dHash-distance-at-most-four screening found no conflicts against the 11,236 Phase 2 fitting/development records. Every inference upload is checked against its sealed image SHA256. All saved logits were independently reconstructed from public learned head tensors and embeddings; prototype and probability scores and primary/secondary metrics were independently recomputed. Full pretrained-encoder image inference still requires the separately downloaded official weights.

## Fixed-policy confirmation results

All classification metrics below use every known image, including abstained images. Selective error is conditional on accepted known images. Unknown acceptance pools unfamiliar foods and nonfood only in the external column; those cohorts are separated below. Brackets are 95% within-source-category image-bootstrap intervals (2,000 draws), conditional on the fitted model, policy and available category mix.

| Metric | Reserved official | Independent-source external |
|---|---:|---:|
| Known accuracy | 97.60% [97.00%, 98.16%] | 76.19% [68.25%, 85.71%] |
| Macro-F1 over ten classes | 97.60% [96.99%, 98.16%] | 76.81% [68.09%, 85.36%] |
| Known coverage | 82.55% [81.10%, 83.79%] | 46.03% [36.51%, 57.14%] |
| Accepted known error | 1.07% [0.64%, 1.54%] | 6.90% [0.00%, 16.00%] |
| Unknown acceptance | 4.52% [3.76%, 5.36%] | 11.43% [5.71%, 17.14%] |

| Fixed policy | Cohort | Known coverage | Accepted known error | Unknown acceptance | Known-vs-unknown AUROC |
|---|---|---:|---:|---:|---:|
| Selected prototype | Official | 82.55% | 1.07% | 4.52% | 0.9560 |
| Prior fixed confidence | Official | 82.63% | 0.10% | 13.33% | 0.9189 |
| Selected prototype | External | 46.03% | 6.90% | 11.43% | 0.8372 |
| Prior fixed confidence | External | 47.62% | 6.67% | 8.57% | 0.7968 |

The prototype policy reduces unfamiliar acceptance on the official cohort but accepts more erroneous known predictions than fixed confidence at similar coverage. On the small external cohort it accepts four unknowns versus three for confidence. Neither observation authorizes policy reselection. There is no universal dominance and no established external rejection improvement. Risk–coverage curves are descriptive diagnostics, not new threshold choices.

Official counts: 2062/2498 known images accepted; 22/2062 accepted known predictions wrong; 113/2499 unknown images accepted.

External counts: 29/63 known images accepted; 2/29 accepted known predictions wrong; 4/35 unknown images accepted.

## External acquisition, licensing and independence

The source is Wikimedia Commons, independently retrieved after freezing the model. Fixed recipe/object queries, newest-upload retrieval order, a minimum 256-pixel side, declared own-work provenance, a post-2023 capture date and a CC0/CC BY/CC BY-SA version whitelist govern acquisition. Date evidence is recorded as matching camera/page year or page-declared date only. Later validation rejects impossible/future dates and conflicting camera years; all retained cached metadata passed. The first search used an upload-date operator and produced inadequate coverage; a documented second retrieval removed that search operator while retaining the capture-date eligibility requirement, before any external inference. No selection used model confidence, errors or acceptance scores.

The second acquisition collected 199 candidate photographs/files. One AI-assisted reviewer inspected all 199 contact-sheet images and source descriptions before inference. The first 8 eligible known / 4 eligible other images per category were retained in retrieval order, replacing excluded search hits from the already acquired reserve. Wrong referents, composites, uncertain dishes and visually redundant scenes were excluded. All decisions and omissions remain logged. A manifest hash and label seal precede the external inference-start record. No post-outcome relabeling was performed.

The resulting cohort contains **98 photographs: 63 known foods, 20 unfamiliar foods and 15 nonfood images**. All ten known classes are represented, but imbalanced (3–8 images, with apple pie at 6). Available unfamiliar classes are croissant (1), donut (4), Greek salad (4), hot dog (3), ramen (4) and spaghetti carbonara (4). Sashimi and frozen yogurt had no suitable reviewed photograph in the bounded pool. Nonfood classes are bicycle (3), building (3), car (2), cat (1), dog (2), flower (4). These availability limitations prevent broad claims about unfamiliar cuisine diversity.

Byte, canonical RGB and dHash<=4 matching screened against the full Food-101 audit and previously retained external candidates. Manual review additionally rejected visibly redundant views; residual same-session dependence remains and is represented in photographer/date group identifiers. This is not an exhaustive semantic near-duplicate search. Post-2023 capture metadata supports temporal independence from the 2023 DINOv2 release, but third-party dates and own-work declarations are not cryptographic proof. The underlying pretraining corpus is not fully accessible for an exhaustive overlap audit. This evidence supports an independently sourced external cohort, not guaranteed universal pretraining disjointness.

Every retained file has an [attribution and license record](../research/results/phase3_v1/external_attribution.csv), source-page and original-image URL, declared original SHA1, downloaded-image SHA256, capture metadata, class mapping and blinded annotation. Files are locally retained thumbnails; changed source bytes cause reproduction to fail closed. Raw photos and contact sheets are not redistributed in Git. CC BY credit and CC BY-SA attribution/share-alike requirements continue to apply to later redistribution or adapted-image publication. The source photo license does not imply endorsement or grant all personality/trademark rights. The software license does not relicense the dataset. See [Commons licensing](https://commons.wikimedia.org/wiki/Commons:Licensing).

This is a small, search-convenience sample with source-supported, single-reviewer labels, not an expert-adjudicated benchmark. Recipe variants such as Danish apple desserts, regional curries and omelette platters broaden the mapping but introduce label ambiguity. Camera-supported and page-date-only subsets are reported separately; neither was selected after looking at outcomes.

## External unfamiliarity, co-occurrence and failure analysis

Unfamiliar acceptance is 4/20 = 20.00% [8.07%, 41.60%] (Wilson reference). Known-vs-unfamiliar score AUROC is 0.7151.

Nonfood acceptance is 0/15 = 0.00% [0.00%, 20.39%] (Wilson reference). Known-vs-nonfood score AUROC is 1.0000.

No accepted nonfood image among 15 is encouraging but does not imply zero nonfood risk. Visually similar unfamiliar foods remain harder than nonfood: three carbonara images are accepted as spaghetti bolognese, and one Greek salad as Caesar salad. Similar coarse appearance can mask recipe identity. Category-level denominators, accepted predicted classes and exact failure IDs are retained, including the following accepted unknowns and known errors:

| Source image | Source class | Predicted class | Accepted? | Prototype score |
|---|---|---|---|---:|
| [commons:203949564](https://commons.wikimedia.org/wiki/File:Hesburger_hamburger_and_French_fries_in_March_2026.jpg) | french_fries | hamburger | True | 0.8275 |
| [commons:204058427](https://commons.wikimedia.org/wiki/File:Fries_with_chicken_curry_sauce_with_Coselaw_and_Watermelon_Smoothie.jpg) | chicken_curry | french_fries | True | 0.7124 |
| [commons:203976128](https://commons.wikimedia.org/wiki/File:Evening_Munchies.jpg) | french_fries | chicken_curry | False | 0.5713 |
| [commons:203940331](https://commons.wikimedia.org/wiki/File:Party_Starter_Platter_(Paneer_Tikka,_Chicken_Kebab,_Cutlet,_and_French_Fries).jpg) | french_fries | hamburger | False | 0.5655 |
| [commons:204055060](https://commons.wikimedia.org/wiki/File:%E0%AE%B0%E0%AE%9A%E0%AE%AE%E0%AF%8D_%E0%AE%9A%E0%AE%BE%E0%AE%A4%E0%AE%A4%E0%AF%8D%E0%AE%A4%E0%AF%81%E0%AE%9F%E0%AE%A9%E0%AF%8D_%E0%AE%A8%E0%AF%86%E0%AE%A4%E0%AF%8D%E0%AE%A4%E0%AE%BF%E0%AE%B2%E0%AE%BF_%E0%AE%95%E0%AE%B0%E0%AF%81%E0%AE%B5%E0%AE%BE%E0%AE%9F%E0%AF%81_%E0%AE%A4%E0%AF%8A%E0%AE%95%E0%AF%8D%E0%AE%95%E0%AF%81,_%E0%AE%AE%E0%AF%81%E0%AE%9F%E0%AF%8D%E0%AE%9F%E0%AF%88_%E0%AE%86%E0%AE%AE%E0%AF%8D%E0%AE%B2%E0%AF%86%E0%AE%9F%E0%AF%8D.jpg) | omelette | chicken_curry | False | 0.5597 |
| [commons:203828588](https://commons.wikimedia.org/wiki/File:Mini_Pizza,_Sub_Sandwich,_French_Fries,_and_Lime_Soda_Cafe_Combo.jpg) | french_fries | hamburger | False | 0.5491 |
| [commons:179091097](https://commons.wikimedia.org/wiki/File:Rome,_Italy_(2025)_-_372.jpg) | caesar_salad | spaghetti_bolognese | False | 0.5134 |
| [commons:203256907](https://commons.wikimedia.org/wiki/File:Cheese_Lovers_Whopper_Hunger_Tamer,_Hungry_Jack%27s_Applecross,_2026_(01).jpg) | hamburger | french_fries | False | 0.5094 |
| [commons:203930466](https://commons.wikimedia.org/wiki/File:HorsegramRasam.png) | omelette | chicken_curry | False | 0.4921 |
| [commons:203364472](https://commons.wikimedia.org/wiki/File:Mushroom_%26_Cheese_Omelette_Sandwich.jpg) | omelette | hamburger | False | 0.4533 |
| [commons:203978682](https://commons.wikimedia.org/wiki/File:Natural_Icecream_with_Jackfruit.jpg) | ice_cream | apple_pie | False | 0.4253 |
| [commons:203939624](https://commons.wikimedia.org/wiki/File:Cheese_overloaded_French_fries.jpg) | french_fries | caesar_salad | False | 0.3836 |
| [commons:204054160](https://commons.wikimedia.org/wiki/File:%E0%AE%86%E0%AE%AA%E0%AF%8D%E0%AE%AA%E0%AE%A4%E0%AF%8D%E0%AE%A4%E0%AF%81%E0%AE%9F%E0%AE%A9%E0%AF%8D_%E0%AE%9A%E0%AF%86%E0%AE%9F%E0%AF%8D%E0%AE%9F%E0%AE%BF%E0%AE%A8%E0%AE%BE%E0%AE%9F%E0%AF%81_%E0%AE%9A%E0%AE%BF%E0%AE%95%E0%AF%8D%E0%AE%95%E0%AE%A9%E0%AF%8D_%E0%AE%95%E0%AF%81%E0%AE%B4%E0%AE%AE%E0%AF%8D%E0%AE%AA%E0%AF%81.jpg) | chicken_curry | ice_cream | False | 0.3392 |
| [commons:203842951](https://commons.wikimedia.org/wiki/File:Flank_steak_at_restaurant_N%C3%92R.jpg) | french_fries | hamburger | False | 0.3252 |
| [commons:204065571](https://commons.wikimedia.org/wiki/File:Danish_apple_pie_with_biscuit,_cream_and_jam.jpg) | apple_pie | ice_cream | False | 0.2744 |
| [commons:186074057](https://commons.wikimedia.org/wiki/File:Spaghetti_carbonara_with_habanero_at_home.jpg) | spaghetti_carbonara | spaghetti_bolognese | True | 0.7911 |
| [commons:182308313](https://commons.wikimedia.org/wiki/File:Spaghetti_carbonara_at_restaurant_La_Famiglia_close_up.jpg) | spaghetti_carbonara | spaghetti_bolognese | True | 0.7277 |
| [commons:178589773](https://commons.wikimedia.org/wiki/File:%D0%93%D1%80%D1%87%D0%BA%D0%B0_%D1%81%D0%B0%D0%BB%D0%B0%D1%82%D0%B0.jpg) | greek_salad | caesar_salad | True | 0.6083 |
| [commons:184053775](https://commons.wikimedia.org/wiki/File:Spaghetti_carbonara_with_shrimps_and_habanero.jpg) | spaghetti_carbonara | spaghetti_bolognese | True | 0.6007 |

Blinded flags identify food co-occurrence before inference. Descriptive subgroup results follow; they are confounded by recipe/category, photographer, presentation and image quality. They do not establish a causal effect of adding a side dish. Source-category unknowns with a visible known side food are explicitly separated; image-level rejection is not equivalent to detecting whether any known food is present.

| Subgroup | n | Accuracy (Wilson 95%) | Acceptance (Wilson 95%) |
|---|---:|---|---|
| known_single_food | 29 | 93.10% [78.04%, 98.09%] | 65.52% [47.35%, 80.06%] |
| known_multiple_food | 34 | 61.76% [45.04%, 76.10%] | 29.41% [16.83%, 46.17%] |
| unfamiliar_without_visible_known_side_food | 19 | not defined | 21.05% [8.51%, 43.33%] |
| unfamiliar_with_known_side_food | 1 | not defined | 0.00% [0.00%, 79.35%] |
| camera_supported_known | 47 | 85.11% [72.31%, 92.59%] | 48.94% [35.28%, 62.76%] |
| camera_supported_unknown | 29 | not defined | 13.79% [5.50%, 30.56%] |
| page_date_only_known | 16 | 50.00% [28.00%, 72.00%] | 37.50% [18.48%, 61.36%] |
| page_date_only_unknown | 6 | not defined | 0.00% [0.00%, 39.03%] |

## Calibration and uncertainty

Temperature and decision thresholds are unchanged from development. NLL and multiclass Brier assess known-class probabilities; ECE uses 15 equal-width confidence bins and is sample/bin dependent. No external recalibration is performed.

| Cohort | Temperature | NLL | Brier | ECE |
|---|---|---:|---:|---:|
| Official | 1.0 | 0.1947 | 0.0621 | 0.1194 |
| Official | Development-fitted | 0.0782 | 0.0366 | 0.0102 |
| External | 1.0 | 0.7100 | 0.3266 | 0.1070 |
| External | Development-fitted | 0.6780 | 0.3209 | 0.1153 |

Scaling substantially improves official calibration. External NLL and Brier point estimates improve only slightly, while ECE worsens; the development temperature does not guarantee calibration under shift. Supplementary JSON includes conditional 2,000-draw NLL/Brier/ECE intervals. These are descriptive percentile intervals, not unbiased ECE confidence guarantees or a paired significance test of recalibration.

External photographer/capture-session group bootstrap intervals additionally account for repeated available groups:

| Metric | Group-bootstrap 95% interval |
|---|---|
| accuracy | 76.19% [65.15%, 86.77%] |
| macro_f1_all10 | 76.81% [61.29%, 84.68%] |
| known_coverage | 46.03% [33.33%, 58.62%] |
| accepted_known_error | 6.90% [0.00%, 17.24%] |
| unknown_acceptance | 11.43% [2.56%, 23.08%] |

Image intervals condition on the fixed model, threshold, existing classes and cohort composition; group intervals still condition on the available photographers/sessions. Neither includes model-selection uncertainty, pretraining uncertainty, a new seed, recipe-label uncertainty or unseen cuisine populations. Zero-event percentile intervals can collapse; Wilson references preserve nonzero uncertainty. Subgroups and stress results are exploratory with no multiplicity-adjusted confirmatory claims. Interval width alone cannot repair convenience sampling or historical test exposure.

## Paired degradation and lighting exploration

A protocol-seeded subset takes five images from each of the ten known and ten unfamiliar official categories (100 images). Conditions are clean, brightness x0.4/x1.6, warm channel multipliers [1.2, 1, 0.75], Gaussian blur radius 2, JPEG quality 20 and 56-pixel downsampling followed by restoration of image size. The exact source IDs and transformation implementation are retained. These are artificial perturbations of real photos, **not additional independently acquired observations** and not substitutes for the external evaluation. All 700 actual forward passes were executed with the frozen model. There is no fitting.

| Condition | Known accuracy | Known coverage | Unknown acceptance |
|---|---:|---:|---:|
| clean | 100.00% | 78.00% | 2.00% |
| dark_0.4 | 100.00% | 78.00% | 2.00% |
| bright_1.6 | 100.00% | 78.00% | 0.00% |
| warm_light | 100.00% | 76.00% | 2.00% |
| blur_radius2 | 98.00% | 78.00% | 6.00% |
| jpeg_quality20 | 100.00% | 78.00% | 2.00% |
| downsample56 | 84.00% | 46.00% | 4.00% |

Severe downsampling reduces known accuracy from 50/50 to 42/50 and coverage from 39/50 to 23/50. Mild brightness conditions preserve accuracy in this small subset; this does not establish real-world lighting invariance. Blur introduces one classification error and increases unknown acceptance from 1/50 to 3/50. The paired 2,000-draw category-stratified delta intervals are saved per condition. Clean accuracy at a ceiling, a single transformation severity and only five images per category limit sensitivity and generalization.

## Parameter-efficient adaptation and fine-tuning degradation

New LoRA and simplified after-block residual adapters use only Phase 2 train/selection images: 100 training and 100 selection, seed 42, eight epochs, batch 8, AdamW, LR 0.0003, weight decay 0.01, label smoothing 0.1 and cosine schedule. They start from the same official encoder and trained seed-42 head as the archived Phase 2 adaptation experiments. Last-two-block qkv LoRA has rank 4 / alpha 8; last-two-block adapters use a 384->16->384 GELU bottleneck. Encoder stochastic/statistical layers stay in eval mode; trainable PEFT parameters and the head still receive gradients. Initial outputs agree with the unmodified model and archived frozen baseline within numerical tolerance. Fresh optimizer, scheduler, generator/RNG state, selected and last weights, all losses, gradient norms and predictions are retained for interruption recovery. LoRA is [Hu et al.](https://arxiv.org/abs/2106.09685); the residual adapter is inspired by established adapters but does not replicate the full [Houlsby placement recipe](https://proceedings.mlr.press/v97/houlsby19a.html).

| Strategy | Trainable parameters (new PEFT + head) | Initial selection F1 | Final selection F1 | Best epoch selection F1 | Final raw NLL |
|---|---:|---:|---:|---:|---:|
| lora | 16138 | 1.0000 | 1.0000 | 1.0000 | 0.2039 |
| adapter | 29226 | 1.0000 | 0.9704 | 0.9900 | 0.2095 |
| frozen | see Phase 2 | 1.0000 | 1.0000 | 1.0000 | 0.2030 |
| partial | see Phase 2 | 1.0000 | 0.9704 | 0.9704 | 0.2709 |
| progressive | see Phase 2 | 1.0000 | 0.9602 | 1.0000 | 0.2634 |
| discriminative | see Phase 2 | 1.0000 | 0.9508 | 0.9508 | 0.3436 |
| full | see Phase 2 | 1.0000 | 0.8497 | 0.8627 | 0.5695 |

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
