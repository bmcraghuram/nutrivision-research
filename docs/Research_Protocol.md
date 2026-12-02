# Prospective architecture and reliability study

This protocol extends `research/fresh_benchmark`; it is separate from the historical TensorFlow studies. The primary scope is ten known Food-101 categories, not 101-way classification. Acquiring the full dataset does not change that scope. Architectures and pretrained representations are established methods. No architectural or detector novelty is claimed.

## Data and contamination controls

Acquire the ETH archive with `acquire.py`, verify the reference MD5 used by torchvision, and additionally record SHA-256. Verify 101 classes, 750 training-source and 250 test-source images per class; check JSON/text metadata equivalence and decode every image. Save canonical RGB hashes and 64-bit difference hashes. Dataset terms and training-label noise are described by the [official source](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/); the reference checksum is in [torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/food101.py).

The original ten known, five unfamiliar-development and ten unfamiliar-test category groups remain fixed in code. Split known official training images 80/10/10 with seed 20261202. Before training, remove exact-byte/canonical-RGB and dHash-distance <=4 duplicates in deterministic order: test, calibration, validation, unfamiliar development, training. Within each partition preserve original index order. Retained test images take priority over fitting images. Record every exclusion and actual post-screening counts; never imply nominal counts were retained. This conservative screen changes the sampled population, can reject unrelated images, and cannot prove all capture-group or pretraining overlap was eliminated.

Pilot runs use a fixed maximum number of images per source category per development partition before screening. They must be development-only. They cannot nominate the final model or produce final test predictions. Test metadata and image fingerprints may be read for integrity screening, but test predictions are prohibited during pilots.

## Training and selection

Independently initialize a fresh ten-way head and optimizer for EfficientNetV2-S, ConvNeXt-Tiny and Swin-Tiny from official torchvision default weights, and DINOv2 ViT-S/14 from official self-supervised weights. Pin DINOv2 to a full source commit and record downloaded weight hashes. Its pretraining corpus/objective differs from ImageNet supervised models; conclusions compare pretrained systems, not architecture alone.

Seeds: 42, 43, 44, sharing one fixed data split. Primary budget: five frozen-backbone head epochs and fifteen full fine-tuning epochs, AdamW, weight decay .01, head LR .001, fine-tuning LR .00003, cosine schedules reset between phases, label smoothing .1. Common 224-pixel crop/normalization controls preprocessing but departs from some native pretrained recipes. Match batch size across primary architectures. EXIF orientation and RGB decoding agree between benchmark and application. CUDA uses automatic mixed precision; CPU uses float32. Enable deterministic PyTorch algorithms; unsupported operations fail explicitly.

Select each run's checkpoint by validation macro-F1, earliest epoch tie-break. Select architecture by mean validation macro-F1 across all three seeds, lexical tie-break; select its individual seed by highest validation macro-F1, smaller seed tie-break. Write this decision before test predictions. Report all architectures as descriptive comparisons; the selected model remains fixed regardless of test ranking. No ensemble.

Epoch-level recovery includes model, optimizer, scheduler, AMP scaler, phase, epoch, best score, history and Python/NumPy/PyTorch/CUDA/DataLoader RNG state. Only load `last.pt` from trusted locally generated runs because it contains Python optimizer/RNG objects. Mid-epoch interruptions resume from the previous committed epoch. Resume requires identical run arguments; do not change the training budget in place. Changing code/environment between resume attempts can prevent exact trajectory reproduction.

## Hypotheses and ablations

1. **Pretrained-system comparison:** mean validation macro-F1 identifies a candidate; final classification and reliability may rank systems differently. Primary final endpoint is selected-model known macro-F1. Calibration/selective/OOD endpoints are secondary and descriptive.
2. **Calibration transfer:** fitting one positive temperature on known calibration images reduces validation NLL relative to raw logits. Accuracy need not change. Compare NLL, multiclass Brier and 15-bin equal-width ECE. Bootstrap paired per-image NLL differences within validation category; condition on fitted calibration and model. Boundary temperatures signal unstable estimation.
3. **Rejection-score trade-offs:** fixed maximum probability, normalized inverse entropy and negative energy scores may trade unfamiliar acceptance against accepted-known error. For each score set its threshold on known calibration images at approximately 80% coverage; examine development unfamiliar categories only. Higher score means more familiar. Do not choose thresholds on test labels.
4. **Training ablations:** run no-augmentation and zero-label-smoothing variants independently with the same architecture, seeds, data and budget in new directories. Compare against baseline before test evaluation. A frozen-head-only run is a separate budget ablation, not a matched-compute estimate of fine-tuning effects. Pilot ablations inform feasibility and cannot confirm population-level effects.
5. **Failure analysis:** enumerate per-category errors, confusion patterns, high-confidence mistakes and accepted unfamiliar images. Review images with a fixed rubric for ambiguity, competing foods, occlusion and quality. Preserve labels and predictions; annotations made after seeing predictions are exploratory and potentially biased. Blank review forms are not completed visual review.

## Statistical interpretation and stopping

Known-class NLL uses scikit-learn log loss of predicted probabilities with its finite-precision clipping; Brier is the per-image sum of squared class-probability errors, averaged over known images. ECE uses 15 equal-width confidence bins. Macro-F1 equally weights the ten known classes. Coverage is the fraction of known images accepted; accepted-known error is the error fraction within accepted known images; unfamiliar acceptance is the accepted fraction of unfamiliar images. OOD AUROC treats known images as positive. Confidence and entropy are uncertainty proxies; no Bayesian posterior or aleatoric/epistemic decomposition is claimed.

An exploratory secondary analysis added after the CPU pilot began resamples known calibration images within class 100 times, refitting temperature and threshold each time, and records validation coverage/error and unfamiliar-acceptance intervals with fixed models and validation images. This isolates calibration-sample sensitivity conditionally; it is not a combined confidence interval over training, validation images and policy fitting, or a prespecified primary hypothesis test.

Report per-run point estimates, architecture mean and sample SD across seeds. Three seeds are limited evidence about optimization variability. A paired, class-stratified image bootstrap keeps all seed predictions of each resampled image together; it conditions on fixed trained models, calibration and sampled categories. It does not estimate variability over training populations, unseen categories or correlated captures. Intervals are descriptive with no multiplicity-adjusted superiority claim. Undefined accepted error (zero accepted images) is null, never zero. No power or equivalence claim.

Final test is the retained official test subset. Historical NutriVision work already inspected portions of this dataset, so this is a new-model benchmark rather than an untouched-data confirmation. Do not repeatedly inspect the test to alter training, policy or winner. Record infrastructure failures, failed runs, negative results and reduced budgets. No paid compute is authorized.

## References

- [EfficientNetV2](https://proceedings.mlr.press/v139/tan21a.html)
- [ConvNeXt](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html)
- [Swin Transformer](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html)
- [DINOv2 implementation and model card](https://github.com/facebookresearch/dinov2)
- [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html)
- [Energy-based OOD detection](https://arxiv.org/abs/2010.03759)
