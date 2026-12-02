# NutriVision: executed CPU pilot research report

## Status and research scope

These are actual newly optimized classifiers on official Food-101 images, initialized from pretrained backbones. They are a bounded development pilot, not the full primary benchmark, final test results, or evidence of a strongest deployable model. Historical studies remain separate and unchanged. Synthetic software checks are not included in the performance table.

The question is whether pretrained systems differ in classification and rejection behavior under the same small training budget, and whether calibration, rejection scores and training regularization have consistent effects. The contribution is reproducible evaluation and careful interpretation of established methods; no new architecture or original detector is claimed.

## Data and executed budget

The official archive contains 4,996,278,331 bytes; MD5 `85eeb15f3717b99a5da872d97d918f87` and SHA-256 `d97d15e438b7f4498f96086a4f7e2fa42a32f2712e87d3295441b2b6314053a4`. All 101,000 images were decoded, with 101 categories and verified official source counts. Pilot development counts after exact/pixel/dHash screening: `{'baseline': {'train': 100, 'valid': 100, 'calibration': 100, 'ood_dev': 50}, 'no_augmentation': {'train': 100, 'valid': 100, 'calibration': 100, 'ood_dev': 50}, 'zero_label_smoothing': {'train': 100, 'valid': 100, 'calibration': 100, 'ood_dev': 50}}`. See saved protocols for every index and exclusion. Test images were fingerprinted for contamination screening, but no final test predictions were made.

Pillow emitted a truncated-metadata-read warning during the audit; all RGB image decodes completed. The initial validator did not associate that warning with a specific image ID, which limits metadata-quality diagnosis. The warning is preserved in the training log.

Each run used 1 head epoch(s) and 1 fine-tuning epoch(s), up to 10 images per category in each development partition before screening, batch size 8, independent seeds [42, 43, 44], and CPU float32. The full planned budget is five head and fifteen fine-tuning epochs on the retained large training split. Pilot training cannot establish convergence or extrapolate learning curves.

## Validation results

Cells give mean ± sample SD across training seeds. These are proportions, not percentages; NLL is in nats. All seeds share the same images. Temperature and acceptance thresholds were fit only on known calibration images. Unfamiliar acceptance uses the five development unfamiliar categories. Results are conditional on this very small sample and checkpoint selection using the same validation set.

| Experiment | Architecture | Seeds | Macro-F1 | Accuracy | NLL | Known coverage | Unfamiliar acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | convnext_tiny | 3 | 0.6475 ± 0.0260 | 0.6600 ± 0.0265 | 1.0272 ± 0.0489 | 0.8367 ± 0.0751 | 0.5867 ± 0.0833 |
| baseline | dinov2_vits14 | 3 | 0.7001 ± 0.0527 | 0.7200 ± 0.0361 | 0.9709 ± 0.1606 | 0.8267 ± 0.0513 | 0.7267 ± 0.1804 |
| baseline | efficientnet_v2_s | 3 | 0.5939 ± 0.0813 | 0.6267 ± 0.0351 | 1.1883 ± 0.0684 | 0.8167 ± 0.0252 | 0.5933 ± 0.0902 |
| baseline | swin_t | 3 | 0.7074 ± 0.0239 | 0.7333 ± 0.0231 | 0.9307 ± 0.1109 | 0.8367 ± 0.0351 | 0.5467 ± 0.1332 |
| no_augmentation | efficientnet_v2_s | 3 | 0.6044 ± 0.0726 | 0.6100 ± 0.0693 | 1.2774 ± 0.2213 | 0.8100 ± 0.0755 | 0.5933 ± 0.0231 |
| zero_label_smoothing | efficientnet_v2_s | 3 | 0.5825 ± 0.0782 | 0.6167 ± 0.0379 | 1.2046 ± 0.0758 | 0.8233 ± 0.0208 | 0.6200 ± 0.0872 |

| Experiment | Architecture | Known coverage | Accepted known error | Unfamiliar acceptance | OOD AUROC (known positive) |
| --- | --- | --- | --- | --- | --- |
| baseline | convnext_tiny | 0.8367 ± 0.0751 | 0.2566 ± 0.0549 | 0.5867 ± 0.0833 | 0.7435 ± 0.0349 |
| baseline | dinov2_vits14 | 0.8267 ± 0.0513 | 0.2062 ± 0.0855 | 0.7267 ± 0.1804 | 0.6620 ± 0.0613 |
| baseline | efficientnet_v2_s | 0.8167 ± 0.0252 | 0.2940 ± 0.0330 | 0.5933 ± 0.0902 | 0.6921 ± 0.0626 |
| baseline | swin_t | 0.8367 ± 0.0351 | 0.2030 ± 0.0142 | 0.5467 ± 0.1332 | 0.7541 ± 0.0838 |
| no_augmentation | efficientnet_v2_s | 0.8100 ± 0.0755 | 0.3222 ± 0.0580 | 0.5933 ± 0.0231 | 0.6695 ± 0.0384 |
| zero_label_smoothing | efficientnet_v2_s | 0.8233 ± 0.0208 | 0.3078 ± 0.0485 | 0.6200 ± 0.0872 | 0.6905 ± 0.0628 |

Across all completed pilot/ablation runs, 11 of 18 validation-selected checkpoints came from the head stage. The saved fine-tuning trajectories are real executed optimization, even when the final selected checkpoint retained the frozen backbone. See [phase outcomes](../research/results/cpu_pilot/phase_outcomes.json) and [training trajectories](../research/results/cpu_pilot/baseline/training_trajectories.png). A decline after fine-tuning does not isolate its cause: extra updates, BatchNorm statistics, learning rate, stochastic augmentation and the tiny sample are possible contributors. A separately controlled frozen-BatchNorm follow-up is a hypothesis, not an established explanation.

## Calibration, selective prediction and ablations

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
