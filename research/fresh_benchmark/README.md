# NutriVision: fresh architecture benchmark

**Status: implementation and synthetic checks complete; real-data training has not been run.** This is a new prospective benchmark, not a replacement for historical results. The current environment lacks CUDA, external downloads and authorized access to the prior pilot ZIP bytes.

## Research question
Which individual fine-tuned architecture delivers the best known-class classification while retaining useful selective prediction and unfamiliar-class rejection? No output averaging or ensemble is used.

## Fixed protocol
- Full official Food-101, with the original ten known categories. From the official training split, 6,000 train, 750 validation, 750 calibration images (80/10/10 stratified; fixed split seed). Five disjoint unfamiliar development classes (3,750 images). Official test: 2,500 known and 2,500 unfamiliar images across ten additional unfamiliar classes. Counts assume the complete standard dataset; the saved protocol records actual indices. Historical NutriVision work inspected subsets of Food-101; this is a new model benchmark, not a claim that the entire test dataset was previously unseen by the researcher.
- Default models: ImageNet-pretrained EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny. Optional DINOv2 ViT-S/14 requires an external Torch Hub download and has not been checked locally. Pin and record its repository revision before a formal publication-grade run. Default three seeds per architecture, independent fresh optimization; 5 frozen-backbone head epochs, 15 fine-tuning epochs, same budget, label smoothing, AdamW, cosine schedules and mixed precision on CUDA. The common preprocessing recipe controls an experimental variable, but may not be optimal for every pretrained backbone. This is a controlled comparison, not a per-architecture hyperparameter search.
- Checkpoint selection by validation macro-F1; architecture selection by mean validation macro-F1 across seeds before any test predictions. Temperature and acceptance threshold fit using only calibration known images. Test is evaluated once with fixed policies. Report known accuracy, macro-F1, NLL, Brier score, ECE, coverage, accepted known error, unfamiliar acceptance and OOD AUROC.
- Save model checkpoints, SHA-256 hashes, policies, training histories, per-image test logits, protocol, selection and summaries. Report mean and SD over seeds; class-stratified paired image bootstrap conditional on fixed models. Do not choose a new winner after inspecting test results.
- This benchmark uses official splits and disjoint category groups, but does not audit perceptual duplicates across splits or possible pretraining overlap. Exact dataset content hashes and a fully pinned environment should be added before publication; no claim of algorithmic novelty.

## Run on a GPU (local or cloud)
Use an environment with compatible CUDA PyTorch and internet for the dataset and pretrained weights. The official Food-101 archive is several GB; allow sufficient disk space for extracted data and checkpoints. A full nine-run benchmark is compute-intensive. Do not use the random-init flag for the main pretrained comparison.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --data ./data --download --output ./runs/food101_v1 --batch-size 16
python report.py ./runs/food101_v1
```

Optional fourth architecture: specify `--architectures efficientnet_v2_s convnext_tiny swin_t dinov2_vits14` in a new run. If a GPU runs out of memory, lower batch size consistently for the entire comparison and record the changed protocol. Do not overwrite previous runs. Do not attach old model results to new weights.

## Outputs
`protocol.json`, `selection.json`, `summary.json`, `model_comparison.csv`, `paired_bootstrap.json`, and per-model `model.pt`, `frozen_policy.json`, `report.json`, `test_predictions.npz`. The report code does not fabricate results if training has not completed.

## Verification in authoring environment
Two numerical/split tests passed. A synthetic head-training step ran successfully for each default architecture using random weights, including backward propagation and optimizer updates. No real image benchmark, pretrained download, DINOv2 execution, GPU mixed-precision check or full fine-tuning was performed here. The standalone reporting script has been tested against synthetic paired prediction fixtures, not real model results. The existing application still uses its historical model; deployment integration must follow validation of the new checkpoint.

## Contribution and provenance
AI-assisted benchmark implementation, to be reviewed and interpreted by the applicant. These architectures are established methods; a meaningful contribution would be the empirical evaluation, controlled comparison and failure analysis, not invented architectural novelty. Cite the original Food-101, EfficientNetV2, ConvNeXt, Swin and DINOv2 publications. Check image and weight redistribution terms before publishing any binary artifacts.
