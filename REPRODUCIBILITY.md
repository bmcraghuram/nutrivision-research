# Reproduction runbook

## Historical protocol
Read the notebooks in order: training, rejection, fresh evaluation. Use separate run directories. Do not overwrite historical weights or refit test thresholds. Inspect notebook configuration before running. The training notebook recommends Python 3.12; the historical fresh report records Python 3.14.8, TensorFlow 2.22.0-rc0 and NumPy 2.4.4. These are historical environment records, not a verified lockfile.

## Missing dependencies and evidence
Recover the original pilot data and manifest, extension data and manifest, three model.keras checkpoints with calibration.json, frozen development and follow-up policies, frozen_dataset.json and fresh image manifest, per-seed prediction NPZs and the original application package. Match file SHA-256 values to those in the historical report wherever recorded. Do not substitute retrained models while claiming exact reproduction.

## Validation sequence
1. Verify image manifests and split disjointness, including perceptual duplicate exclusions.
2. Verify class ordering, model and calibration hashes, frozen thresholds and dataset revision.
3. Run inference with unchanged policies; save per-image predictions and hashes.
4. Recompute per-seed denominators, accepted errors, coverage, unknown acceptance and paired class-stratified bootstrap intervals.
5. Compare with the archived report; explain any discrepancies.
6. Record environment, commit, inputs and outputs. Label any newly trained experiment a new run.

Food-101 images and product records are third-party data. Verify redistribution rights; use acquisition scripts rather than committing images by default. Do not commit tokens, private records or machine-local paths.
