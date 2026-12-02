# Reproduction runbook

## New architecture study

The current protocol and limitations are in [Research_Protocol.md](docs/Research_Protocol.md). Keep new runs separate from all historical evidence. Install Python 3.12 and a compatible PyTorch build, then `python -m pip install -e '.[benchmark,dev]'`. A CUDA build/GPU is recommended for the full comparison; CPU pilot results are not the full benchmark.

```powershell
python research/fresh_benchmark/acquire.py --data data
python research/fresh_benchmark/prefetch.py
$env:TORCH_HOME = (Resolve-Path data/pretrained).Path
$revision = (Get-Content data/pretrained/dinov2_revision.txt).Trim()
python research/fresh_benchmark/benchmark.py --data data --output runs/food101_primary --architectures efficientnet_v2_s convnext_tiny swin_t dinov2_vits14 --dino-revision $revision --seeds 42 43 44 --batch-size 8 --workers 0
python research/fresh_benchmark/report.py runs/food101_primary
python -m research.fresh_benchmark.export runs/food101_primary runs/selected_deployment
$env:NUTRIVISION_RUN = 'runs/selected_deployment'
python -m nutrivision.cli serve
```

The archive acquisition resumes `.part` files when the server honors HTTP Range; a full response restarts the download. Verified archive bytes and extracted dataset stay ignored by Git. Do not commit Food-101 images or large checkpoints. Retain and back up the run directories externally under appropriate distribution terms.

For interrupted training, repeat exactly the same benchmark command with `--resume`. Only the resume flag may change. Epoch checkpoints preserve optimizer/scheduler/scaler and RNG state; incomplete epochs repeat. Trust only your locally generated `last.pt` files. Keep source and environment unchanged. Batch size or budget changes require a new run directory. Resume rejects changed dataset fingerprints or arguments.

A bounded development pilot appends `--development-only --pilot-per-class 10 --head-epochs 1 --epochs 1` and uses a new output directory. This is real training on a small subset, but cannot select/deploy a final benchmark winner. Analyze its calibration and fixed scoring rules with `python research/fresh_benchmark/analyze_development.py runs/PILOT`. To run training ablations, repeat the same baseline command into new directories with either `--no-augmentation` or `--label-smoothing 0`, holding all other settings and seeds fixed. Never pass these altered settings when resuming an existing run.

The local execution used a workspace-local dependency directory. If reproducing that exact environment, set `$env:PYTHONPATH = (Resolve-Path .research_deps).Path`; prefer a clean virtual environment for independent reproduction. The execution lock and report record actual versions, including prerelease/nonrecommended components. Live nutrition lookup needs `OFF_USER_AGENT`; ZBar is optional. Unset NUTRIVISION_POLICY when using a PyTorch deployment; its policy is fixed in deployment.json. PyTorch deployment uses fixed single-image inference and does not provide Grad-CAM. DINOv2 needs the pinned repository in the same Torch Hub cache even when checkpoint weights are already local.

## Recompute the executed pilot metrics without image/model downloads

Compact raw logits, labels, IDs and image hashes are versioned in research/results/cpu_pilot alongside the complete calibration policies and protocol. Install the benchmark dependencies, copy a bundle into a scratch directory, and recompute there:

```powershell
New-Item -ItemType Directory -Force runs | Out-Null
Copy-Item research/results/cpu_pilot/baseline runs/reanalysis -Recurse
python research/fresh_benchmark/analyze_development.py runs/reanalysis
python research/fresh_benchmark/report.py runs/reanalysis --development --replicates 1000
```

The numerical scripts do not load images, checkpoints or pretrained weights. The analysis currently imports benchmark utilities, so its Python environment still needs PyTorch/torchvision even though no neural inference is performed. Figures can be redrawn directly from saved diagnostics with `python research/fresh_benchmark/render_diagnostics.py runs/reanalysis`. The separate artifact manifest hashes the larger locally retained training/recovery files. Keep those binaries backed up; they are not in Git.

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
