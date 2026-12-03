# Reproduction runbook

## Frozen Phase 3 evidence and local deployment

The selected Phase 2 bundle is unchanged. Run `python -m research.phase3.verify_evidence` to check byte hashes and reconstruct all 5,095 official/external head logits, prototype scores, probabilities and metrics using NumPy and committed evidence. This does not rerun the pretrained encoder or optimization. `research/results/phase3_v1` includes exact manifests, external source/license attributions and a pre-inference label seal, all outputs, 2,000-draw conditional uncertainty analyses, PNG/SVG/PDF figures and actual learned LoRA/adapter tensors.

For full image inference, install `.[benchmark,dev]`, reconstruct the candidate using the Phase 2 instructions below and use the pinned DINOv2 revision. Set `NUTRIVISION_RUN` to the reconstructed bundle, `TORCH_HOME` to its pretrained cache and run `python -m research.phase3.serve`. Separate completed official/external records appear without rewriting historical deployment metadata. `python -m research.phase3.verify_http` executes actual local HTTP parity checks against the author-run candidate and retained real photos; adjust the candidate path in `research.phase3.common` for another checkout layout.

The author execution used Python 3.14 on Windows CPU, with research dependencies in `.research_deps`; set `PYTHONPATH` to that directory plus the repository for that environment. Prefer the recorded dependency snapshots and validate a clean environment. Python >=3.12 is supported, but cross-platform bitwise inference equality is not guaranteed. No GPU or paid compute was provisioned.

For image evaluation, acquire/validate official Food-101 with the existing fresh-benchmark workflow and preserve the official split. `python -m research.phase3.freeze` verifies identity and reserved indices before `python -m research.phase3.evaluate`. It resumes flushed features/logits under `runs/phase3_v1/official`; completed evidence is verified and skipped. It never fits. The official dataset was historically exposed and is not newly untouched test data.

External raw photographs remain in `data/phase3_external`; hashes, original/source-page/download URLs, licenses, credits and date evidence are in the sealed manifest. Re-download the exact linked thumbnail bytes and require recorded SHA256, or retain a separate licensed backup. Remote changes may prevent exact recovery. A new `python -m research.phase3.acquire_external --broad-search` retrieval depends on the live index and is a new cohort, not exact historical reproduction. Do not relabel the confirmation cohort after outcomes; future development needs new images. Source photos are not covered by the software license.

`python -m research.phase3.stress` resumes the seven fixed paired conditions. `python -m research.phase3.peft` resumes two 100-training-image, eight-epoch exploratory fits using last model/optimizer/scheduler/RNG/generator state on Phase 2 train/selection only. Full recovery states remain under ignored `runs/phase3_v1/exploratory_peft` with a committed hash registry; back up separately. Compact selected/last trainable tensors can be overlaid on the same pinned encoder/head after `research.phase3.peft.inject`; they have no refitted calibration/rejection deployment bundle and cannot replace the frozen candidate based on confirmation outcomes.

`python -m research.phase3.publish` and `python -m research.phase3.report` regenerate reporting artifacts from completed local measurements. The 37 application/research unit tests and five fresh-benchmark tests are software contracts, not performance evidence. See the [implementation guide](research/phase3/README.md) and [consolidated report](docs/Consolidated_Research_Report.md) for evidence boundaries and remaining limitations.

## Larger frozen-feature and adaptation development study

This is a separate ten-known-class development study. See [phase-two protocol](docs/Phase2_Protocol.md), [implementation runbook](research/phase2/README.md), and the executed `docs/Phase2_Research_Report.md` when complete. It does not certify a final full-fine-tuning benchmark. The official test split also has historical NutriVision exposure; this phase performs no new test inference, and a newly untouched external confirmation remains necessary.

Use the benchmark/dev dependencies below and acquire/prefetch the official dataset/weights first. Set TORCH_HOME to the absolute cached directory. The archived dataset fingerprint audit is checked rather than silently regenerated during optimization. On a new machine, `prepare_audit` can rebuild that structural audit and restore its public historical protocol without training models.

```powershell
$env:TORCH_HOME = (Resolve-Path data/pretrained).Path
python -m research.phase2.prepare_audit
python -m research.phase2.cache_features
python -m research.phase2.train_cached --wait
python -m research.phase2.select --wait
python -m research.phase2.adapt --wait
python -m research.phase2.diagnose_pilot
python -m research.phase2.data_ablation --wait
python -m research.phase2.probe_refit --wait
python -m research.phase2.finish
```

The cache, head, selection and adaptation commands can run in separate terminals; CPU contention affects elapsed time. Frozen heads train on 5,993 images for 100 epochs. The separate adaptation stress study uses 100 training images, eight epochs and one seed; it is not the large-data fine-tuning comparison. Nested data ablations use fixed 100/500/1,500-image subsets and the same 100-epoch head recipe. `diagnose_pilot` requires locally retained original pilot model/recovery weights; those binaries are not in Git. It is not needed to train the larger frozen-feature models, but is required to reproduce the historical parameter interventions themselves.

Repeat identical commands to resume batch-flushed extraction or epoch optimization state. Retain source, metadata, official initialization, image bytes, seeds and recipe; altered budgets require a separately versioned study. Each selected/recovery weight file is retained locally. Copy `runs/phase2_v1` and `data/pretrained` to a backup location before removing the workspace. Public hashes are an integrity registry, not a checkpoint hosting service. The same physical CPU/environment as the pilot is recorded; timings exclude some checkpoint serialization and are not architecture speed benchmarks.

To check compact published metrics and all paired-bootstrap analyses without images, weights, Torch or sklearn:

```powershell
python -m pip install 'numpy>=1.26,<3'
python -m research.phase2.reanalyze
```

This checks artifact hashes and works in a scratch copy. To retain a separate numerical reproduction or redraw figures, copy `research/results/phase2_v1` into a new scratch directory, run `python -m research.phase2.analyze --root PATH`, then `python -m research.phase2.figures --root PATH` (Matplotlib required). Do not replace the preserved historical evidence. The optional benchmark package includes the phase-two modules and FastAPI feature adapter.

The current GitHub repository is private. To honor the no-paid-compute constraint, hosted CI is guarded to run automatically only on public repositories; private pushes skip the runner. Run the recorded unit checks and numerical reanalysis locally. No private hosted minutes or cloud GPU purchases are requested by this workflow. See [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions) for the distinction between standard public runners and private included/billable usage.

The published `candidate` directory also contains learned head tensors, calibration/policy metadata, training-derived rejection geometry and fitting provenance. Reconstruct its official frozen encoder plus trained head for inference **without Food-101 or retraining**, using benchmark/dev dependencies and free official weight downloads:

```powershell
New-Item -ItemType Directory -Force data/pretrained | Out-Null
$env:TORCH_HOME = (Resolve-Path data/pretrained).Path
python -m research.phase2.reconstruct --output runs/published_candidate
$env:NUTRIVISION_RUN = 'runs/published_candidate'
python -m nutrivision.cli serve
```

Use a new output directory. Reconstruction checks official encoder tensor identity and compact artifact hashes, then binds its own serialized weight/policy hashes. Binary serialization can differ from the author's original checkpoint despite identical learned tensors; source hashes are retained. The development decision rule and calibration are preserved. The original execution checks exact head tensors and real-photo parity between both deployments; `reconstruction_verification.json` records the result.

After `finish` has actually exported and verified a qualifying candidate, run it explicitly:

```powershell
$env:NUTRIVISION_RUN = 'runs/phase2_v1/deployment'
Remove-Item Env:NUTRIVISION_POLICY -ErrorAction SilentlyContinue
python -m nutrivision.cli serve
```

This deployment is labeled `development_candidate`, with its frozen rejection score/cutoff. The additive `acceptance_*` response fields govern arbitrary-score decisions; legacy `threshold` remains the probability cutoff. The real-image contract check uses development-audit images only. The legacy full-benchmark exporter continues to reject pilots; the separate development export makes no final-winner claim.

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
# Phase 4 technical release

Use the [consolidated technical reproduction instructions](technical_handoff/REPRODUCIBILITY.md), [executed CPU notebook](research/phase4/CPU_Validation.ipynb), [versioned evidence manifest](technical_handoff/ARTIFACT_MANIFEST.json) and [exact release test states](technical_handoff/RELEASE_CHECKLIST.md). Prior-phase instructions below remain historical. Reanalysis uses saved per-image predictions; actual image inference additionally requires cached pretrained code/weights and a reconstructed or preserved selected bundle. Full recovery checkpoints/raw photos remain local and require independent backup. No remote backup destination has been configured.
