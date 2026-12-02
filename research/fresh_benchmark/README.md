# Fresh architecture and reliability benchmark

This implementation extends the historical NutriVision research. The official Food-101 archive and all four pretrained backbones have been acquired in the current execution. Eighteen bounded real-data CPU runs have completed: twelve architecture/seed runs and six regularization ablations. [Actual results and limitations](../../docs/CPU_Pilot_Research_Report.md) and [interpreted findings](../../docs/CPU_Pilot_Findings.md) are supported by `research/results/cpu_pilot/`. The full primary benchmark and a final selected deployment are separate requirements.

Read [the fixed protocol](../../docs/Research_Protocol.md), [source audit](../../docs/Source_and_Methodology_Audit.md) and [reproduction runbook](../../REPRODUCIBILITY.md). Historical TensorFlow results do not transfer to these new PyTorch checkpoints.

## Primary experiment

Ten fixed known Food-101 classes; disjoint unfamiliar development/test classes; official training-source train/validation/calibration partition. All image bytes are decoded and fingerprinted; exact/pixel/dHash candidates are excluded deterministically before optimization. Save actual counts and exclusions. This is not a 101-way classifier or proof of capture/pretraining independence.

EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny and DINOv2 ViT-S/14 each use their appropriate official pretrained representation and fresh ten-way head/optimizers. Use all four explicitly in the command. DINOv2 requires a pinned full source commit. Three seeds share one fixed data split. Five head epochs plus fifteen fine-tuning epochs are the primary budget. Common preprocessing/budget controls do not equalize pretrained corpora or FLOPs.

Select checkpoints using validation macro-F1, then architecture by mean validation macro-F1 and individual seed by validation macro-F1 before any final test prediction. Temperature and acceptance thresholds use only known calibration images. Never tune policies or the winner on final test outcomes.

## Execution

From the repository root:

```bash
python -m pip install -e '.[benchmark,dev]'
python research/fresh_benchmark/acquire.py --data data
python research/fresh_benchmark/prefetch.py
```

Set TORCH_HOME to the absolute `data/pretrained` directory and read the pinned commit from `data/pretrained/dinov2_revision.txt`. The runbook gives the complete four-model primary command. Use persistent storage and a compatible GPU if available. No paid compute is provisioned.

A bounded local pilot uses `python research/fresh_benchmark/run_local_pilot.py`. It trains all four architectures and three seeds with one head and one fine-tuning epoch, up to ten images per class in each development partition. It never scores final test data. `run_cpu_ablations.py` runs matched EfficientNetV2-S no-augmentation and zero-smoothing variants. `analyze_development.py RUN` saves calibration and fixed-score ablations, bootstrap diagnostics, per-category failures and PDF/PNG figures. `summarize_pilot.py` publishes completed small artifacts and a checkpoint hash registry; it refuses to fabricate missing results.

## Recovery and artifacts

Repeat the identical benchmark command with `--resume`. Do not change budget, data or environment in place. `last.pt` includes model, optimizer, scheduler, scaler and RNG states; interrupted epochs repeat. Only load trusted local recovery files. Every epoch saves `history.json` and a validation-best `model.pt`. The resume equivalence test compares exact final parameters and optimization histories after an artificial interruption; synthetic fixtures in software tests are not accuracy evidence.

Per-image calibration/development/test exports include sample IDs, source classes, source indices, image hashes and raw logits. Policies bind checkpoint hashes. The final benchmark writes `selection.json` before test inference, then per-run reports, `summary.json`, comparison tables and paired bootstrap intervals. Images and large checkpoints stay ignored by Git; retain and back them up separately. Compact calibration/development NPZ exports are versioned under research/results/cpu_pilot, permitting metric and interval reanalysis without images or checkpoints. Summary JSON alone cannot reproduce missing raw predictions.

`python -m research.fresh_benchmark.export PRIMARY_RUN DEPLOYMENT` exports only a full primary winner. Set `NUTRIVISION_RUN` to that directory to use the FastAPI PyTorch adapter. Pilot/random-init/development-only exports are rejected. `verify_pilot_application.py` exercises real pilot weights/images in temporary API instances without nominating or deploying a final winner.

## Interpretation

These are established architectures, calibration and rejection methods. Report negative results, coverage/error trade-offs, seed variability and conditional image intervals honestly. Small pilots cannot establish convergence, method superiority or population generalization. AI assisted engineering and documentation; applicant verification and accurate personal attribution remain necessary.
