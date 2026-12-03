# Executed CPU development research

This extends `research/fresh_benchmark` without changing its historical protocol or export gate. It runs real official Food-101 images, not performance fixtures. It is a ten-known-class development study, not the full 101-class benchmark or a final test evaluation.

Read [Phase2_Protocol.md](../../docs/Phase2_Protocol.md) before execution. Work from the repository root, with verified official data, the completed original fingerprint audit, official pretrained cache and benchmark dependencies. No tool purchases compute.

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

Run the cache/head/adaptation/selection jobs in separate terminals if overlapping them. `finish` waits for selection, verifies an exported development candidate, then waits for adaptation/data-ablation/readout results before publication, figures and report generation. Every cache batch or training epoch saves recovery state; repeating the same command resumes from its last committed boundary. Do not change source, data, seeds or configuration during resumed optimization. Changed recipes require a new versioned study, not editing an existing protocol. This implementation deliberately reserves `runs/phase2_v1` for the fixed recipe.

If finalization was interrupted after real-image/application and official-encoder checks passed, `finish --resume-verified` can reuse them after checking unchanged selection/protocol/deployment, model/bank and head/geometry hashes. This is suitable for resuming publication or updating numerical analysis without repeating inference checks; rerun the full verifier if inference code or preprocessing changed.

Compact evidence lives in `research/results/phase2_v1`; locally retained weights, banks and recovery states stay in `runs/phase2_v1`. Preserve both, plus `data/pretrained`. Source IDs/hashes in public arrays do not include the images. `publish` hashes the large local artifacts, but does not upload them.

On a new machine `prepare_audit` regenerates the full structural dataset fingerprint audit and restores its public historical protocol, without retraining the original pilot. Structural validation decodes test files but does not run models or fit using test performance. It checks the original audit digest, normalizing only serialization line endings if necessary; changed fingerprints fail. `diagnose_pilot` separately requires the original pilot's selected/recovery checkpoints, which are local and are not in Git. Recreate those with the original pilot recipe or obtain the retained binaries; the compact published diagnosis can be reanalyzed without them. The frozen-feature experiment itself does not require those old model weights.

The official test split has historical NutriVision exposure, as recorded in the original benchmark protocol. This phase performs no new test inference or test-based fitting, but cannot turn that split into a newly untouched confirmation set. A new external confirmation set is needed for a strong independent claim; historical missing image-level artifacts limit overlap auditing.

For independent metric reanalysis, copy the public evidence to a scratch directory and run `python -m research.phase2.analyze --root runs/phase2_reanalysis`. This imports NumPy only, not PyTorch, sklearn, dataset files or model weights. Report metrics are checked against the saved logits/scores; fixed-model paired image intervals are regenerated deterministically. Render with `python -m research.phase2.figures --root runs/phase2_reanalysis` (Matplotlib required). Do not overwrite the historical pilot evidence.

`verify_candidate` uses four real **development-audit** images through six score rules and the FastAPI endpoint; it does not use test images or estimate performance. `verify_evidence` checks official encoder equality, training-only reference banks and head-logit lineage. `tests/test_phase2.py` contains software fixtures, explicitly not experimental results.
