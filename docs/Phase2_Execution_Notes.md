# Execution and verification notes

The larger CPU study preserves the original `cd75b4e` pilot evidence. It executes 12 larger-data linear probes, 36 nested training-size probes, 21 adaptation stress runs, eight closed-form ridge readouts and 30 archived-checkpoint reference/intervention conditions. Optimizer fits and fixed-weight interventions are separate counts. The ten-known-class task, five unfamiliar development categories and single-seed adaptation budget remain development limitations.

The physical machine and dependency environment are the same as the prior recorded pilot: Intel i7-8550U, 16 GB RAM, CPU PyTorch, no CUDA device. No external computing resource was provisioned. The private GitHub repository's hosted workflow is guarded to skip private runners, avoiding unapproved hosted usage. Model/feature-bank binaries remain local with a registry; the selected portable head/geometry is versioned.

## Observed operational failures and recovery

- A Windows sharing lock interrupted atomic Swin cache progress replacement. Completed batches remained flushed; extraction resumed from the committed row. Writes now retry short sharing locks.
- A later sharing lock stopped the head worker while reading DINO cache progress. Read retries were added, completed banks/heads were verified and reused, and all three DINO heads completed fresh optimization. No completed training was replaced by fabricated results.
- Independent NumPy reanalysis caught a float32 loss calculation for saved adaptation logits, while the original evaluator used float64. The analyzer now explicitly promotes logits to float64. Strict numerical tolerances remain; source predictions/reports were unchanged. A regression test covers the dtype boundary. Raw catastrophic BatchNorm-recalibration NLL remains visible rather than clipped.
- Torch Hub cache messages and missing optional xFormers warnings were captured by Windows PowerShell as `NativeCommandError` records. The finalization wrapper reported a nonzero shell status although it wrote the completed bundle. Completion was checked through the final status, artifact hashes and a separate successful numerical-reanalysis process. Automation should capture the native `$LASTEXITCODE` explicitly when redirecting warning/error streams.

These are execution/engineering incidents, not model-performance findings. Cache/optimizer recovery and numerical consistency checks are part of the evidence; original negative experimental outcomes remain retained.

## Verification actually performed

The final application/research unit suite passes 33 tests; the preserved benchmark suite passes five. Fixtures verify software behavior and are not performance experiments. Actual selected-model checks use four real development-audit photos through six score calculations and four HTTP predictions, plus history persistence and deliberate model/geometry tampering. Frozen encoder tensors match official initialization; saved head logits and training-only reference banks are verified.

Portable reconstruction preserves the selected learned head tensors and produces matching real-photo predictions. In this environment its serialized model SHA256 also equals the original; cross-version serialization need not preserve file bytes. Numerical reanalysis checks 144 primary and 144 secondary conditions, eight ridge normal equations, and paired-bootstrap analyses in a scratch copy without loading models/images. A separate NumPy-only execution verifies the versioned bundle.

Ten static figures are saved in PNG/SVG/PDF. Main architecture, failure-confusion and adaptation figures were visually reviewed. Full-photo qualitative case review is AI-assisted, purposive and separate from label adjudication; it changes neither labels nor policy. The policy remains frozen even though Mahalanobis has a slightly lower audit point unfamiliar-acceptance rate than the selection-chosen prototype score.

The official test split already has historical NutriVision exposure. This phase makes no new test inference or test-based fitting and does not certify an untouched final confirmation. Full-budget multi-seed encoder fine-tuning, a new independent confirmation set, pretraining-overlap auditing, capture-group uncertainty and expert multi-label adjudication remain future work.
