# Larger-data CPU development evidence

This bundle contains real Food-101 development experiments for ten known classes and five unfamiliar development classes. `STATUS.json` records completed publication. The final multi-seed full-fine-tuning benchmark and newly independent external confirmation remain pending. The official test split has historical exposure; this phase performs no new test inference.

| Artifact | Meaning |
|---|---|
| `protocol.json`, `selection.json` | Immutable image IDs/hashes, class/partition roles, fixed recipe, and candidate selected without audit/test metrics. |
| Architecture/head directories | Twelve independent 100-epoch linear probes on 5,993 training embeddings; logs, learned linear arrays, per-image logits/six scores, roles and hashes. |
| `data_ablation/` | Thirty-six nested 100/500/1,500-image head fits, 100 epochs each. Same recipe/epochs, unequal optimization steps. |
| `adaptation/` | Twenty-one one-seed, eight-epoch stress comparisons on 100 training/100 selection images, initialized from larger-data heads. Initial/final/selected predictions, gradients, parameter counts and rates. |
| `pilot_diagnosis/`, `pilot_interventions.json` | Thirty archived-checkpoint reference/intervention conditions, including negative training-only BatchNorm recalibration. Original 100-image pilot scope. |
| `probe_refit/`, `readout_analysis.json` | Eight fixed-lambda ridge fits before/after archived fine-tuning, normalized features and weights, independent normal-equation checks and paired intervals. Frozen references are shared across seeds. |
| `metrics.csv`, `calibration.csv`, `analysis.json` | All primary conditions, raw/scaled calibration, paired image-bootstrap intervals, per-category confusion/failures, threshold uncertainty and selected-head Wilson reference intervals. |
| `candidate/` | Portable learned head, training-derived geometry bank, calibration/policy and fitting provenance. Reconstruct with separately downloaded official frozen encoder; no Food-101 images or optimization required. |
| `*_verification.json` | Actual numerical, official-encoder, real-image API and portable reconstruction checks. Software fixtures are separate from performance evidence. |
| `visual_cases.json`, `visual_review.json` | Purposive development case IDs/hashes and AI-assisted observations. Full photographs stay local; no label correction, prevalence or causal-attention claim. |
| `figures/` | Ten real-evidence plots in PNG, SVG and PDF. |
| `local_artifacts.json`, `source_snapshot.json`, `evidence_manifest.json` | Hash registry of ignored local weights/banks, current source and versioned artifact bytes. Large checkpoints require separate backup. |

Three head seeds share an encoder and split. Geometry scores repeat across heads. Image intervals condition on fitted models/policies and fixed source categories; they do not capture model selection, new-category or capture-group uncertainty. Zero observed errors do not establish zero risk. Source training labels retain noise, and a source-unfamiliar photo can contain known side foods. Keep these limitations when interpreting the results.

Run `python -m research.phase2.reanalyze` to verify versioned hashes and reproduce numerical results in a scratch copy using NumPy only. Run `python -m research.phase2.reconstruct --output runs/published_candidate` with benchmark dependencies for inference reconstruction. Exact commands, environment notes and recovery instructions are in [the runbook](../../../REPRODUCIBILITY.md); methods/results are in [the report](../../../docs/Phase2_Research_Report.md) and [the protocol](../../../docs/Phase2_Protocol.md).

Versioned evidence is accessible to repository readers; the repository's visibility/access controls are unchanged. Full Food-101 photographs and large Torch checkpoints are not stored here. AI assistance is disclosed in [CONTRIBUTIONS.md](../../../CONTRIBUTIONS.md).
