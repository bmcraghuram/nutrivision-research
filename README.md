# NutriVision | Reliable food recognition under distribution shift

**Research software and experimental case study** — food recognition, selective prediction, calibration, and unfamiliar-class rejection. Unpublished; not a clinical nutrition tool.

## Current architecture study

The official Food-101 archive has been acquired and checksum verified. The new PyTorch study covers EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny and DINOv2, with separate fresh optimization per seed, resumable epoch checkpoints, duplicate screening, calibration and selective/OOD diagnostics. Eighteen real CPU pilot runs are complete: four architectures across three seeds, plus two matched three-seed EfficientNet ablations. The full-budget comparison, final test evaluation and final model selection/deployment remain incomplete.

- [Executed research report](docs/CPU_Pilot_Research_Report.md) and [findings/failure analysis](docs/CPU_Pilot_Findings.md)
- [Prospective protocol](docs/Research_Protocol.md) and [source/methodology audit](docs/Source_and_Methodology_Audit.md)
- [Reproduction and recovery instructions](REPRODUCIBILITY.md)
- [Fresh benchmark implementation](research/fresh_benchmark/README.md)
- [Executed software checks](research/results/verification/software_checks.json)

The FastAPI application supports exported PyTorch benchmark models as well as historical TensorFlow artifacts. Final-winner export rejects development pilots. Datasets and large checkpoints stay in local ignored directories. Compact per-image prediction arrays, numerical results, figures and artifact hashes are versioned for independent metric reanalysis. Historical results below remain separate from newly trained models.

## Research question and contribution

When should a food-image classifier abstain, and does simple view averaging improve the reliability of accepted predictions? Starting from an ImageNet-based Streamlit prototype, this project integrates food-specific EfficientNetV2B0 inference, calibration, frozen policies, reproducible evaluation and a browser-facing FastAPI application. Research contributions are comparative evaluation, failure-driven hypothesis generation and artifact traceability, not a new neural architecture or a proven novel detector.

## Historical evidence at a glance

| Historical experiment | Main finding |
|---|---|
| Three-seed rejection comparison, 450 test images | Confidence vs feature cosine: unknown acceptance 38.1% vs 45.7%, at different known coverage (77.5% vs 88.5%). |
| Exploratory composition review, 200 known test images | Within-class accuracy difference with side foods −21.9 pp; post hoc, not causal. |
| Frozen fresh view comparison, 1,000 images | Accepted known error 4.42% vs 4.23%; difference −0.19 pp, paired image-bootstrap 95% CI [−0.93, +0.49] pp; no established improvement. |

Historical uncertainty figure and binary evidence are included in the separately packaged research release.

### New December 2026 exploratory score study

Five fixed scoring rules were evaluated on archived development predictions. Thresholds were fit on eight known development classes, evaluated on two other known classes and one unfamiliar class per fold. All five folds and three seeds were retained. This is **threshold class transfer**, not classifier training on disjoint known classes. It is retrospective development analysis, not independent test confirmation.

| Score | Known coverage | Unknown acceptance | Accepted known error | Mean fold AUROC |
|---|---:|---:|---:|---:|
| Full maximum probability | 78.67% | 29.87% | 5.08% | 0.8243 |
| Average maximum probability | 79.33% | 29.60% | 4.20% | 0.8296 |
| Full margin | 79.50% | 31.47% | 5.24% | 0.8137 |
| Full normalized inverse entropy | 79.50% | 28.67% | 5.24% | 0.8320 |
| Full probability minus view total variation | 79.83% | 29.60% | 4.80% | 0.8322 |

No rule dominates all metrics. The new analysis does not justify changing the default full-image policy. Results pool counts across folds and seeds; images and trained models are shared. No independent-sample inference is claimed. See [full fold results](research/results/view_score_study.json).

## Run the application and audit

Use Python 3.12 for model compatibility; see [Version 3 runbook](docs/FINAL_PROJECT.md). The separately packaged research release includes the older historical seed-42 checkpoint; it is **not** one of the later three experimental checkpoints.

```bash
python -m pip install -e '.[ml,dev]'
nutrivision doctor
nutrivision serve
```

Open http://127.0.0.1:8000. For research-only analysis of saved arrays (no TensorFlow needed), obtain the separately packaged evidence first and copy it into research/evidence/:

```bash
python -m pip install -e '.[dev]'
python -m pip install 'scikit-learn>=1.3,<2'
python research/audit_rejection.py research/evidence research/results/rejection_audit
python research/view_score_study.py
python -m unittest discover -s tests -v
```

If re-running the historical audit, use a new output directory if necessary. The later model checkpoints, fresh images and fresh per-image NPZs remain missing. Fresh results cannot be independently recomputed from summary JSON alone. No new model training was performed for that earlier repository snapshot. The current architecture-study status is reported separately above.

## Verification and provenance

The 20 existing unit/API/data tests passed in December 2026 before and after fixing SQLite connection cleanup; JavaScript syntax passed. TensorFlow was not installed in that earlier execution environment, so historical real-model inference/training were not rerun then. Earlier Version 3 integration checks are preserved under `reference/` and are historical, not new performance evidence. See `docs/` and `research/` for reports and raw numerical evidence. Nutrition is product-record retrieval, not measurement from pixels. Dataset and checkpoint distribution permissions must be verified before public release. AI-assisted source recovery, software corrections and exploratory study should be disclosed; the applicant must personally verify and understand the work before claiming contributions.

## References
- Bossard et al. (2014), Food-101, ECCV. https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
- Tan & Le (2021), EfficientNetV2, ICML. https://proceedings.mlr.press/v139/tan21a.html
- Guo et al. (2017), On Calibration of Modern Neural Networks, ICML. https://proceedings.mlr.press/v70/guo17a.html
- Liu et al. (2020), Energy-based Out-of-distribution Detection, NeurIPS. https://arxiv.org/abs/2010.03759
