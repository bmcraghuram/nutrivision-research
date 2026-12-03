# NutriVision | Reliable food recognition under distribution shift

**Research software and experimental case study** — food recognition, selective prediction, calibration, and unfamiliar-class rejection. Unpublished; not a clinical nutrition tool.

## Executed larger-data CPU development study

The second study completed 69 fresh neural optimization runs: 12 independent 100-epoch frozen-encoder heads on 5,993 training images, 36 matched 100-epoch heads on nested 100/500/1,500-image subsets, and 21 bounded eight-epoch adaptation comparisons. Eight additional ridge-readout fits and 30 archived-checkpoint reference/intervention conditions investigate fine-tuning degradation. Swin-Tiny and ConvNeXt-Tiny received execution priority; all four pretrained systems remained eligible under the fixed selection rule.

Validation selected **DINOv2 ViT-S/14, seed 42, with class-prototype cosine rejection**. On the inspected development-audit subset (380 known/1,872 unfamiliar images), the selected head achieves macro-F1 **0.9553**, known coverage **79.21%**, and unfamiliar acceptance **7.26%**; three of 301 accepted known predictions are wrong. The report includes conditional paired-image intervals, calibration, all six rejection scores, negative results and systematic failure analysis. No new official-test inference was performed.

These are ten-known-class pretrained-system development results. The adaptation comparisons use 100 images and one seed, so they do not establish a final multi-seed full-fine-tuning benchmark. The official test split has historical exposure; newly untouched external confirmation remains necessary. Pretraining overlap, noisy source labels and capture dependence remain limitations.

- [Executed research report](docs/Phase2_Research_Report.md), [fixed protocol](docs/Phase2_Protocol.md), and [visual failure review](docs/Phase2_Visual_Failure_Review.md)
- [Versioned numerical evidence, logs, figures and portable candidate](research/results/phase2_v1)
- [Reconstruction, reanalysis and recovery instructions](REPRODUCIBILITY.md) and [implementation guide](research/phase2/README.md)
- [AI-assisted contributions and provenance](CONTRIBUTIONS.md)

The portable candidate combines the shipped learned head/geometry with a separately downloaded official encoder. Inference reconstruction needs neither Food-101 images nor optimization. Large training/recovery weights stay local with a hash registry and require separate backup. The repository remains private; reviewers need access.

## Original CPU pilot study

The official Food-101 archive has been acquired and checksum verified. The new PyTorch study covers EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny and DINOv2, with separate fresh optimization per seed, resumable epoch checkpoints, duplicate screening, calibration and selective/OOD diagnostics. Eighteen real CPU pilot runs are complete: four architectures across three seeds, plus two matched three-seed EfficientNet ablations. The full-budget comparison, final test evaluation and final model selection/deployment remain incomplete.

- [Executed research report](docs/CPU_Pilot_Research_Report.md) and [findings/failure analysis](docs/CPU_Pilot_Findings.md)
- [Prospective protocol](docs/Research_Protocol.md) and [source/methodology audit](docs/Source_and_Methodology_Audit.md)
- [Reproduction and recovery instructions](REPRODUCIBILITY.md)
- [Fresh benchmark implementation](research/fresh_benchmark/README.md)
- [Executed software checks](research/results/verification/software_checks.json)

The FastAPI application supports the verified frozen-feature development candidate, exported PyTorch benchmark models and historical TensorFlow artifacts. The final-winner exporter continues to reject pilots; a separate schema explicitly labels the development candidate. Datasets and large checkpoints stay in local ignored directories. Compact per-image prediction arrays, numerical results, figures and artifact hashes are versioned for independent metric reanalysis. Historical results below remain separate from newly trained models.

## Research question and contribution

When should a food classifier abstain, and when does adapting a pretrained backbone help or hurt? The current work compares frozen representations, adaptation policies, calibration and unfamiliar-category rejection. The historical view-averaging study and its inconclusive result remain preserved below. Contributions are empirical comparison, failure-driven hypothesis investigation and traceable research engineering. No new architecture, proven novel detector or clinical nutrition capability is claimed.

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

Use Python 3.12 and the benchmark/dev dependencies for the new candidate. Reconstruct the verified frozen classifier from versioned learned tensors and free official encoder downloads:

```powershell
python -m pip install -e '.[benchmark,dev]'
New-Item -ItemType Directory -Force data/pretrained | Out-Null
$env:TORCH_HOME = (Resolve-Path data/pretrained).Path
python -m research.phase2.reconstruct --output runs/published_candidate
$env:NUTRIVISION_RUN = 'runs/published_candidate'
python -m nutrivision.cli doctor
python -m nutrivision.cli serve
```

The locally retained author run can instead use `NUTRIVISION_RUN=runs/phase2_v1/deployment`. The API and browser expose the actual acceptance score/cutoff and development stage. Historical TensorFlow deployment still uses the `ml` extra and the [Version 3 runbook](docs/FINAL_PROJECT.md); its separately packaged seed-42 checkpoint is distinct from later experimental checkpoints.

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
