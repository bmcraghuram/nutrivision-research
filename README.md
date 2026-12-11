# NutriVision
### Reliable food recognition when the model does not know the answer

A classifier can be accurate on a benchmark and unreliable on an unfamiliar meal. NutriVision studies that gap: when to abstain, how pretrained representations transfer, and whether model adaptation or crop-based inference improves decisions under distribution shift.

The research investigates ten known food categories, unfamiliar food and nonfood rejection. The application demonstrates recognition and nutrition lookup; recognition performance is evaluated separately from nutrition-service functionality.

[Research notebook](RESEARCH_WALKTHROUGH.ipynb) · [Executed notebook](RESEARCH_WALKTHROUGH_EXECUTED.ipynb) · [Execution receipt](RESEARCH_EXECUTION_RECEIPT.json) · [Executed Phase 4 notebook](research/phase4/CPU_Validation.ipynb) · [Technical summary](technical_handoff/PROJECT_SUMMARY.md) · [Repository map](REPOSITORY_MAP.md)

![Generalization across evaluation cohorts](research/results/phase4_v1/figures/confirmation_generalization.png)

*The reserved official benchmark has historical exposure. Separate external images reveal substantial distribution shift.*

## Main results

| Evaluation | Known accuracy | Known coverage | Accepted-known error |
| --- | ---:| ---:| ---:|
| Reserved official (2,498 known) | 97.60% | 82.55% | 1.07% |
| Phase 4 external confirmation (75 known) | 76.00% | 58.67% | 13.64% |

On Phase 4 confirmation, the frozen policy accepted 44 known images, of which six were wrong; nine of 60 unfamiliar foods and zero of 21 nonfood images were accepted. The result exposes a real reliability problem rather than a universal rejection guarantee. Small adaptation gains and crop alternatives did not establish a replacement for the selected DINOv2 model.

![Rejection operating points](research/results/phase4_v1/figures/rejection_operating_points.png)

## How the research developed

| Study | Method | Entry point |
| --- | --- | --- |
| Original implementation | Food classification, barcode lookup, nutrition service and local history | [Training notebook](notebooks/NutriVision_ML_Training.ipynb), [application package](nutrivision/) |
| CPU pilot | Real Food-101 acquisition, four pretrained architectures, resumable runs | [Fresh benchmark](research/fresh_benchmark/README.md), [benchmark code](research/fresh_benchmark/benchmark.py) |
| Phase 2 | Frozen features, nested label counts, linear/ridge heads, adaptation and development-only selection | [Phase 2 guide](research/phase2/README.md), [training](research/phase2/train_cached.py), [selection](research/phase2/select.py) |
| Phase 3 | Freeze the selected candidate, reserved and external evaluation, seven stress conditions, exploratory LoRA/adapter fits | [Phase 3 guide](research/phase3/README.md), [frozen evaluation](research/phase3/evaluate.py), [consolidated report](docs/Consolidated_Research_Report.md) |
| Phase 4 | Capture-session separation, six fixed rejection rules, region recipes, 18 matched adaptation fits and six exploratory LoRA-rank fits, 23 stress conditions | [Phase 4 guide](research/phase4/README.md), [inference](research/phase4/infer.py), [selection](research/phase4/select.py), [adaptation](research/phase4/adapt.py), [metrics](research/phase4/metrics.py) |
| Application and verification | Model/geometry integrity, FastAPI, browser and wheel checks, service retries, barcode checks | [API](nutrivision/api.py), [feature inference](nutrivision/feature_inference.py), [validation](technical_handoff/FINAL_VALIDATION_REPORT.md) |

The current model is a frozen DINOv2 ViT-S/14 encoder with a learned linear head, temperature calibration and class-prototype cosine rejection. Selection was based on development evidence; later confirmation did not replace the policy. The external labels are weak source-supported annotations rather than independent expert ground truth.

![Adaptation across seeds](research/results/phase4_v1/figures/adaptation_seeds_and_trajectories.png)

## Reproduce, inspect and run

**Start with the evidence.** Clone with authorized access, install JupyterLab, NumPy, pandas, Matplotlib and ipywidgets, then open the [research walkthrough](RESEARCH_WALKTHROUGH.ipynb). The [executed notebook](research/phase4/CPU_Validation.ipynb) contains historical populated results. Inspect [Phase 4 evidence](research/results/phase4_v1/) without retraining.

**Reanalyze the archived results.** Read the [installation and reconstruction guide](technical_handoff/REPRODUCIBILITY.md). After installing the documented compatible environment, the Phase 4 guide describes the evidence verification and reporting commands:

```sh
python -m research.phase4.verify_release
python -m research.phase4.figures
python -m research.phase4.notebook
```

The last two commands generate reports/figures; use a disposable copy rather than overwriting the frozen release.

**Train or recover the model.** Follow the relevant phase guides in order, using the authorized Food-101 files, local image manifests, official pretrained encoder and preserved checkpoint/cache directories. New acquisition is a new study, not a reproduction of the original external cohort. Do not use confirmation for fitting thresholds.

**Launch the application.** Use the selected reconstructed author bundle and the [Phase 4 server instructions](research/phase4/README.md), with the trusted policy hash as appropriate. Prior HTTP/browser checks and clean installed-wheel reconstruction are documented in the [validation report](technical_handoff/FINAL_VALIDATION_REPORT.md). The Docker runtime was not available.

## Research documentation

[Data card](docs/Phase4_Dataset_Card.md) · [Model card](docs/Phase4_Model_Card.md) · [Original protocol](docs/Research_Protocol.md) · [Reproduction](REPRODUCIBILITY.md) · [Limitations](technical_handoff/RESEARCH_LIMITATIONS.md) · [Contributions](technical_handoff/CONTRIBUTION_RECORD.md)

Unpublished work; ten-class task, no clinical nutrition claim. Raw external photos and full recovery weights are not distributed. No universal robustness or architecture novelty is established.

## Evidence verification

[Full-table numerical reanalysis](EVIDENCE_REANALYSIS.json) · [Source screening inventory](review/source_inventory/README.md) · [Run the source and notebook validation](RESEARCH_EXECUTION.md). The audit distinguishes recalculation from fresh training and records failure states explicitly.
