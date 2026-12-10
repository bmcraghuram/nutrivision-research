# NutriVision | Reliable visual recognition under distribution shift

**[Interactive research walkthrough](RESEARCH_WALKTHROUGH.ipynb)** — Start here for the scientific question, experimental design, step-by-step executable cells, result comparisons and interpretation. Open locally in JupyterLab to run the interactive controls. The notebook reanalyzes archived evidence; the original training and validation records remain authoritative.


**Research focus:** Computer vision, pretrained representations, selective prediction and calibration.

## 1. Research question
When should a food recognition model abstain, and how does adaptation of pretrained visual representations affect reliability on unfamiliar classes and independently sourced images?

## 2. Experimental design
The study uses ten known food categories, with unfamiliar food and nonfood images evaluated separately. Frozen EfficientNetV2, ConvNeXt, Swin and DINOv2 representations and bounded adaptation approaches are compared using development data. The selected DINOv2 ViT-S/14 linear head and class-prototype cosine rejection policy are frozen before the separate external confirmation.

## 3. Methodology
1. Acquire authorized images and verify provenance, labels, splits and duplicate screening.
2. Extract pretrained features and train matched lightweight readouts.
3. Compare validation accuracy, macro-F1, calibration and rejection scores.
4. Freeze model, calibration and threshold using development evidence.
5. Evaluate reserved official images, separately sourced photos and paired image degradations.
6. Analyze errors, coverage, unknown acceptance and adaptation failures; preserve predictions and model artifacts.

## 4. Key results

| Evaluation | Known accuracy | Known coverage | Accepted-known error |
| --- | ---: | ---: | ---: |
| Reserved official evaluation (2,498 known) | 97.60% | 82.55% | 1.07% |
| Phase 4 external confirmation (75 known) | 76.00% | 58.67% | 13.64% |

Phase 4 confirmation also contains 60 unfamiliar food images and 21 nonfood images: 9/60 and 0/21 were accepted, respectively. The official split has historical exposure; external convenience samples are small and labels lack independent expert adjudication. Adaptation gains did not establish a superior replacement. This is not a clinical nutrition tool.

## 5. Reproduce and inspect
1. Clone the private repository with authorized access.
2. Read the [CPU implementation and reproduction guide](research/phase4/README.md) and [reproducibility record](REPRODUCIBILITY.md).
3. Inspect the [executed notebook](research/phase4/CPU_Validation.ipynb) and [Phase 4 predictions, figures and logs](research/results/phase4_v1) without retraining frozen experiments.
4. Reconstruct the candidate using the documented official encoder and compact learned tensors; large raw datasets/checkpoints require separate authorized local copies.
5. Follow the run-specific application instructions; compare outputs with the saved [validation report](technical_handoff/FINAL_VALIDATION_REPORT.md). The recorded local HTTP/browser checks passed; Docker was unavailable.

## 6. Evidence and limitations
[Technical summary](technical_handoff/PROJECT_SUMMARY.md) · [Research limitations](technical_handoff/RESEARCH_LIMITATIONS.md) · [Release checklist](technical_handoff/RELEASE_CHECKLIST.md) · [Contribution record](technical_handoff/CONTRIBUTION_RECORD.md).

Unpublished empirical study; no new architecture or universal robustness claim. Contribution and development assistance are documented in the contribution record. Repository remains private. Detailed historical phases and original documentation remain available in Git history.

