# NutriVision | Selective prediction and unfamiliar-food recognition

An independent research project investigating when a food image classifier should abstain rather than return a confident prediction.

## Research question
Does a fixed full-image/center-crop probability averaging policy improve accepted known-class error without compromising unfamiliar-class rejection?

## Motivation and project history
The original Streamlit prototype combined MobileNetV2, barcode decoding and Open Food Facts lookup. Generic ImageNet labels and uncalibrated confidence motivated a food-specific evaluation workflow. The historical extension uses EfficientNetV2 transfer learning, temperature calibration, confidence/energy/cosine-feature rejection baselines, failure analysis and a fixed view ablation. Nutrition lookup retrieves product records; it does not infer nutrient quantities from pixels.

## Historical evidence
A fixed fresh evaluation used 500 known and 500 unfamiliar Food-101 images, ten classes per group, three model seeds (42–44), and frozen method-specific thresholds. The primary endpoint was the mean per-seed accepted known-class error difference (averaging minus full image).

| Metric | Full | Averaged |
|---|---:|---:|
| Known accuracy | 87.53% | 88.40% |
| Known coverage | 78.40% | 78.80% |
| Accepted known error | 4.42% | 4.23% |
| Unknown acceptance | 36.00% | 37.20% |

Primary difference: -0.19 percentage points; paired class-stratified image bootstrap 95% interval [-0.93, +0.49] percentage points (5,000 replicates). The result does not establish reduced accepted error. The intervals are conditional on these classes, images and trained models, not uncertainty over retraining or class populations.

Source: [historical report](results/historical/fresh_report.json). These are recovered results, not independently rerun in this repository.

## Repository map
- [Original prototype](archive/original_streamlit.py) — historical source, not the recommended deployment.
- [Training](notebooks/NutriVision_ML_Training.ipynb)
- [Rejection study](notebooks/NutriVision_Rejection_Experiment.ipynb)
- [Fresh evaluation](notebooks/NutriVision_Fresh_Evaluation.ipynb)
- [Reproducibility](REPRODUCIBILITY.md)
- [Contribution and provenance](CONTRIBUTIONS.md)

## Reproduction status
The original local model checkpoints, pilot images, frozen policy/manifests and per-image prediction arrays are not all available in this repository. Do not interpret the recovered notebooks as a turnkey end-to-end release. The original API application is not yet recovered. No new numerical results are claimed.

## References
- Bossard et al. (2014), Food-101: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
- Tan and Le (2021), EfficientNetV2: https://proceedings.mlr.press/v139/tan21a.html
- Guo et al. (2017), calibration: https://proceedings.mlr.press/v70/guo17a.html
- Liu et al. (2020), energy-based OOD detection: https://arxiv.org/abs/2010.03759

Unpublished work; established methods are used as baselines, not claimed as novel algorithms. Dataset and model redistribution rights must be checked before making the repository public.
