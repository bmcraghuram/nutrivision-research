# NutriVision rejection experiment and error analysis

Prepared 6 October 2026. This report describes the uploaded local three-seed experiment, not the originally packaged seed 42 model. No image inspection or new training was performed.

## Research question

Can confidence, logit energy, or similarity to training-class feature means distinguish familiar food classes from unfamiliar classes, while retaining useful known-food predictions?

## Design

The pinned Food-101 mirror revision is 83488de741c1bd1ce27aa6a2b33e19c7bdf92ca9. The extension manifest contains 900 images: 200 known development, 250 unknown development, 200 known final test, and 250 unknown final test. Development and test unfamiliar classes are disjoint. All three seeds share the same 450 test images; they are not 1,350 independent image observations.

Known development images came from the official training source and known final-test images from the official test source under the notebook protocol. Original pilot training images alone formed class feature means. Stored hash fields contain no repeats across the extension. Hashes cannot validate unseen image bytes; perceptual duplicate screening was declared by the downloader but was not independently rerun here.

Methods were calibrated maximum softmax probability, negative logit energy with T=1, and maximum cosine similarity to normalized class feature means. Thresholds retained 80% of known development images. Feature distance was selected as the better of the two alternatives; the rule did not require beating probability. Development mean unknown acceptance: probability 30.4%, feature distance 31.1%, energy 36.8%. Probability also had lower accepted-known error (5.2% versus 9.0% for feature distance). The alternative was a comparator, not an established upgrade.

## Frozen final-test results

| Metric (mean across three seeds) | Probability baseline | Feature distance |
| --- | --- | --- |
| Known-food accuracy | 86.2% | 86.2% |
| Known-food acceptance | 77.5% | 88.5% |
| Unfamiliar-food acceptance | 38.1% | 45.7% |
| Error among accepted known images | 6.0% | 11.1% |

Mean AUROC was 0.810 for probability and 0.831 for feature distance. Each reported per-seed paired AUROC 95% interval includes zero difference. This does not establish a reliable AUROC improvement. Bootstrap intervals assume independent images; class and capture clustering were not accounted for. They condition on the chosen development policy and do not measure policy-selection uncertainty.

The methods achieved different final known-food coverage despite the same development target. The higher feature-distance unfamiliar acceptance at this operating point must be read with its higher known coverage. Classification accuracy is identical because the classifier predictions are unchanged.

## Class-specific unfamiliar-food failures

| Unfamiliar class (50 images each) | Probability acceptance | Feature-distance acceptance |
| --- | --- | --- |
| bibimbap | 25.3% | 50.7% |
| ceviche | 60.0% | 76.7% |
| gnocchi | 34.7% | 63.3% |
| mussels | 30.0% | 33.3% |
| panna_cotta | 40.7% | 4.7% |

Ceviche is the most frequently accepted unfamiliar class for both scores. Feature distance rejects panna cotta much more effectively, but accepts more bibimbap, ceviche and gnocchi. These are numerical patterns, not visual or causal explanations. Every unknown class has just 50 images.

Probability accepts 64 of 250 unfamiliar images under all three seeds; feature distance accepts 102. Probability repeatedly accepts 7 incorrect known-food images under all seeds; feature distance repeatedly accepts 14.

## Known-class errors

| Known class | Mean accuracy | Same images wrong in all three seeds |
| --- | --- | --- |
| ice_cream | 75.0% | 5 |
| chicken_curry | 76.7% | 2 |
| apple_pie | 78.3% | 3 |
| omelette | 78.3% | 4 |
| pizza | 81.7% | 3 |
| caesar_salad | 86.7% | 2 |
| sushi | 90.0% | 1 |
| spaghetti_bolognese | 95.0% | 1 |
| french_fries | 100.0% | 0 |
| hamburger | 100.0% | 0 |

These results identify images to inspect. They do not show whether the error comes from labeling, image quality, semantic similarity, or learned features.

## Exploratory coverage diagnostic — not a new tested policy

For diagnosis only, thresholds were computed from known final-test scores to make each score accept exactly 80% of known test images. This uses final-test labels and must never be presented as a prospective deployment policy, a frozen primary result, or proof that a tuned method generalizes.

| Exploratory diagnostic at 80% test coverage | Probability | Feature distance |
| --- | --- | --- |
| Unfamiliar acceptance | 43.1% | 31.7% |
| Accepted known-prediction error | 6.7% | 11.7% |

At the same diagnostic coverage, feature distance accepts fewer unfamiliar foods, but it still accepts more incorrect known predictions. This changes the interpretation: score ranking has useful class-dependent information, while development-to-test threshold transfer and prediction reliability need separate study. The higher unknown acceptance at the original operating point does not imply universally worse OOD separation.

## Integrity and practical limits

The uploaded manifest matches the frozen manifest hash. The uploaded frozen policy matches the hash in the final report. NPZ truths and known/unknown masks align with test rows in manifest order; scores are finite and valid. Recomputed point metrics match the final report. NPZ files lack sample IDs; a permutation within one class cannot be ruled out from labels alone. Future exports should include sample IDs and image hashes.

Model weights, registries, image bytes and development NPZ files were not supplied. Their stored hashes and execution chronology cannot be independently verified. The local seed 42 model-file hash differs from the earlier packaged seed 42 artifact; retraining or re-saving must be clarified before combining those histories. The report records Python 3.14.8, TensorFlow 2.22.0-rc0, and NumPy 2.4.4; preserve this environment with the experiment.

This remains a small same-domain food pilot. ImageNet pretraining overlap is unaudited. There is no nonfood evaluation, portion/nutrition estimation, or explanation-faithfulness experiment. No new-method novelty is claimed.

## Image review and follow-up

Use image_review.csv and Review_Failures.ipynb with your existing local image folder. Priority 1 includes unfamiliar images accepted by probability under all seeds and known images incorrectly accepted by probability under all seeds. Priority 2 includes additional persistent feature-distance failures. Review images to record ambiguous labels, multiple foods, crop/quality issues, and notes. Preserve original labels and frozen outputs; any corrections create a new explicitly versioned analysis.

First inspect ceviche and gnocchi unfamiliar acceptance, persistent ice-cream/omelette errors, and the disagreement between the two methods on panna cotta. Then form one specific hypothesis from that review. A useful possible direction is whether development threshold transfer can be improved while limiting accepted-known error; this is a future question, not an established solution. Any follow-up should choose methods and operating constraints on development data and reserve fresh class/image groups for final evaluation. Do not optimize this final test repeatedly.

For PhD materials, describe this as a reproducible comparison of established rejection scores with three training seeds and a documented negative operating-point result. The concrete contribution is measurement and analysis, not proof of a novel reliable detector.

## Reproducing the audit

Place manifest.csv, frozen_development.json, rejection_report.json and all three test_seed*.npz files in one input folder. Run `python analyze.py INPUT_FOLDER OUTPUT_FOLDER` with NumPy installed. The script performs no training, changes no input files, and does not load pickled NumPy objects.
