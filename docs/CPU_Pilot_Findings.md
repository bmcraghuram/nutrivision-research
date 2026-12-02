# Interpretation of the executed CPU study

These findings concern the newly trained, ten-class Food-101 **development pilot**. Each run used 100 training images, 100 known validation images, 100 known calibration images and 50 unfamiliar development images. Twelve baseline runs and six matched EfficientNetV2-S ablations completed. Each received one head epoch and one fine-tuning epoch. No final test predictions or final winner selection occurred. See the [research report](CPU_Pilot_Research_Report.md) for all point estimates and seed SDs.

## Classification and rejection answer different questions

Mean validation macro-F1 across three seeds was 0.5939 for EfficientNetV2-S, 0.6475 for ConvNeXt-Tiny, 0.7074 for Swin-Tiny and 0.7001 for DINOv2. These are validation-selected checkpoint results on a tiny, already inspected sample, not full-budget architecture rankings.

DINOv2 averaged 72.0% known accuracy and 72.7% unfamiliar acceptance at 82.7% known coverage. Swin averaged 73.3% accuracy and 54.7% unfamiliar acceptance at 83.7% known coverage. Accepted-known error remained about 20% for both. Useful classification point estimates coexist with substantial rejection failures. No pilot model qualifies for final deployment.

The paired, class-stratified image bootstrap gives Swin minus EfficientNet macro-F1 +0.1135, conditional 95% interval [0.0605, 0.1649]. DINOv2 minus EfficientNet unfamiliar acceptance is +0.1333, interval [0.0465, 0.2200]. Each draw keeps the three predictions for an image together. These descriptive intervals condition on fixed models, policies and classes, including checkpoint selection using the same validation images. They omit training-population and capture-cluster uncertainty and have no multiplicity correction. They do not select the final model. [Exact comparisons](../research/results/cpu_pilot/baseline/development_paired_bootstrap.json).

## Fine-tuning did not uniformly help

All three EfficientNetV2-S and all three DINOv2 baseline runs lost validation macro-F1 after their fine-tuning epoch. All three ConvNeXt and Swin baseline runs improved. Across baseline and ablation runs, 11 of 18 selected checkpoints came from the head stage. Every fine-tuning optimization was actually executed and its final recovery state retained; the selected head checkpoints preserve the frozen pretrained backbone.

This is evidence about this small-data recipe and short budget. It does not isolate a mechanism or show that full fine-tuning is generally inferior. BatchNorm adaptation is one possible EfficientNet-specific follow-up; DINOv2's decline shows that BatchNorm alone cannot explain all declines. Learning rate, representation changes, augmentation and limited data also require controlled investigation. [Per-run trajectories](../research/results/cpu_pilot/phase_outcomes.json).

Removing augmentation increased mean selected macro-F1 by only 0.0105 while decreasing accuracy from 0.6267 to 0.6100 and increasing accepted-known error from 0.2940 to 0.3222. Removing label smoothing reduced macro-F1 by 0.0114 and increased unfamiliar acceptance from 0.5933 to 0.6200. These mixed, small-sample point differences do not justify promoting either variant. Baseline seeds had distinct initial heads; each ablation used its paired baseline seed's identical initial head with fresh optimization. [Initialization checks](../research/results/cpu_pilot/initialization_checks.json).

## Calibration improved a proper score without solving rejection

Mean known validation NLL before/after temperature scaling was:

| Architecture | Raw NLL | Calibrated NLL |
| --- | ---: | ---: |
| EfficientNetV2-S | 1.8677 | 1.1883 |
| ConvNeXt-Tiny | 1.5818 | 1.0272 |
| Swin-Tiny | 1.4221 | 0.9307 |
| DINOv2 | 1.0221 | 0.9709 |

Temperature uses known calibration images only. DINOv2 seed 43 illustrates a weak transfer result: NLL difference -0.0183, paired image interval [-0.0420, +0.0047]. Calibration benefit is neither uniform in magnitude nor a guarantee of unfamiliar rejection.

An exploratory, post-start calibration bootstrap refit temperature and threshold in 100 class-stratified calibration samples. For EfficientNet seed 42, conditional known-coverage intervals ranged from 75% to 89% and unfamiliar acceptance from 50% to 70%, with model and validation images fixed. These quantify one source of policy sensitivity; they are not joint training/image/policy intervals. [Full calibration diagnostics](../research/results/cpu_pilot/baseline/development_analysis.json).

Fixed-score ablations also show trade-offs. EfficientNet inverse entropy reduced mean unfamiliar acceptance from 0.5933 to 0.5533, with lower known coverage (0.8167 to 0.8033) and higher accepted-known error (0.2940 to 0.3065). For Swin, inverse entropy increased unfamiliar acceptance to 0.6000. ConvNeXt negative energy reduced unfamiliar acceptance to 0.5467 while increasing accepted-known error to 0.2800. No score dominates these endpoints, and no new score is selected. [Scoring results](../research/results/cpu_pilot/baseline/development_ablation.csv).

## Systematic and visual failure analysis

Apple pie was the lowest-accuracy known class for every baseline architecture: mean recall 0.2333, 0.3000, 0.2000 and 0.3667 for EfficientNet, ConvNeXt, Swin and DINOv2 respectively. Each category contains ten validation photographs shared across seeds, not thirty independent images. DINOv2 accepted 86.7% of the ten unfamiliar churros photographs on average across seeds and 80.0% of the ten caprese photographs. Class-specific rates have very small denominators.

AI-assisted visual screening inspected 16 model/image pairs representing **13 unique photographs**, using the two highest-confidence known mistakes and two highest-confidence unfamiliar acceptances per architecture, seed 42 only. Labels and predictions were visible, and inspection used contact-sheet thumbnails. This is a post-outcome convenience review, not independent human annotation or a prevalence estimate. Original labels and predictions remain unchanged. The complete ranked review CSVs retain blank fields for images not inspected. [Completed screening notes](../research/results/cpu_pilot/visual_review_completed.json).

- `apple_pie/960233.jpg` visibly contains pie and a separate scoop of ice cream. EfficientNet and Swin selected ice cream with probabilities 0.930 and 0.839. Competing foods are visible, but the model's causal feature use is unknown.
- ConvNeXt and Swin both called `chicken_curry/775349.jpg` Caesar salad, with probabilities 0.788 and 0.843. The photograph contains meat, green vegetables and sauce; this shared error warrants investigation without assuming a color-based mechanism.
- DINOv2 called a visually clear-looking spaghetti plate ice cream and a sushi platter pizza. Composition ambiguity alone does not explain every observed failure.
- Two unfamiliar churros photographs were accepted as French fries with probabilities 0.904 and 0.900. Elongated fried-food shape suggests a testable similarity hypothesis, not a demonstrated causal explanation.
- The wrapped pastries in `apple_pie/3192774.jpg` are difficult to identify confidently at thumbnail resolution. This is recorded as uncertainty, not a corrected label.

Future visual studies should use a fixed, preferably blinded rubric on independent development images, preserve capture groups, and compare a specified intervention before final testing. Contact-sheet photographs remain local under `runs/`; no third-party image sheet is committed.

## Application checks and remaining work

Eight real HTTP prediction checks exercised the four seed-42 architecture checkpoints on one known and one unfamiliar validation photograph each, reusing the same two photographs across architectures. All returned HTTP 200; probabilities agreed with saved benchmark outputs within maximum absolute difference 0.000001247, and acceptance decisions matched. This verifies inference/preprocessing/policy consistency for those inputs; it is not an application accuracy estimate. The instances were temporary pilot checks, not final-winner deployment. [Integration evidence](../research/results/cpu_pilot/real_application_check.json).

All 27 software tests, compilation and JavaScript syntax checks passed. Live nutrition lookup, optical barcode runtime, browser automation, CUDA execution and a full selected-model deployment remain unverified here. Historical missing raw predictions and weights have not been recovered or recreated.

The available machine has an i7-8550U, integrated Intel UHD 620 graphics and approximately 16 GB RAM. The nominal primary benchmark requires 1.44 million training-image exposures before screening, versus 2,400 baseline pilot exposures, plus its larger validation/calibration/development evaluations. The full 5+15-epoch, four-architecture, three-seed study was not executed in this session. Final test evaluation and validation-first final model selection/deployment remain pending. No paid compute was provisioned. Actual checkpoints, recovery state and prediction arrays are retained locally with [committed hashes](../research/results/cpu_pilot/artifact_manifest.json).

The 36 compact prediction arrays were copied into the versioned result bundle and verified against their original hashes. A separate reanalysis using that bundle alone reproduced the baseline analysis JSON, ablation CSV, paired bootstrap JSON and model-comparison CSV byte for byte. [Reanalysis verification](../research/results/cpu_pilot/published_reanalysis_check.json).
