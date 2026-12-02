# NutriVision: within-class food-composition analysis

## Finding

Known-food accuracy is lower for the images tagged with substantial side foods within 7 of 10 classes. Two classes are unchanged and apple pie goes in the opposite direction. Equal weighting of classes yields 93.8% accuracy for images without obvious separate side foods and 71.9% with side foods, a descriptive difference of -21.9 percentage points.

The exploratory image-bootstrap interval for this difference is [-31.9, -11.8] percentage points. It is conditional on these 10 classes, the reviewed tags and observed group sizes; it does not establish that side foods caused mistakes or predict performance on a new dataset. It also does not measure method-selection or annotation uncertainty.

## Data and measurement

This analysis uses 200 known final-test images (20/class) and their three saved seed predictions. Images, not seed-image pairs, are the bootstrap unit. The side-food tag records substantial separate/competing components; absence means no obvious separate side food at screening resolution, not a perfectly segmented single food. Original primary labels remain unchanged. This is a post hoc exploratory analysis of a completed final test.

## Within-class accuracy

| Class | No side food n | Accuracy | Side food n | Accuracy | Difference (pp) |
| --- | --- | --- | --- | --- | --- |
| apple_pie | 9 | 70.4% | 11 | 84.8% | +14.5 |
| caesar_salad | 14 | 100.0% | 6 | 55.6% | -44.4 |
| chicken_curry | 11 | 93.9% | 9 | 55.6% | -38.4 |
| french_fries | 16 | 100.0% | 4 | 100.0% | +0.0 |
| hamburger | 4 | 100.0% | 16 | 100.0% | +0.0 |
| ice_cream | 11 | 90.9% | 9 | 55.6% | -35.4 |
| omelette | 5 | 100.0% | 15 | 71.1% | -28.9 |
| pizza | 17 | 90.2% | 3 | 33.3% | -56.9 |
| spaghetti_bolognese | 15 | 100.0% | 5 | 80.0% | -20.0 |
| sushi | 14 | 92.9% | 6 | 83.3% | -9.5 |

Three cells have fewer than five images: pizza with side foods (n=3), French fries with side foods (n=4), and hamburger without side foods (n=4). Treat pizza's large apparent drop cautiously. Other groups also remain small.

The strongest descriptive patterns with at least five images per group are Caesar salad, chicken curry, ice cream and omelette. Apple pie counters a universal composition hypothesis: its side-food group is more accurate. No classes were selected or relabeled to improve the primary metric.

## Accepted-prediction reliability

| Class | Group | n | Probability coverage | Probability accepted error | Feature coverage | Feature accepted error |
| --- | --- | --- | --- | --- | --- | --- |
| caesar_salad | No side food | 14 | 100.0% | 0.0% | 100.0% | 0.0% |
| caesar_salad | Side food | 6 | 38.9% | 55.6% | 100.0% | 44.4% |
| chicken_curry | No side food | 11 | 78.8% | 0.0% | 81.8% | 0.0% |
| chicken_curry | Side food | 9 | 40.7% | 27.8% | 81.5% | 55.4% |
| ice_cream | No side food | 11 | 93.9% | 9.7% | 72.7% | 0.0% |
| ice_cream | Side food | 9 | 51.9% | 29.0% | 55.6% | 26.1% |
| omelette | No side food | 5 | 80.0% | 0.0% | 100.0% | 0.0% |
| omelette | Side food | 15 | 51.1% | 9.7% | 100.0% | 28.9% |

Errors are calculated within accepted predictions, then averaged over seeds; they must be read with coverage. The class-specific acceptance counts and mistake counts are retained in within_class_metrics.csv. Feature distance often accepts a larger share of mixed plates but also more incorrect predictions. This is consistent with the aggregate trade-off, not proof of a superior or inferior detector at every coverage.

## Label sensitivity (secondary, post hoc)

Removing the one likely pizza-label mismatch leaves a class-weighted difference of -20.2 percentage points. Also excluding visually uncertain known labels leaves -18.2 percentage points. These filters use subjective review of the same final-test images and are sensitivity descriptions only; they do not replace the unchanged primary evaluation. They can change group composition and sample size.

## What this resolves

The overall association is not explained solely by which food classes happen to have side foods: a within-class association remains in several classes. It is still compatible with other explanations, including more occlusion, harder crops, lighting, recipe presentation and hidden main foods. Tags were recorded after predictions were visible, so observer bias is possible. The small sample does not support causal conclusions, population estimates or a separate significance claim for every class.

## Next experiment

1. Annotate the existing development images using a fixed rubric, preferably without displaying predictions. Include visible main-food fraction, separate side foods, occlusion and image quality as distinct tags.
2. Choose one intervention using development data only. A possible hypothesis is that identifying a main-food region reduces incorrect accepted predictions on mixed plates, while retaining acceptable known-food coverage. The review does not establish that cropping will work.
3. Specify crop selection, hyperparameters and acceptance policy before final testing. Do not use known class labels to choose crops at inference. Include an unchanged full-image baseline and report OOD acceptance as well as accepted-known error.
4. Reserve fresh images/groups for final evaluation. Reuse the three frozen model weights if the intervention is post-processing; keep score or threshold selection on development data.

No additional training or score-threshold tuning was performed here. The immediate missing input for further annotation is the development-image ZIP; the test-image review is already complete.

## Reproduction

Run `python analyze_within_class.py image_review_completed.csv OUTPUT_FOLDER` with NumPy installed. The script produces metrics, summary and this report without loading models or changing the input CSV. Bootstrap seed 20261006, 2000 replicates.
