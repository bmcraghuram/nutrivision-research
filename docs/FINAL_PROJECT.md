# NutriVision final project version 3

This is the runnable successor to the original Streamlit script, not just a documentation archive. The original is preserved in `original/NutriVision_original.py`. The final application is `nutrivision/api.py`; the final model pipeline is `nutrivision/inference.py`. Evaluation runs that same pipeline.

## What changed from your original code

| Original script | Final project |
| --- | --- |
| MobileNetV2 ImageNet label | Food-specific EfficientNetV2B0 logits and fixed class order |
| One top label | Full probabilities, top five, entropy, confidence and abstention |
| No trained artifact identity | Model and calibration hashes checked against a frozen policy |
| Streamlit request and model code together | FastAPI API, browser interface, separate training and evaluation modules |
| First product search match | Explicit product selection and product-record nutrient basis |
| Barcode decoder in the script | Optional image barcode endpoint plus manual barcode entry |
| No held-out evaluation workflow | Manifest-driven evaluation with predictions, metrics, class results, confusion matrix, reliability and uncertainty intervals |
| No link between evaluation and deployed behavior | App and evaluator call the same `ModelService.predict` method and export the same policy hash |

## Final model decision

The default final policy is full-image inference. Averaging full and center-crop probabilities remains available as an experimental policy, bound to your recorded development thresholds. The fresh evaluation did not establish a reliability gain, so averaging is not declared the final improved model.

The included trained model is the recovered historical seed 42, SHA-256 beginning `53f04a3b`. It is provided so this application can actually load trained weights immediately. Your later three models are on your computer. The later seed 42 begins `3c675f5b`. They must not be overwritten with this older model. Version 3 changes the software workflow; it does not claim new learned weights or new accuracy.

## How to run on Windows

1. Extract the ZIP. Open PowerShell inside the extracted `NutriVision_Final_Project` folder, where `pyproject.toml` is located.
2. Use an environment compatible with your trained artifacts. For the included historical model, this project was checked with Python 3.12 and TensorFlow CPU 2.21.0 on Linux. The exact check environment is recorded in `reference/requirements-verified-linux.lock`. Windows compatibility is not inferred from that Linux lock. Your later working Windows environment should be preserved.
3. Install and start:

```powershell
python -m pip install -e ".[ml,dev]"
nutrivision doctor
nutrivision serve
```

Open **http://127.0.0.1:8000**. The included historical model is selected by default. Open `/docs` for API endpoints. You do not need to retrain it to test the application.

Optional new environment for the included model:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ml,dev]"
```

If PowerShell activation is restricted, run `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\nutrivision.exe` directly. `.env.example` is an example, not an automatically loaded configuration.

## Use your later model as the final application model

Create a new policy file using the previously frozen **full-image** development threshold. This command does not fit a threshold. It verifies the exact model and calibration bytes against `reference/frozen_followup.json`.

```powershell
python -m nutrivision.policy --run "C:\Users\RR\Downloads\NT\runs\pilot_seed42" --followup reference/frozen_followup.json --seed 42 --method full --output policies/final_full_seed42.json
$env:NUTRIVISION_RUN="C:\Users\RR\Downloads\NT\runs\pilot_seed42"
$env:NUTRIVISION_POLICY=(Resolve-Path policies/final_full_seed42.json).Path
nutrivision serve
```

If the hash check fails, keep the existing files and resolve which model/calibration pair produced the stored experiment. Do not disable the guard. Restart the service after changing its environment variables. For seeds 43 and 44, change both the run path and seed. Using a different model or a different threshold creates a different policy identity.

## Evaluate exactly what the final application runs

Evaluation is performed locally through the CLI or `notebooks/NutriVision_Final_Project.ipynb`. The web interface displays completed reports; it does not train models or fit thresholds in a request.

Example using your later seed 42 and its frozen full-image policy:

```powershell
nutrivision evaluate --run "C:\Users\RR\Downloads\NT\runs\pilot_seed42" --policy policies/final_full_seed42.json --manifest "C:\Users\RR\Downloads\NT\data\food101_rejection_v1\manifest.csv" --split test --output evaluation/final_full_seed42_test --bootstrap 1000
```

Example using the included historical model and your original pilot images:

```powershell
nutrivision evaluate --run runs/historical_seed42 --manifest "C:\Users\RR\Downloads\NT\data\food101_pilot\manifest.csv" --split test --output evaluation/historical_seed42_test --bootstrap 1000
```

For the fresh sample, use `--split fresh_test`. If its latest verified manifest is inside `manifest_checkpoints`, pass that CSV **and** `--data-root "C:\Users\RR\Downloads\NT\data\food101_fresh_confirmation_v1"`, because image paths are relative to the dataset folder. Retain the checkpoint completion marker. The earlier repaired fresh notebook remains the tool for downloading/resuming that dataset; this project consumes completed images and manifests.

Each output folder contains:

- `predictions.csv`: sample IDs, classes, hashes, all probabilities and decisions.
- `report.json`: metrics, class results, confusion matrix, reliability bins and diagnostic risk coverage values.
- `report.html`: readable report, available in the app's Model evaluation section.
- `policy.json`: the exact inference policy used.
- `STATUS.json`: completed or failed status. Failed runs are not displayed as completed evaluations.

Output folders must be new. Model, calibration, policy, manifest and image bytes are checked for changes during evaluation. Input paths must remain inside the declared data root. Known/unknown status is derived from the model class registry and checked against any `is_id` column. Duplicate IDs, duplicate test image bytes, checksums and recorded training/calibration/validation overlap are checked. These checks do not establish independence of related photographs or absence of pretraining overlap.

The bootstrap resamples images within source class for one fixed model. It does not estimate uncertainty across trained models. Evaluating the already inspected test or fresh sample documents the final implementation; it does not turn those images into a new untouched confirmation set. No test threshold fitting is performed.

## Train a genuinely new model

Use the training section of the notebook or:

```powershell
python -m nutrivision.train "C:\Users\RR\Downloads\NT\data\food101_pilot\manifest.csv" --output runs/final_new_seed42 --seed 42 --head-epochs 5 --fine-epochs 15 --batch-size 16
```

This creates new weights, calibration, frozen full-image policy, logs and test exports. Training uses the same clean-image decoding and resizing helpers as inference. Augmentations operate during training only. New weights must be evaluated separately; historical results cannot be attached to them. The existing training manifest must contain train, calibration, validation and test splits with the required classes. `--random-weights` exists only for synthetic execution tests.

## Nutrition and optical barcode setup

Product lookup remains separate from dish classification:

```powershell
$env:OFF_USER_AGENT="NutriVisionResearch/3.0 YOUR_EMAIL_OR_PROJECT_URL"
```

For optical barcode uploads, install `python -m pip install -e ".[barcode]"` and the ZBar runtime required by pyzbar on your platform. If it is unavailable, the app gives a setup message and manual barcode entry still works. Decoded codes require explicit selection. Nutrition values come from the selected product record; no portion size or photograph-based calorie estimation is implemented.

## Explain the final project

“I developed NutriVision from a Streamlit prototype into a modular food-vision application. The final application uses a food-trained classifier, confidence calibration and an explicit acceptance policy. I built evaluation around the same inference pipeline used by the application, so each reported prediction can be traced to the model and policy that produced it. I also studied alternative rejection scores and view averaging; the fresh evaluation did not establish a reliability improvement, so full-image inference remains the default.”

The engineering contribution is integration, artifact traceability and a consistent evaluation workflow. A larger interface is not a new scientific algorithm. The earlier experiments and their limitations remain unchanged.

## Checks completed for version 3

Twenty unit/API/data and pipeline contract tests passed. A synthetic TensorFlow test exercised both training stages, calibration, policy creation, serialization, API inference, Grad-CAM and mismatch rejection. The included recovered trained model loaded successfully; actual API probabilities and evaluator exports matched exactly on a technical fixture. JavaScript syntax was checked. These technical fixtures are not accuracy measurements. Optical decoding with a real barcode, live product lookup, browser layout and a Docker build were not validated in this revision.

Run checks locally with `python -m unittest discover -s tests -v`. Optional synthetic integration check: `python -m tests.smoke_training`.