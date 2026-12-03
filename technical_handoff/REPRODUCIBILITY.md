# Reproduction and backup commands

Run from a repository checkout. Use Python>=3.12; author verification used Python3.14.8/Windows and torch2.15 CPU. Install the recorded dependencies, then validate:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -e '.[benchmark,dev,barcode-cv,validation]'
.venv/Scripts/python -m pip check
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m unittest discover -s research/fresh_benchmark -p 'test_*.py' -v
node --check nutrivision/web/app.js
.venv/Scripts/python -m research.phase4.verify_release
```

Offline numerical verification needs committed compact predictions/head/geometry, not source photos or full model downloads. Historical Phase2 and Phase3 reanalysis commands remain available and preserve old evidence. The original pilot verifier now accepts `--scratch` and `--output` so a fresh recomputation does not overwrite old checks.

For model reconstruction, use the pinned official encoder plus published Phase2 learned head/geometry:

```powershell
New-Item -ItemType Directory -Force data/pretrained | Out-Null
$env:TORCH_HOME=(Resolve-Path data/pretrained).Path
python -m research.phase2.reconstruct --output runs/reconstructed_selected
$env:NUTRIVISION_RUN='runs/reconstructed_selected'
python -m research.phase4.server
```

Default Phase4 author launch uses `runs/phase2_v1/deployment` and pins its trusted metadata hash. For a reconstructed bundle, set `NUTRIVISION_EXPECTED_POLICY_SHA256` to its own trusted metadata SHA256 if pinning is desired. Serialization/deployment digests can differ while numerical tensors/policy match; retain reconstruction provenance. Offline operation requires pretrained code/weights to be cached; `NUTRIVISION_OFFLINE=1` disables external nutrition calls, not local classification. Set `OFF_USER_AGENT` for genuine nutrition requests.

The executable CPU-validation notebook reads real committed artifacts and reruns numerical checks; it does not fabricate or retrain missing experiments. See `research/phase4/README.md` for acquisition/review/sealing, inference, adaptation, robustness and analysis commands. Do not rerun blinded annotation decisions over a sealed cohort or tune on inspected confirmation. A fresh live Commons search is a new acquisition, not exact historical reproduction.

Large raw photos, prefix banks, full selected/last checkpoint and optimizer/RNG states remain under ignored data/runs directories. Back up those directories to independent storage, together with the checkpoint registry. Compact frozen/LoRA/adapter tensors are versioned; full partial/progressive/discriminative recovery weights are local. Epoch recovery was actually exercised; no bitwise uninterrupted-control guarantee is claimed. Preserve all prior phase directories and commits.

Dockerfile uses CPU PyTorch and the selected schema2 application, with model and pretrained-cache volumes required. No Docker executable/engine was available, so build/run are unverified. The manual GitHub workflow requires an owner-managed `nutrivision-cpu` runner and does not provision one or consume hosted minutes. Keep the repository private.
