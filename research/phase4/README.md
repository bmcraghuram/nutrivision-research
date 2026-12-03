# Phase 4 CPU technical release

This phase preserves the Phase 2 selected DINOv2 encoder/head and decision policy. Previously inspected official and Phase 3 external images are development/historical evidence. Newly acquired Commons images have blinded labels and a capture-session hash partition before inference. The development selection and original policy are frozen before the new confirmation outputs. See the protocol and exact execution status in `research/results/phase4_v1`; do not infer completion merely from the presence of a script.

`plan` seals the bounded design. `acquire` retrieves licensed, own-work, post-2023 files and screens the full Food-101 audit plus previous/current external candidates. `review` creates local contact sheets. `blinded_decisions` records the actual single AI-assisted review; `review --seal` refuses unreviewed/mismatched labels and verifies session separation. These are weak source-supported annotations, not independently adjudicated recipe or localization ground truth. No raw external photos are redistributed in Git.

`infer` caches full-image/four-corner-crop embeddings, head logits, all six rejection scores, normalized DINO patch/prototype similarities and a connected-component crop. `select` uses historical/new-development images only and freezes the region recipe and diagnostic temperature candidate. Confirmation inference requires that seal. Single-image inference remains the original served baseline; negative crop/patch results do not authorize changing test labels or thresholds.

`adapt` trains 18 matched warm-start cases: six methods x three optimization seeds, 250 training and 150 selection images, eight epochs and 380 previously inspected development-audit images. Every case starts with the same official encoder and already trained seed-42 head; these are not independently pretrained models. Exact outputs after frozen blocks 6/10 are cached; LoRA, adapters, partial and progressive adaptation reuse only unchanged prefixes. Discriminative learning rates update the full encoder and use real image forwards. The exact balanced batch boundaries match across methods. Full selected/last model, optimizer, scheduler and RNG states allow epoch recovery. No augmentation or convergence claim is made. `analyze_adaptation` verifies unchanged encoder tensors, actual learned compact weights and paired across-seed/image statistics.

`robustness` executes 23 predeclared conditions on 100 real source photos. Its blur/resolution/JPEG/brightness/color/occlusion/border manipulations are artificial paired stress tests, not new independently acquired real-world images or causal background invariance. `analyze`, `uncertainty` and `figures` produce actual-prediction tables, per-class/precision/recall metrics, AUROC/AP/FPR95 diagnostics, risk curves, conditional paired intervals and PNG/SVG/PDF figures. Multi-label region unions and coarse localization diagnostics remain exploratory; no supervised food detector or multi-label winner is claimed.

`audit_data` reads all 101,000 official image SHA256s, independently recomputes 505 RGB/dHash fingerprints, revalidates every retained external file and source license/date metadata, and checks class mappings and capture-session separation. It records the honest retrospective filesystem chronology evidence when an original start record was not written. It does not invent an earlier timestamp. Static source/credential-pattern checks supplement executed tests and do not prove a complete security audit.

`server` launches the selected model with separate completed evaluation records and pins the original metadata hash for the author bundle. For another reconstructed bundle, set its own trusted `NUTRIVISION_EXPECTED_POLICY_SHA256` or leave that optional pin unset when using generic API tools. Model/geometry hashes are always checked at load. The selected prototype policy computes only its requested geometry score; unused nearest-neighbor/Mahalanobis work is avoided with identical outputs.

`application` uses actual local HTTP, Chromium uploads/downloads, history, responsive layouts, concurrent requests and live nutrition calls. `services` separately retains genuine retries and offline behavior. `barcode_check` exercises the actual corrected OpenCV fallback on a generated EAN software fixture; this is not a camera-barcode or food-performance benchmark. `clean_probe` is executed from outside the checkout in a fresh virtualenv using an installed wheel, reconstructed weights, real photos and disposable tamper tests. Docker runtime execution requires an installed engine; a Dockerfile alone is not a successful deployment.

Large banks, raw photos, full recovery states, browser binaries and the fresh environment stay under ignored local directories. Copy them to independent storage before deleting the workspace; hashes alone are not backups. Public compact predictions and actual learned frozen/LoRA/adapter tensors support reanalysis. Full partial/progressive/discriminative checkpoints remain local with a hash registry and reproducible configurations. Repository privacy and the no-paid-compute constraint remain unchanged. The optional manual GitHub workflow requires an owner-managed runner labeled `nutrivision-cpu`; it has not been silently provisioned or run.

The completed main study has 18 fits. `rank_ablation` adds six development-only rank 2/8 LoRA fits after confirmation inspection; `analyze_rank` compares these with three reused rank 4 controls. This additive study is exploratory and never evaluates confirmation or changes deployment. All eight-epoch runs use clipping at gradient norm 10. `camera_barcode` corroborates both decoders on one licensed genuine package photograph selected purposively after review; it is a retrospective functional check, not a barcode benchmark.

Reanalysis from versioned numerical evidence:

```powershell
python -m research.phase4.verify_release
python -m research.phase4.figures
python -m research.phase4.notebook
```

Author-only full recovery/reproduction requires the ignored data, prefix caches and checkpoint directories. Commands below resume existing sealed experiments; a new acquisition/annotation must use a new versioned cohort and output directory. Do not replace the preserved protocol or treat newly downloaded data as the original cohort.

```powershell
$env:TORCH_HOME=(Resolve-Path data/pretrained).Path
python -m research.phase4.adapt
python -m research.phase4.analyze_adaptation
python -m research.phase4.rank_ablation
python -m research.phase4.analyze_rank
python -m research.phase4.robustness
python -m research.phase4.analyze
python -m research.phase4.uncertainty
python -m research.phase4.audit_data
python -m research.phase4.application
python -m research.phase4.services
python -m research.phase4.pipeline_parity
```

`handoff` and `finalize` are author release-assembly tools requiring the executed local logs and test receipts. They are not substitutes for missing experiments. `finalize --verified` requires a successful independent verification receipt; rerun `verify_release` afterward to check the assembled manifest. See `technical_handoff/REPRODUCIBILITY.md` for installation and model reconstruction, and `ARTIFACT_MANIFEST.json` for exact versioned evidence identity.
