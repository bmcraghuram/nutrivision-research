# Model architecture and deployment contract

Selected model: DINOv2 ViT-S/14, pinned revision7764ea0f912e53c92e82eb78a2a1631e92725fc8,384-dimensional class token,12 transformer blocks,14-pixel patches (16x16 patch grid plus CLS at224x224). Official pretrained encoder remains frozen. A learned384->10 linear head uses L2-normalized CLS features. Preprocessing is validated JPEG/PNG/WebP -> EXIF transpose -> RGB -> resize shorter side256 -> center crop224 -> ImageNet normalization. The upstream model card describes LVD-142M pretraining; corpus overlap cannot be exhaustively audited.

Class order: apple_pie, caesar_salad, chicken_curry, french_fries, hamburger, ice_cream, omelette, pizza, spaghetti_bolognese, sushi. Temperature0.5250806451285579; prototype cutoff0.5935642667626342; fixed secondary MSP cutoff0.9749241185140224. Acceptance uses maximum cosine to training-only normalized class means, independently of whether the calibrated top probability exceeds MSP. Scores equal to a cutoff are accepted. Neither class scores nor acceptance establish correctness, ingredients, portions or nutrients.

Model SHA256 `75d32955460430de19e8577a113d521a0c5d0ea2cd35809a0d94a4ee9e9bda34`; deployment metadata SHA256 `665d9556b3bc73689ba29647910fb565f4285635c383a725039523d11806a98a`; geometry SHA256 `2081f15a9e3215226d94264f7279a1f64232db768649b29eef9c1c9b902a728b`. The original bundle is preserved. Optional `NUTRIVISION_EXPECTED_POLICY_SHA256` pins metadata to a trusted deployment hash; the Phase4 launcher pins the original author bundle. Geometry/model hashes are always checked at load. Reconstructed serialization/metadata digests can differ while verified tensors/predictions agree; use that bundle's own trusted hash.

Mahalanobis uses training-only PCA64, per-class means and a tied Ledoit-Wolf residual precision matrix. Nearest-neighbor score is cosine similarity to the10th nearest training reference. Energy is raw-logit logsumexp (temperature1); inverse entropy is1-H/log10; calibrated confidence uses the frozen scalar. Higher scores indicate known-like inputs for every method. Detector-specific thresholds were fixed on development. FPR95 is a descriptive ROC functional, never a new deployment cutoff.

LoRA: rank4,alpha8, final-two-block qkv; adapters:384->16->384 GELU residual after final two blocks, zero-up initialization. This simplified placement is not the full Houlsby recipe. Both update the head. Partial/progressive/rate recipes and the exact balanced batches are in `research/phase4/adapt.py`; progressive unfreezes last2 blocks after two head-only epochs and last6 after epoch5. All18 runs warm-start the same already trained seed42 head; optimization seeds change ordering/PEFT initialization, not pretraining.

```mermaid
flowchart LR
  A[Image upload] --> B[EXIF RGB preprocessing]
  B --> C[Frozen DINOv2 CLS]
  C --> D[Linear head and fixed temperature]
  C --> E[Training-only prototypes]
  D --> F[Class probabilities]
  E --> G[Fixed acceptance rule]
  F --> H[Response and metadata history]
  G --> H
  I[Explicit package barcode or search] --> J[Open Food Facts]
  J --> K[Product nutrition per recorded basis]
```

Nutrition lookup is separate from food-category recognition. No Grad-CAM is available for this selected model. Spatial patch/crop outputs are experimental localization/recognition diagnostics, not explanation faithfulness or a trained food detector.
