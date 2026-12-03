# Primary reference sources

- Food-101 official dataset/paper: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/ — Bossard, Guillaumin and Van Gool, ECCV2014; source split and label-noise description.
- DINOv2 pinned source/model card: https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/MODEL_CARD.md —384-dimensional ViT-S,14-pixel patches, CLS/patch outputs, LVD-142M pretraining and Apache2 model-card license.
- DINOv2 paper: https://arxiv.org/abs/2304.07193 — established pretrained representation, not this project's original architecture.
- LoRA: https://arxiv.org/abs/2106.09685 — Hu et al.; frozen base with trained low-rank updates.
- Adapters: https://proceedings.mlr.press/v97/houlsby19a.html — Houlsby et al.; this project's after-block placement is simplified, not an exact replication.
- Temperature calibration: https://proceedings.mlr.press/v70/guo17a.html — Guo et al.; scalar scaling is established.
- Wikimedia Commons reuse: https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia — each file's credit/license conditions apply. Individual source-page/license links and actual metadata are in external_attribution.csv and dataset manifests.
- Creative Commons BY-SA4: https://creativecommons.org/licenses/by-sa/4.0/ — credit, modification notice and applicable share-alike requirements; do not relicense source photos under the software license.
- Open Food Facts API documentation: https://openfoodfacts.github.io/openfoodfacts-server/api/ref-v2/ — product/search service used in actual lookup checks.
- OpenCV barcode API: https://docs.opencv.org/4.x/dc/df7/classcv_1_1barcode_1_1BarcodeDetector.html — CPU typed barcode decoder and detector scales.

Authoritative experimental sources are the committed per-image arrays, configurations, immutable selection records, model/head/geometry hashes, actual training logs and application validation records. No unsupported citation, algorithmic novelty or external performance figure is supplied.
