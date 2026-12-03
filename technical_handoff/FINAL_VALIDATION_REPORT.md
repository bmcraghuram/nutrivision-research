# Final technical validation report

The selected Phase 2 DINOv2 model, class order, temperature and rejection thresholds are preserved. The Phase 4 extension completed actual CPU experiments: 18 matched eight-epoch adaptation runs and six extra exploratory LoRA rank runs; 23 robustness conditions on100 real photos; all six fixed rejection methods; five region recognition recipes; new-development-only policy selection and156-photo external confirmation. No GPU training or full-data convergence is claimed.

New confirmation:75 known,60 unfamiliar-food and21 nonfood photographs. Known accuracy57/75=76.0%, macro-F1 0.7483135724. Known acceptance44/75, accepted-known error6/44, unfamiliar acceptance9/60, nonfood acceptance0/21. Conditional intervals, all per-image predictions, calibration, per-class results and paired contrasts are in STATISTICAL_ANALYSIS.json and the versioned evidence. Small weakly labeled convenience samples do not establish population reliability.

Warm-start development-audit mean macro-F1: frozen0.95710, LoRA0.95800, adapter0.95800, partial0.93633, progressive0.95710, discriminative full-backbone0.93616. Partial and discriminative differences have negative paired conditional intervals; small PEFT point gains include zero. LoRA rank comparisons do not establish a material gain. These inspected development results do not authorize replacing the confirmed application model. See HYPOTHESIS_STATUS.json for supported, unsupported and inconclusive claims.

Primary region alternatives did not pass development safeguards. Exploratory visible-label unions improve weak-label point micro-F1 but lack a prospectively selected multi-label winner or expert annotations. Raw unscaled probabilities outperform both fitted temperature candidates on this shifted cohort. Neither calibration nor unfamiliar-food rejection is solved.

Software evidence includes46 application/unit plus5 benchmark software tests, actual Chromium desktop/mobile behavior, live and explicit-offline service checks, concurrent HTTP behavior,156-photo application/research decision parity, installed-wheel reconstruction outside the checkout, three real-photo parity probes and integrity tamper rejection. Both barcode decoders read one licensed genuine package photograph; this purposive retrospective check is not an accuracy benchmark. Initial failed attempts and upstream outages remain recorded.

Docker build/run is blocked by the absent engine. Hosted private CI is skipped under the no-paid-compute constraint; an optional manual owner-run workflow is supplied but was not executed. Independent expert annotations, representative camera-barcode validation, clean installs on other operating systems, exhaustive pretraining/semantic-overlap auditing and full convergence remain uncompleted. Local hashes are not off-device backups. No remote artifact backup destination was provided.

Read release_checks.json for exact pass/block/skip states, APPLICATION_TEST_RESULTS.json for executed application records, ARTIFACT_MANIFEST.json for evidence hashes and REPRODUCIBILITY.md for reconstruction. The final Git commit/push is a separate Git operation; this document does not invent its completion. No manuscript, poster or presentation was produced. AI-assisted work and uncertified applicant authorship are disclosed.

Independent numerical release verification: PASSED; see research/results/phase4_v1/independent_verification.json.

Research release commit `22001efd5cd9a6a6e893844a0298547be151f115` was pushed and verified against origin/main. Repository privacy was checked through the GitHub connector. See git_release_receipt.json; this follow-up evidence is committed separately.
