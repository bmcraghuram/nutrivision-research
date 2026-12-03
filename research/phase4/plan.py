"""Seal a bounded, CPU-feasible study before new inference/optimization."""
from datetime import datetime,timezone
from research.phase4.common import ROOT,PUBLIC,seal,write,sha,frozen_identity


def run():
    plan=dict(study='phase4_v1',identity=frozen_identity(),seeds=[42,43,44],
        data_rule='All previously inspected official/external outcomes are development/historical only. Newly acquired photographer/date groups are hash-assigned dev/confirmation before inference. Confirmation stays closed until policies are frozen.',
        acquisition=dict(source='Commons API intitle recipe/object queries',capture_year_min=2024,licenses=['CC0','CC BY 4.0','CC BY-SA 4.0','CC BY 3.0','CC BY-SA 3.0'],
            known_target=20,other_target=10,max_pages=6,page_size=50,minimum_dimension=256,author_session_category_cap=2,
            duplicate_rule='Byte/RGB/dHash<=4 against full Food101 audit, all prior external candidates and current pool; blinded visual/metadata screening, no model outputs',
            annotation='Single AI-assisted reviewer: primary source label, visible known-label set, multiple-food flag, ambiguity and coarse target boxes where visually identifiable. Not expert adjudication.',
            partition='SHA256(author|capture_date|phase4_salt) first 8 hex modulo 4: 0 development, otherwise confirmation; no shared session across partitions'),
        adaptation=dict(methods=['frozen','lora','adapter','partial','progressive','discriminative'],seeds=[42,43,44],train_per_class=25,selection_per_class=15,
            epochs=8,batch_size=16,head_lr=.0003,late_lr=.00003,early_lr=.000003,peft_lr=.0003,weight_decay=.01,label_smoothing=.1,
            initialization='Same Phase2 official encoder and seed42 trained head for every method; seed changes ordering and PEFT initialization only; no new end-to-end head training claim',
            scope='250 training / 150 select / remaining known development audit; warm-start adaptation, not a larger-data independent classifier benchmark. Frozen features and frozen encoder prefix cached exactly; eight epochs with curves, no convergence claim.'),
        regions=dict(methods=['single','five_crop_mean','five_crop_max','prototype_patch_max','patch_component_crop'],
            grid='Full image + four 70%-side corner crops, deterministic, no TTA assumption',
            patch='DINOv2 normalized patch tokens vs training-only class prototypes; connected thresholded components propose crops, not a trained detector',
            development='Phase2 known/unfamiliar development subset 5/category and previously inspected Phase3 external images. Freeze recipe using only development before new confirmation.',
            selection='Primary target macro-F1 on development known source labels; no policy promotion unless improves F1 and unfamiliar acceptance does not rise >2 percentage points vs single. Ties prefer single. Multilabel: fixed candidate scores and calibration thresholds; no fitting on new confirmation.'),
        robustness=dict(source='5 images/category from Phase3 official manifest, seed20261221; paired exploratory, not independent test',
            conditions=['clean','blur_1','blur_2','blur_4','resolution_112','resolution_56','resolution_28','jpeg_60','jpeg_30','jpeg_10','brightness_0.4','brightness_0.7','brightness_1.4','brightness_1.8','warm_mild','warm_strong','cool_mild','cool_strong','occlusion_0.1','occlusion_0.25','occlusion_0.4','border_gray','border_noise'],
            background_scope='Synthetic border/context perturbations, not verified natural background removal or a causal background-invariance test',seed=20261221),
        rejection=dict(methods=['confidence','inverse_entropy','energy','embedding_distance','mahalanobis','nearest_neighbor'],
            thresholds='Retain Phase2 seed42 thresholds and temperatures; new experimental region thresholds fit only development known calibration. No external confirmation fitting.'),
        statistics=dict(bootstrap=2000,seed=20261222,unit='image within source category; capture-session clusters additionally for external. Across optimization seeds reported separately.',
            metrics=['accuracy','macro_f1','weighted_f1','precision','recall','confusion','ood_auroc','ood_aupr','fpr_at_known_tpr95_diagnostic_only','coverage','accepted_known_error','unknown_acceptance','ece15','brier','nll','risk_coverage']),
        paid_compute=False,model_replacement='None; original selected candidate remains immutable. All extensions exploratory until separately frozen and confirmed.')
    seal(ROOT/'protocol.json',plan)
    if not (ROOT/'protocol_seal.json').exists():write(ROOT/'protocol_seal.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),sha256=sha(ROOT/'protocol.json'),note='Local timestamp/hash seal, not an independently registered public preregistration'))
    PUBLIC.mkdir(parents=True,exist_ok=True);seal(PUBLIC/'protocol.json',plan);write(PUBLIC/'protocol_seal.json',__import__('json').loads((ROOT/'protocol_seal.json').read_text()))
    print('Phase4 CPU protocol sealed',flush=True)


if __name__=='__main__':run()
