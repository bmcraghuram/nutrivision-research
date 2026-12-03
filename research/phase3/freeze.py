"""Audit and seal the exact reserved cohort before new inference or outcomes."""
from datetime import datetime,timezone
from pathlib import Path
from research.phase3.common import ROOT,PUBLIC,read,write,sha,frozen_identity


def fingerprint_conflicts(rows,reference):
    hashes={r['sha256'] for r in reference};pixels={r['pixel_sha256'] for r in reference};buckets={}
    for row in reference:
        value=int(row['dhash'])
        for band in range(5):buckets.setdefault((band,(value>>(13*band))&8191),set()).add(value)
    conflicts=[]
    for row in rows:
        value=int(row['dhash']);candidates=set().union(*(buckets.get((band,(value>>(13*band))&8191),set()) for band in range(5)))
        if row['sha256'] in hashes or row['pixel_sha256'] in pixels or any((value^other).bit_count()<=4 for other in candidates):conflicts.append(row['id'])
    return conflicts


def freeze():
    from torchvision.datasets import Food101
    identity=frozen_identity();prior=read('research/results/phase2_v1/protocol.json');audit_path=Path('runs/cpu_pilot_v1/dataset_validation.json')
    if sha(audit_path)!=prior['audit_sha256']:raise ValueError('Historical full audit changed')
    for name,digest in prior['metadata_sha256'].items():
        if sha(Path('data/food-101/meta')/name)!=digest:raise ValueError('Official metadata changed')
    audit=read(audit_path);lookup={r['id']:r for r in audit['images_manifest']};dataset=Food101('data',split='test');records=[]
    for index in prior['reserved_test_indices']:
        identifier=dataset._image_files[index].relative_to(dataset._images_folder).with_suffix('').as_posix();category=dataset.classes[dataset._labels[index]];fp=lookup[identifier]
        if fp['split']!='test':raise ValueError('Reserved source is not official test')
        records.append(dict(sample_id=identifier+'.jpg',path='data/food-101/images/'+identifier+'.jpg',sha256=fp['sha256'],source_class=category,
                            label=identity['classes'].index(category) if category in identity['classes'] else -1,group=category,cohort='official',kind='known' if category in identity['classes'] else 'unfamiliar'))
    fitting=[lookup[r['sample_id'][:-4]] for r in prior['records']]
    conflicts=fingerprint_conflicts([lookup[r['sample_id'][:-4]] for r in records],fitting)
    if conflicts:raise ValueError('Reserved/fitting content overlap: '+str(conflicts[:5]))
    manifest=ROOT/'official_manifest.json'
    if manifest.exists() and read(manifest)!=records:raise ValueError('Refusing to overwrite sealed reserved records')
    if not manifest.exists():write(manifest,records)
    specification=dict(schema_version=1,identity=identity,official_manifest_sha256=sha(manifest),official_images=len(records),official_known=sum(r['label']>=0 for r in records),
                       metrics=['accuracy','macro_f1','nll','brier','ece_15_bins','known_coverage','accepted_known_error','unknown_acceptance','ood_auroc','risk_coverage'],
                       bootstrap=dict(repetitions=2000,seed=20261213,unit='image within source category; external photographer/session groups additionally'),
                       primary_policy='Only frozen prototype-cosine rule; no architecture/seed/threshold reselection',
                       secondary_policy='Previously frozen confidence cutoff for descriptive comparison only; never eligible for replacement',
                       external=dict(source='Wikimedia Commons independently sourced real photographs',capture_year_minimum=2024,minimum_dimension=256,
                                     licenses=['CC0','CC BY 4.0','CC BY-SA 4.0','CC BY 3.0','CC BY-SA 3.0'],target_known_per_class=8,target_unknown_per_class=4,target_nonfood_per_class=4,
                                     sampling='Fixed queries and upload-time order; metadata/licensing and blinded visual review before inference. Record all exclusions and availability shortfalls.',
                                     independence='Require own-work and post-2023 capture-date evidence, preferably matching camera EXIF; screen full Food101 audit and within external cohort. Metadata is not cryptographic proof of capture time.',
                                     annotation='Dataset source label plus blinded visual review; ambiguous primary labels separated from closed-set classification; multi-food evidence recorded separately'),
                       stress=dict(scope='Exploratory paired transformations of reserved source images, not new independent samples',known_per_class=5,unknown_per_class=5,
                                   transformations=['clean','dark_0.4','bright_1.6','warm_light','blur_radius2','jpeg_quality20','downsample56'],seed=20261214),
                       adaptation=dict(scope='Exploratory ONLY on Phase2 train/select; no official/external confirmation images or results used to tune',seed=42,training_images=100,selection_images=100,epochs=8,
                                       methods=['frozen','partial','lora_qkv_rank4_last2','adapter_rank16_last2'],initialization='Same selected trained head and official frozen encoder; no replacement of confirmation candidate'),
                       limitations=['Official test historically inspected in prior NutriVision work; this is a reserved-set evaluation, not newly untouched confirmation',
                                    'Food101 source labels do not imply absence of known side foods','Independent external category/photographer sampling limited by availability','No claim of a new algorithm or full-budget fine-tuning winner'])
    path=ROOT/'protocol.json'
    if path.exists() and read(path)!=specification:raise ValueError('Refusing to alter sealed protocol')
    if not path.exists():write(path,specification)
    audit_result=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(path),identity=identity,
                      reserved_count=len(records),cross_partition_exact_pixel_dhash_conflicts=0,source_phase2_protocol_sha256=sha('research/results/phase2_v1/protocol.json'),
                      no_new_predictions_before_seal=True,test_exposure_limit=specification['limitations'][0])
    if not (ROOT/'frozen_audit.json').exists():write(ROOT/'frozen_audit.json',audit_result)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    for name in ('official_manifest.json','protocol.json','frozen_audit.json'):
        incoming=read(ROOT/name)
        if (PUBLIC/name).exists() and read(PUBLIC/name)!=incoming:raise ValueError('Published frozen record differs')
        if not (PUBLIC/name).exists():write(PUBLIC/name,incoming)
    print('Sealed',len(records),'official test records; frozen artifacts and content separation verified',flush=True)


if __name__=='__main__':freeze()
