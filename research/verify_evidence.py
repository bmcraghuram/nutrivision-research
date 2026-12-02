"""Verify completed real-data evidence without retraining or scoring test images."""
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def verify():
    workspace=Path.cwd().resolve();output=Path('research/results/cpu_pilot')
    manifest=json.loads((output/'artifact_manifest.json').read_text())['artifacts']
    for index,item in enumerate(manifest,1):
        path=(workspace/item['path']).resolve()
        if not path.is_relative_to(workspace) or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError('Artifact integrity mismatch')
        if index%12==0:print(f'Verified {index}/{len(manifest)} artifact hashes',flush=True)
    total=0;primary=None
    for root,expected in [('runs/cpu_pilot_v1',12),('runs/cpu_pilot_noaug_v1',3),('runs/cpu_pilot_nols_v1',3)]:
        root=Path(root);p=json.loads((root/'protocol.json').read_text());runs=json.loads((root/'development_summary.json').read_text())
        if len(runs)!=expected or list(root.glob('*/test_predictions.npz')) or (root/'selection.json').exists():raise ValueError('Unexpected run count or final test/selection artifact')
        for name,digest in p['source_sha256'].items():
            if sha(Path('research/fresh_benchmark')/name)!=digest:raise ValueError('Optimization/data-validation source changed')
        for r in runs:
            folder=root/f"{r['architecture']}_seed{r['seed']}"
            if sha(folder/'model.pt')!=r['checkpoint_sha256']:raise ValueError('Model/report mismatch')
            if not np.isclose(r['validation']['macro_f1'],max(h['val_macro_f1'] for h in r['history']),rtol=0,atol=1e-12):raise ValueError('Selected score does not match history')
            if [h['phase'] for h in r['history']]!=['head','finetune'] or any(h['training_images']!=100 or h['optimization_steps']!=13 for h in r['history']):raise ValueError('Unexpected executed optimization budget')
            with np.load(folder/'calibration_predictions.npz',allow_pickle=False) as cal,np.load(folder/'development_predictions.npz',allow_pickle=False) as dev:
                if set(cal['sample_ids'])&set(dev['sample_ids']):raise ValueError('Calibration/development ID overlap')
                if set(cal['image_sha256'])&set(dev['image_sha256']):raise ValueError('Calibration/development byte overlap')
                if not np.isfinite(cal['logits']).all() or not np.isfinite(dev['logits']).all():raise ValueError('Nonfinite saved logits')
            total+=1
        if primary is None:primary=runs
    bootstrap=json.loads((output/'baseline/development_paired_bootstrap.json').read_text())
    baseline=bootstrap['baseline']
    for arch,metrics in bootstrap['comparisons'].items():
        for key,source in [('accuracy','accuracy'),('macro_f1','macro_f1'),('coverage','known_coverage'),('accepted_error','accepted_known_error'),('unknown_acceptance','unknown_acceptance')]:
            mean=lambda a:np.mean([r['validation'][source] for r in primary if r['architecture']==a])
            if not np.isclose(metrics[key]['delta'],mean(arch)-mean(baseline),atol=1e-12,rtol=0):raise ValueError('Bootstrap/table point estimate mismatch')
    api=json.loads((output/'real_application_check.json').read_text())
    if api['status']!='passed' or len(api['checks'])!=8 or any(r['http_status']!=200 for r in api['checks']):raise ValueError('Real API checks incomplete')
    result=dict(status='passed',real_training_runs=total,verified_artifact_hashes=len(manifest),selected_checkpoint_scores_match_histories=True,
                calibration_development_ids_and_bytes_disjoint=True,paired_bootstrap_points_match_tables=True,
                final_test_predictions_present=False,final_winner_selected=False,real_api_checks=8,
                scope='Executed pilot artifacts only; no certification of full primary study or historical missing evidence')
    (output/'evidence_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':verify()
