"""Export the fixed larger-data development candidate, without a final-test claim."""
import json
import os
from pathlib import Path
import shutil
import torch
from research.phase2.common import ROOT, FeatureClassifier
from research.phase2.io import atomic_json, atomic_save, replace_with_retry
from research.fresh_benchmark.benchmark import sha
from nutrivision.feature_inference import encoder_digest


def export():
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve())
    selection=json.loads((ROOT/'selection.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
    if selection['status']!='development_candidate' or selection['test_used'] or selection['audit_used_for_selection']:raise ValueError('No qualifying development candidate')
    arch,seed=selection['architecture'],selection['seed'];source=ROOT/arch;head_dir=source/f'head_seed{seed}'
    report=json.loads((head_dir/'report.json').read_text());method=selection['method']
    if (sha(ROOT/'protocol.json')!=selection['protocol_sha256'] or report['head_sha256']!=selection['source_head_sha256']
        or report['encoder_sha256']!=selection['source_encoder_sha256']):raise ValueError('Frozen selection lineage changed')
    if report['results'][method]['select']['known_coverage']<.75 or report['results'][method]['select']['accepted_known_error']>.10:raise ValueError('Selected individual head fails policy constraints')
    if sha(source/'encoder.pt')!=report['encoder_sha256'] or sha(head_dir/'head.pt')!=report['head_sha256'] or sha(source/'geometry.npz')!=report['geometry_sha256']:raise ValueError('Changed source weights or geometry')
    out=ROOT/'deployment'
    if out.exists():
        data=json.loads((out/'deployment.json').read_text())
        if data['selection_sha256']!=sha(ROOT/'selection.json'):raise ValueError('Existing deployment has a different frozen selection')
        if sha(out/'model.pt')!=data['model_sha256'] or sha(out/'geometry.npz')!=data['geometry_sha256']:raise ValueError('Existing deployment artifacts changed')
        return
    staging=ROOT/'deployment.building'
    staging.mkdir(exist_ok=True)
    # A partial staging bundle is safely rebuilt from immutable selected sources.
    out=staging
    model=FeatureClassifier(arch,False,protocol['dino_revision'])
    model.encoder.load_state_dict(torch.load(source/'encoder.pt',map_location='cpu',weights_only=True))
    model.head.load_state_dict(torch.load(head_dir/'head.pt',map_location='cpu',weights_only=True))
    atomic_save(model.state_dict(),out/'model.pt');shutil.copy2(source/'geometry.npz',out/'geometry.npz')
    data=dict(schema_version=2,kind='frozen_feature_classifier',architecture=arch,seed=seed,classes=protocol['known'],
              temperature=report['temperature'],threshold=report['thresholds']['confidence'],rejection_method=method,
              rejection_threshold=report['thresholds'][method],model_sha256=sha(out/'model.pt'),geometry_sha256=sha(out/'geometry.npz'),
              encoder_tensor_sha256=encoder_digest(model),source_encoder_sha256=report['encoder_sha256'],calibration_sha256=sha(head_dir/'report.json'),
              selection_sha256=sha(ROOT/'selection.json'),dino_revision=protocol['dino_revision'],stage='development_candidate',
              preprocessing='EXIF RGB resize256 center224 ImageNet; L2 encoder vector',final_test_evaluated=False)
    atomic_json(out/'provenance.json',dict(images=[dict(sample_id=r['sample_id'],sha256=r['sha256'],split=r['partition'] if r['partition'] in ('train','calibration') else 'development') for r in protocol['records']]))
    atomic_json(out/'deployment.json',data)
    replace_with_retry(staging,ROOT/'deployment')
    print('Exported development candidate',arch,seed,method,flush=True)


if __name__=='__main__':export()
