"""Export the validation-selected individual model; never choose using test metrics."""
import argparse
import json
import shutil
from pathlib import Path
from nutrivision.policy import sha256


def export(root,output):
    root=Path(root);output=Path(output)
    protocol=json.loads((root/'protocol.json').read_text())
    if protocol['args'].get('pilot_per_class') or protocol['args'].get('random_init') or protocol['args'].get('development_only'):
        raise ValueError('Pilot, random-init and development-only runs cannot be deployed as the benchmark winner')
    args=protocol['args']
    required={'efficientnet_v2_s','convnext_tiny','swin_t','dinov2_vits14'}
    if set(args['architectures'])!=required or set(args['seeds'])!={42,43,44} or args['head_epochs']!=5 or args['epochs']!=15:
        raise ValueError('Final export requires the complete prespecified four-architecture, three-seed 5+15 epoch benchmark')
    selection=json.loads((root/'selection.json').read_text());arch=selection['winner']
    runs=json.loads((root/'summary.json').read_text())
    winner=min((r for r in runs if r['architecture']==arch),key=lambda r:(-r['validation']['macro_f1'],r['seed']))
    if winner['seed']!=selection['seed'] or selection['test_used']:raise ValueError('Selection contract mismatch')
    source=root/f"{arch}_seed{winner['seed']}"
    if sha256(source/'model.pt')!=winner['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    # Carry fitting hashes forward so app evaluation can reject fitting/test overlap.
    from torchvision.datasets import Food101
    base=Food101(protocol['args']['data'],split='train')
    validation=json.loads((root/'dataset_validation.json').read_text())
    lookup={r['id']:r for r in validation['images_manifest']}
    fitting=[]
    for split,indices in protocol['split'].items():
        for index in indices:
            identifier=base._image_files[index].relative_to(base._images_folder).with_suffix('').as_posix()
            fitting.append(dict(sample_id=identifier,split='validation' if split in ('valid','ood_dev') else split,sha256=lookup[identifier]['sha256']))
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'model.pt',output/'model.pt')
    data=dict(schema_version=1,architecture=arch,seed=winner['seed'],classes=protocol['known'],
              temperature=winner['temperature'],threshold=winner['threshold'],model_sha256=winner['checkpoint_sha256'],
              calibration_sha256=sha256(source/'frozen_policy.json'),dino_revision=protocol['args'].get('dino_revision'),
              preprocessing='torchvision-resize256-centercrop224-imagenet-v1',selection='Mean validation macro-F1 architecture; highest validation macro-F1 seed, lower seed tie-break')
    (output/'deployment.json').write_text(json.dumps(data,indent=2))
    (output/'provenance.json').write_text(json.dumps(dict(images=fitting,source_protocol_sha256=sha256(root/'protocol.json')),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('output');a=p.parse_args();export(a.root,a.output)
