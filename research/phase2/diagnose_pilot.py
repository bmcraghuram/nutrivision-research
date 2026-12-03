"""Parameter-swap interventions on archived pilot weights; no test inference."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.datasets import Food101
from research.phase2.common import ROOT, Images
from research.phase2.rejection import metrics, unit
from research.fresh_benchmark.benchmark import KNOWN, make_model, atomic_save, atomic_json, sha


@torch.inference_mode()
def infer(model, head, loader):
    embeddings=[];z=[];y=[]
    hook=head.register_forward_pre_hook(lambda module,args:embeddings.append(args[0].detach().cpu().numpy()))
    model.eval()
    try:
        for x,t in loader:z.append(model(x).numpy());y.append(t.numpy())
    finally:hook.remove()
    return np.concatenate(z),np.concatenate(y),np.concatenate(embeddings)


def main():
    os.environ['TORCH_HOME']=str(Path('data/pretrained').resolve());torch.set_num_threads(2)
    root=ROOT/'pilot_diagnosis';root.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(Path('runs/cpu_pilot_v1/protocol.json').read_text())
    audit=json.loads(Path('runs/cpu_pilot_v1/dataset_validation.json').read_text());lookup={r['id']:r['sha256'] for r in audit['images_manifest']}
    base=Food101('data',split='train')
    def rows(partition):
        result=[]
        for i in protocol['split'][partition]:
            path=base._image_files[i].relative_to(base._images_folder).as_posix();cls=base.classes[base._labels[i]]
            result.append(dict(sample_id=path,sha256=lookup[path[:-4]],label=KNOWN.index(cls)))
        return result
    train_rows,valid_rows=rows('train'),rows('valid')
    loader=torch.utils.data.DataLoader(Images(valid_rows),batch_size=8,shuffle=False)
    reports=[]
    for arch in ('efficientnet_v2_s','dinov2_vits14'):
        for seed in (42,43,44):
            out=root/f'{arch}_seed{seed}';out.mkdir(exist_ok=True)
            if (out/'report.json').exists():reports.append(json.loads((out/'report.json').read_text()));continue
            original=Path('runs/cpu_pilot_v1')/f'{arch}_seed{seed}'
            best=torch.load(original/'model.pt',map_location='cpu',weights_only=True)
            final=torch.load(original/'last.pt',map_location='cpu',weights_only=False)['model']
            prefix='classifier.' if arch=='efficientnet_v2_s' else '1.'
            variants={'head_stage':best,'full_final':final,
                      'fine_backbone_old_head':{k:best[k] if k.startswith(prefix) else v for k,v in final.items()},
                      'old_backbone_fine_head':{k:final[k] if k.startswith(prefix) else v for k,v in best.items()}}
            if arch=='efficientnet_v2_s':
                variants['full_restore_bn_statistics']={k:best[k] if k.endswith(('running_mean','running_var','num_batches_tracked')) else v for k,v in final.items()}
            model,head=make_model(arch,False,protocol['args']['dino_revision']);predictions={};features={};results={}
            for name,state in variants.items():
                model.load_state_dict(state);z,y,embedding=infer(model,head,loader)
                predictions[name]=z;features[name]=embedding
                results[name]=metrics(z,y,1.,np.ones(len(y)),0.)
                atomic_save(model.state_dict(),out/(name+'.pt'))
                print('Pilot intervention',arch,seed,name,round(results[name]['macro_f1'],4),flush=True)
            if arch=='efficientnet_v2_s':
                model.load_state_dict(final);model.eval()
                for layer in model.modules():
                    if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.reset_running_stats();layer.momentum=None;layer.train()
                with torch.inference_mode():
                    for x,_ in torch.utils.data.DataLoader(Images(train_rows),batch_size=8,shuffle=False):model(x)
                name='full_recalibrate_bn_training_only';z,y,embedding=infer(model,head,loader)
                predictions[name]=z;results[name]=metrics(z,y,1.,np.ones(len(y)),0.);atomic_save(model.state_dict(),out/(name+'.pt'))
            similarity=np.sum(unit(features['head_stage'])*unit(features['full_final']),axis=1)
            np.savez_compressed(out/'predictions.npz',labels=y,sample_ids=np.array([r['sample_id'] for r in valid_rows]),
                                source_classes=np.array([KNOWN[r['label']] for r in valid_rows]),feature_cosine=similarity,**predictions)
            report=dict(architecture=arch,seed=seed,results=results,mean_feature_cosine=float(similarity.mean()),
                        source_head_sha256=sha(original/'model.pt'),source_final_sha256=sha(original/'last.pt'),
                        interventions_sha256={p.name:sha(p) for p in out.glob('*.pt')},
                        scope='Post hoc interventions on the original 100-training/100-validation-image pilot; fixed learned tensors except named swaps and training-only BN statistics. Raw uncalibrated NLL. No causal population attribution or final test claim.')
            atomic_json(out/'report.json',report);reports.append(report)
    atomic_json(root/'summary.json',reports)


if __name__=='__main__':main()
