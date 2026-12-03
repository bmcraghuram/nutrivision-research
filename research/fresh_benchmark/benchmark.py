"""Fresh independent Food-101 model benchmark. Run on a GPU with dataset access."""
import argparse, csv, hashlib, json, os, platform, random, time
import importlib.metadata
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from PIL import ImageOps

KNOWN = ('apple_pie','caesar_salad','chicken_curry','french_fries','hamburger','ice_cream','omelette','pizza','spaghetti_bolognese','sushi')
# Distinct unfamiliar classes for validation and final test, not chosen from results.
OOD_DEV = ('beignets','caprese_salad','churros','dumplings','falafel')
OOD_TEST = ('baklava','beef_carpaccio','clam_chowder','edamame','gyoza','hummus','lobster_bisque','miso_soup','paella','ramen')
ARCHS = ('efficientnet_v2_s','convnext_tiny','swin_t','dinov2_vits14')

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)

def split_indices(labels, names):
    """Immutable 80/10/10 stratified split of official training images."""
    rng=np.random.default_rng(20261202); y=np.asarray(labels); out={k:[] for k in ('train','valid','calibration','ood_dev')}
    for name in KNOWN:
        ids=rng.permutation(np.flatnonzero(y==names.index(name)))
        if len(ids)<10: raise ValueError(f'insufficient examples for {name}')
        a,b=int(.8*len(ids)),int(.9*len(ids))
        for key,part in zip(('train','valid','calibration'),(ids[:a],ids[a:b],ids[b:])): out[key].extend(map(int,part))
    for name in OOD_DEV: out['ood_dev'].extend(map(int,np.flatnonzero(y==names.index(name))))
    return out

class Subset(Dataset):
    def __init__(self, base, ids, transform): self.base=base;self.ids=list(ids);self.transform=transform
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        image,y=self.base[self.ids[i]]; name=self.base.classes[y]
        return self.transform(ImageOps.exif_transpose(image).convert('RGB')), KNOWN.index(name) if name in KNOWN else -1

def tfms(train,augment=True):
    basic=[transforms.Resize(256),transforms.CenterCrop(224)]
    if train and augment: basic=[transforms.RandomResizedCrop(224,scale=(.7,1.)),transforms.RandomHorizontalFlip()]
    return transforms.Compose(basic+[transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def make_model(name,pretrained=True,dino_revision=None):
    if name=='efficientnet_v2_s':
        m=models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None);m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,len(KNOWN));head=m.classifier
    elif name=='convnext_tiny':
        m=models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None);m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,len(KNOWN));head=m.classifier
    elif name=='swin_t':
        m=models.swin_t(weights=models.Swin_T_Weights.DEFAULT if pretrained else None);m.head=nn.Linear(m.head.in_features,len(KNOWN));head=m.head
    elif name=='dinov2_vits14':
        if not dino_revision or len(dino_revision)!=40 or any(c not in '0123456789abcdef' for c in dino_revision):
            raise ValueError('DINOv2 requires an explicit 40-character repository commit')
        backbone=torch.hub.load('facebookresearch/dinov2:'+dino_revision,'dinov2_vits14',trust_repo=True,pretrained=pretrained)
        head=nn.Linear(backbone.embed_dim,len(KNOWN));m=nn.Sequential(backbone,head)
    else: raise ValueError(name)
    return m,head

@torch.no_grad()
def predict(model,loader,device):
    model.eval();z=[];y=[]
    for x,t in loader:z.append(model(x.to(device)).float().cpu().numpy());y.append(t.numpy())
    return np.concatenate(z),np.concatenate(y)

def fit_temperature(z,y):
    z=np.asarray(z,dtype=np.float64);y=np.asarray(y,dtype=int)
    if np.any(y<0): raise ValueError('Calibration must contain known labels only')
    f=lambda lt: float(np.mean(logsumexp(z/np.exp(lt),axis=1)-z[np.arange(len(y)),y]/np.exp(lt)))
    res=minimize_scalar(f,bounds=(-3,3),method='bounded');return float(np.exp(res.x))

def evaluate(z,y,T,threshold):
    p=softmax(z/T,axis=1); known=y>=0; conf=p.max(1);pred=p.argmax(1);accept=conf>=threshold;acc=known&accept
    pk=p[known];yk=y[known];brier=np.mean(np.sum((pk-np.eye(len(KNOWN))[yk])**2,axis=1))
    bins=np.minimum((conf[known]*15).astype(int),14); correct=pred[known]==yk
    ece=sum(np.mean(bins==i)*abs(correct[bins==i].mean()-conf[known][bins==i].mean()) for i in range(15) if np.any(bins==i))
    return dict(n_known=int(known.sum()),n_unknown=int((~known).sum()),accuracy=float(accuracy_score(yk,pred[known])),macro_f1=float(f1_score(yk,pred[known],labels=range(len(KNOWN)),average='macro',zero_division=0)),nll=float(log_loss(yk,pk,labels=range(len(KNOWN)))),brier=float(brier),ece=float(ece),known_coverage=float(accept[known].mean()),accepted_known_error=float((pred[acc]!=y[acc]).mean()) if acc.any() else None,unknown_acceptance=float(accept[~known].mean()) if (~known).any() else None,ood_auroc=float(roc_auc_score(known,conf)) if (~known).any() else None)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def atomic_json(path, payload):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False));os.replace(temp,path)

def atomic_save(payload,path):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');torch.save(payload,temp);os.replace(temp,path)

def save_predictions(path,z,y,base,ids):
    paths=[base._image_files[i] for i in ids]
    np.savez_compressed(path,logits=z,labels=y,indices=np.asarray(ids),
                        sample_ids=np.array([p.relative_to(base._images_folder).as_posix() for p in paths]),
                        image_sha256=np.array([sha(p) for p in paths]),
                        source_classes=np.array([base.classes[base._labels[i]] for i in ids]))

def train_one(args,arch,seed,base,split,test):
    seed_everything(seed); device=torch.device(args.device);out=Path(args.output)/f'{arch}_seed{seed}';out.mkdir(parents=True,exist_ok=args.resume)
    if (out/'frozen_policy.json').exists():
        result=json.loads((out/'frozen_policy.json').read_text())
        if result['checkpoint_sha256']!=sha(out/'model.pt'):raise ValueError('Changed completed checkpoint')
        return result
    resume_path=out/'last.pt'
    state=torch.load(resume_path,map_location='cpu',weights_only=False) if args.resume and resume_path.exists() else None
    model,head=make_model(arch,not args.random_init and state is None,args.dino_revision);model.to(device)
    if state:model.load_state_dict(state['model'])
    if not state:
        initial_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in head.parameters())).hexdigest()
        atomic_json(out/'initialization.json',dict(seed=seed,architecture=arch,pretrained=not args.random_init,initial_head_sha256=initial_hash,optimizer='fresh AdamW per phase',dino_revision=args.dino_revision))
    loader=lambda ds,ids,train=False: DataLoader(Subset(ds,ids,tfms(train,not args.no_augmentation)),batch_size=args.batch_size,shuffle=train,num_workers=args.workers,pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(seed))
    tr=loader(base,split['train'],True);va=loader(base,split['valid']);ca=loader(base,split['calibration']);od=loader(base,split['ood_dev'])
    best=state['best'] if state else -1.;history=state['history'] if state else [];ck=out/'model.pt'
    # Same fixed training budget for each architecture; validation selects checkpoint.
    for phase,epochs in [('head',args.head_epochs),('finetune',args.epochs)]:
        if not epochs:continue
        for p in model.parameters():p.requires_grad_(phase=='finetune')
        for p in head.parameters():p.requires_grad_(True)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr if phase=='finetune' else args.head_lr,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
        scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
        start=0
        if state:
            if phase=='head' and state['phase']=='finetune':continue
            if phase==state['phase']:
                opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
                random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
                tr.generator.set_state(state['loader_rng'])
                if device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
                start=state['epoch']+1
        for ep in range(start,epochs):
            started=time.perf_counter()
            model.train()
            if phase=='head':model.eval();head.train()
            total=0.;n=0
            for x,y in tr:
                x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=device.type=='cuda',dtype=torch.float16):
                    z=model(x);loss=nn.functional.cross_entropy(z,y,label_smoothing=args.label_smoothing)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                scaler.scale(loss).backward();scaler.step(opt);scaler.update();total+=loss.item()*len(y);n+=len(y)
            scheduler.step();z,y=predict(model,va,device);score=f1_score(y,z.argmax(1),labels=range(len(KNOWN)),average='macro',zero_division=0)
            row=dict(phase=phase,epoch=ep+1,loss=total/n,val_macro_f1=float(score),training_images=n,optimization_steps=len(tr));history.append(row);print(arch,seed,row,'seconds',round(time.perf_counter()-started,2),flush=True)
            if score>best:best=score;atomic_save(model.state_dict(),ck)
            atomic_json(out/'history.json',history)
            atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),phase=phase,epoch=ep,best=best,history=history,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),loader_rng=tr.generator.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),resume_path)
    model.load_state_dict(torch.load(ck,map_location=device,weights_only=True));z,y=predict(model,ca,device);T=fit_temperature(z,y)
    # Threshold fixed at approximately 80% calibration coverage; never fit on test.
    threshold=float(np.quantile(softmax(z/T,axis=1).max(1),.2,method='lower'))
    zv,yv=predict(model,va,device);zo,yo=predict(model,od,device)
    report=dict(architecture=arch,seed=seed,pretrained=not args.random_init,checkpoint_sha256=sha(ck),temperature=T,threshold=threshold,validation=evaluate(np.concatenate([zv,zo]),np.concatenate([yv,yo]),T,threshold),history=history)
    save_predictions(out/'calibration_predictions.npz',z,y,base,split['calibration'])
    save_predictions(out/'development_predictions.npz',np.concatenate([zv,zo]),np.concatenate([yv,yo]),base,split['valid']+split['ood_dev'])
    atomic_json(out/'frozen_policy.json',report);return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--architectures',nargs='+',choices=ARCHS,default=list(ARCHS[:3]));p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--head-epochs',type=int,default=5);p.add_argument('--epochs',type=int,default=15);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--workers',type=int,default=2);p.add_argument('--lr',type=float,default=3e-5);p.add_argument('--head-lr',type=float,default=1e-3);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--download',action='store_true');p.add_argument('--random-init',action='store_true')
    p.add_argument('--resume',action='store_true');p.add_argument('--dino-revision');p.add_argument('--development-only',action='store_true');p.add_argument('--pilot-per-class',type=int,default=0);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--no-augmentation',action='store_true');p.add_argument('--label-smoothing',type=float,default=.1)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    if a.head_epochs+a.epochs<=0 or min(a.head_epochs,a.epochs)<0 or a.batch_size<1 or a.pilot_per_class<0:raise ValueError('Invalid training budget')
    if len(set(a.seeds))!=len(a.seeds) or len(set(a.architectures))!=len(a.architectures):raise ValueError('Duplicate seeds or architectures')
    if not 0<=a.label_smoothing<1:raise ValueError('Invalid label smoothing')
    if 'dinov2_vits14' in a.architectures and not a.dino_revision:raise ValueError('Set --dino-revision to a pinned full commit before running DINOv2')
    root=Path(a.output);root.mkdir(parents=True,exist_ok=a.resume)
    base=datasets.Food101(a.data,split='train',download=a.download);test=datasets.Food101(a.data,split='test',download=a.download)
    assert not (set(KNOWN)&set(OOD_DEV) or set(KNOWN)&set(OOD_TEST) or set(OOD_DEV)&set(OOD_TEST))
    if not set(KNOWN+OOD_DEV+OOD_TEST).issubset(base.classes):raise ValueError('Missing expected Food-101 classes')
    split=split_indices(base._labels,base.classes);test_ids=[i for i,y in enumerate(test._labels) if test.classes[y] in KNOWN+OOD_TEST]
    if a.pilot_per_class:
        if not a.development_only:raise ValueError('Pilot runs must use --development-only; no final test or deployment')
        for key,ids in split.items():
            split[key]=[i for name in (KNOWN if key!='ood_dev' else OOD_DEV) for i in [j for j in ids if base.classes[base._labels[j]]==name][:a.pilot_per_class]]
    meta=dict(args=vars(a),known=KNOWN,ood_dev=OOD_DEV,ood_test=OOD_TEST,split=split,test_ids=test_ids,torch=torch.__version__,python=platform.python_version(),cuda=torch.version.cuda,device=a.device,test_scope='Official test split; prior NutriVision work inspected subsets, so not a novel untouched dataset. No test-based fitting in this benchmark.')
    meta['software']={name:importlib.metadata.version(name) for name in ('torch','torchvision','numpy','scipy','scikit-learn','Pillow')}
    meta['source_sha256']={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('validate_data.py'))}
    weights=Path(os.environ.get('TORCH_HOME',''))/'provenance.json'
    if weights.is_file():meta['pretrained_artifacts']=json.loads(weights.read_text())
    try:from .validate_data import validate, decontaminate
    except ImportError:from validate_data import validate, decontaminate
    validation=validate(a.data,root/'dataset_validation.json')
    split,test_ids,excluded=decontaminate(base,test,split,test_ids,validation)
    meta.update(split=split,test_ids=test_ids,duplicate_screen='Pre-inference exact byte/RGB and dHash <=4; priority test > calibration > valid > OOD dev > train',excluded=excluded,dataset_validation_sha256=sha(root/'dataset_validation.json'))
    for key in ('train','valid','calibration'):
        if set(base.classes[base._labels[i]] for i in split[key])!=set(KNOWN):raise ValueError('Screening removed an entire known class')
    if a.resume and (root/'protocol.json').exists():
        prior=json.loads((root/'protocol.json').read_text());old={k:v for k,v in prior['args'].items() if k!='resume'};new={k:v for k,v in vars(a).items() if k!='resume'}
        if old!=new:raise ValueError('Resume configuration differs from original run')
        if prior['dataset_validation_sha256']!=meta['dataset_validation_sha256'] or prior['split']!=split or prior['test_ids']!=test_ids:raise ValueError('Resume dataset changed')
    else:atomic_json(root/'protocol.json',meta)
    reports=[train_one(a,arch,seed,base,split,test) for arch in a.architectures for seed in a.seeds]
    if a.development_only:
        atomic_json(root/'development_summary.json',reports);print('Development only; no final test or deployment selection.',flush=True);return
    # Model architecture selection fixed before any test inference.
    ranking=sorted(a.architectures,key=lambda arch:(-np.mean([r['validation']['macro_f1'] for r in reports if r['architecture']==arch]),arch))
    winner_seed=min((r for r in reports if r['architecture']==ranking[0]),key=lambda r:(-r['validation']['macro_f1'],r['seed']))['seed']
    atomic_json(root/'selection.json',dict(ranking=ranking,winner=ranking[0],seed=winner_seed,criterion='Mean validation macro-F1 architecture, lexical tie-break; highest validation macro-F1 seed, lower seed tie-break',test_used=False))
    device=torch.device(a.device);loader=DataLoader(Subset(test,test_ids,tfms(False)),batch_size=a.batch_size,num_workers=a.workers)
    for r in reports:
        out=root/f"{r['architecture']}_seed{r['seed']}";model,_=make_model(r['architecture'],False,a.dino_revision);model.load_state_dict(torch.load(out/'model.pt',map_location=device,weights_only=True));model.to(device)
        z,y=predict(model,loader,device);r['test']=evaluate(z,y,r['temperature'],r['threshold']);save_predictions(out/'test_predictions.npz',z,y,test,test_ids);atomic_json(out/'report.json',r);del model
    (root/'summary.json').write_text(json.dumps(reports,indent=2));print('Completed:',root/'summary.json')
if __name__=='__main__':main()
