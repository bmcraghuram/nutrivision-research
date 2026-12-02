import unittest
import numpy as np
from benchmark import KNOWN, OOD_DEV, OOD_TEST, split_indices, fit_temperature, evaluate
from validate_data import decontaminate
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch
import torch
from torch import nn
from PIL import Image
import benchmark
import json
from report import report as generate_report
class ProtocolTests(unittest.TestCase):
    def test_paired_report_rejects_changed_sample_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);runs=[]
            for arch in ('efficientnet_v2_s','convnext_tiny'):
                folder=root/f'{arch}_seed42';folder.mkdir()
                sample_ids=np.array(['known/a','known/b','unknown/a','unknown/b'])
                if arch=='convnext_tiny':sample_ids=sample_ids[[1,0,2,3]]
                np.savez_compressed(folder/'test_predictions.npz',indices=np.arange(4),source_classes=np.array(['a','a','u','u']),labels=np.array([0,0,-1,-1]),logits=np.zeros((4,10)),sample_ids=sample_ids,image_sha256=np.array(['0'*64]*4))
                runs.append(dict(architecture=arch,seed=42,temperature=1.,threshold=.8))
            (root/'summary.json').write_text(json.dumps(runs));(root/'selection.json').write_text(json.dumps(dict(winner='efficientnet_v2_s')))
            with self.assertRaisesRegex(ValueError,'Unpaired'):generate_report(root,20)
    def test_epoch_resume_matches_uninterrupted_optimization(self):
        class Images:
            classes=list(KNOWN+OOD_DEV)
            def __getitem__(self,i):return Image.new('RGB',(24,24),(i%255,50,20)),i%10
        def model(*args):
            head=nn.Sequential(nn.Dropout(.2),nn.Linear(3,10))
            return nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),head),head
        split=dict(train=list(range(20)),valid=list(range(20,30)),calibration=list(range(30,40)),ood_dev=list(range(40,50)))
        with tempfile.TemporaryDirectory() as tmp,patch.object(benchmark,'make_model',side_effect=model),patch.object(benchmark,'save_predictions'):
            args=SimpleNamespace(output=str(Path(tmp)/'continuous'),resume=False,device='cpu',random_init=False,dino_revision=None,
                workers=0,batch_size=5,head_epochs=1,epochs=2,lr=.001,head_lr=.01,no_augmentation=False,label_smoothing=.1)
            benchmark.train_one(args,'fixture',42,Images(),split,None)
            expected=torch.load(Path(args.output)/'fixture_seed42/last.pt',weights_only=False)
            args.output=str(Path(tmp)/'interrupted');original=benchmark.atomic_save
            def interrupt(payload,path):
                original(payload,path)
                if Path(path).name=='last.pt' and payload['phase']=='finetune' and payload['epoch']==0:raise RuntimeError('simulated interruption')
            with patch.object(benchmark,'atomic_save',side_effect=interrupt),self.assertRaises(RuntimeError):benchmark.train_one(args,'fixture',42,Images(),split,None)
            args.resume=True
            benchmark.train_one(args,'fixture',42,Images(),split,None)
            actual=torch.load(Path(args.output)/'fixture_seed42/last.pt',weights_only=False)
            self.assertEqual(expected['history'],actual['history'])
            for key in expected['model']:torch.testing.assert_close(expected['model'][key],actual['model'][key],rtol=0,atol=0)
    def test_decontamination_preserves_test_over_fitting(self):
        root=Path('images')
        base=SimpleNamespace(_image_files=[root/'a/one.jpg',root/'a/two.jpg'],_images_folder=root)
        test=SimpleNamespace(_image_files=[root/'a/test.jpg'],_images_folder=root)
        manifest=[dict(id=i,sha256=str(n),pixel_sha256=str(n),dhash=str(dh)) for i,n,dh in [('a/one',1,0),('a/two',2,2**64-1),('a/test',1,0)]]
        split=dict(train=[0,1],valid=[],calibration=[],ood_dev=[])
        result,ids,excluded=decontaminate(base,test,split,[0],dict(images_manifest=manifest))
        self.assertEqual(result['train'],[1]);self.assertEqual(ids,[0]);self.assertEqual(excluded[0]['id'],'a/one')
    def test_splits(self):
        names=list(KNOWN+OOD_DEV+OOD_TEST); labels=np.repeat(np.arange(len(names)),20)
        s=split_indices(labels,names); self.assertEqual(s,split_indices(labels,names))
        all_ids=[i for v in s.values() for i in v];self.assertEqual(len(all_ids),len(set(all_ids)))
        self.assertEqual(len(s['train']),160);self.assertFalse(set(OOD_DEV)&set(OOD_TEST))
    def test_metrics(self):
        z=np.eye(10)*8;y=np.arange(10);T=fit_temperature(z,y);self.assertGreater(T,0)
        result=evaluate(np.vstack([z,np.zeros((10,10))]),np.r_[y,np.full(10,-1)],1,.8)
        self.assertEqual(result['accuracy'],1);self.assertEqual(result['unknown_acceptance'],0);self.assertEqual(result['ood_auroc'],1)
if __name__=='__main__':unittest.main()
