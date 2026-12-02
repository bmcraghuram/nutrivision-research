import unittest
import numpy as np
from benchmark import KNOWN, OOD_DEV, OOD_TEST, split_indices, fit_temperature, evaluate
class ProtocolTests(unittest.TestCase):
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
