"""Numerical/software contracts, never a substitute for real-image experiments."""
import os
import unittest
from unittest.mock import patch
import numpy as np
from research.phase4.metrics import average_precision,fpr95,evaluate


class StatisticalContracts(unittest.TestCase):
    def test_single_geometry_score_does_not_require_other_detector_banks(self):
        from research.phase2.rejection import geometry_scores
        x=np.array([[1.,0.]]);bank={'prototypes':np.array([[1.,0.],[0.,1.]])}
        result=geometry_scores(x,bank,methods=('embedding_distance',));self.assertEqual(result['embedding_distance'][0],1.)
    def test_fingerprints_support_valid_small_official_images(self):
        import io
        from PIL import Image
        from research.phase3.acquire_external import fingerprints
        stream=io.BytesIO();Image.new('RGB',(96,64)).save(stream,format='JPEG')
        result=fingerprints(stream.getvalue());self.assertEqual(result['width'],96);self.assertEqual(len(result['pixel_sha256']),64)
    def test_tied_average_precision_matches_threshold_groups(self):
        y=np.array([1,0,1,0],bool);score=np.array([1.,1.,0.,0.])
        self.assertEqual(average_precision(y,score),.5)
        from sklearn.metrics import average_precision_score
        self.assertEqual(average_precision(y,score),average_precision_score(y,score))
        self.assertEqual(fpr95(y,score),1.)
    def test_unknown_only_scope_has_no_invented_accuracy(self):
        result=evaluate(np.zeros((3,10)),np.array([-1,-1,-1]),np.array([0.,1.,2.]),1.)
        self.assertIsNone(result['classification']);self.assertEqual(result['unknown_acceptance'],2/3)
    def test_weighted_f1_and_perclass_denominators(self):
        z=np.zeros((3,10));z[:,0]=1.;r=evaluate(z,np.array([0,0,1]),np.ones(3),.5)
        self.assertAlmostEqual(r['weighted_f1'],(2/3)*.8);self.assertAlmostEqual(r['macro_f1'],.08)
        self.assertEqual(r['per_class'][1]['recall'],0.)
    def test_temperature_fit_is_invariant_to_float32_storage(self):
        from research.fresh_benchmark.benchmark import fit_temperature
        z=np.random.default_rng(12).normal(size=(50,10)).astype('float32');y=np.arange(50)%10
        self.assertEqual(fit_temperature(z,y),fit_temperature(z.astype('float64'),y))


class OfflineContracts(unittest.TestCase):
    def test_transient_upstream_failure_has_one_bounded_retry(self):
        import io
        from urllib.error import HTTPError
        from nutrivision.nutrition_api import request_json
        from unittest.mock import Mock
        opener=Mock(side_effect=[HTTPError('https://example.org',503,'busy',{'Retry-After':'0'},None),io.BytesIO(b'{"status":1}')])
        self.assertEqual(request_json('https://example.org',opener=opener,user_agent='test'),{'status':1});self.assertEqual(opener.call_count,2)
    def test_product_http404_is_not_an_upstream_outage(self):
        from urllib.error import HTTPError
        from nutrivision.nutrition_api import request_json
        from unittest.mock import Mock
        opener=Mock(side_effect=HTTPError('https://example.org/api/v2/product/1',404,'not found',{},None))
        self.assertEqual(request_json('https://example.org/api/v2/product/1',opener=opener,user_agent='test'),{'status':0})
    def test_offline_lookup_never_calls_network(self):
        from nutrivision.nutrition_api import request_json,LookupError
        from unittest.mock import Mock
        opener=Mock()
        with patch.dict(os.environ,{'NUTRIVISION_OFFLINE':'1'}):
            with self.assertRaises(LookupError):request_json('https://example.org',opener=opener,user_agent='test')
        opener.assert_not_called()


if __name__=='__main__':unittest.main()
