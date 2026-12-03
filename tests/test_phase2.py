"""Numerical/software contracts; synthetic fixtures are not research performance."""
import unittest
from unittest.mock import patch
import numpy as np
from nutrivision.evaluate_predictions import metrics
from nutrivision.evaluate import diagnostics


class DecisionScoreTests(unittest.TestCase):
    def rows(self):
        return [dict(is_id=True,truth='a',source_class='a',probs=[.6,.4],confidence=.6,correct=True,acceptance_score=-1.),
                dict(is_id=False,truth='',source_class='u',probs=[.99,.01],confidence=.99,correct=False,acceptance_score=-10.)]

    def test_negative_distance_threshold_is_not_a_probability(self):
        rows=self.rows();result=metrics(rows,['a','b'],threshold=-3.)
        self.assertEqual(result['coverage_id'],1.)
        self.assertEqual(result['acceptance_rate_ood'],0.)
        self.assertEqual(result['id_ood_auroc_acceptance_score'],1.)
        self.assertEqual(result['id_ood_auroc_max_probability'],0.)
        self.assertEqual(diagnostics(rows,['a','b'],-3.)['per_class'][1]['acceptance'],0.)

    def test_mixed_and_nonfinite_score_domains_rejected(self):
        rows=self.rows();del rows[0]['acceptance_score']
        with self.assertRaises(ValueError):metrics(rows,['a','b'],threshold=-3.)
        rows=self.rows();rows[0]['acceptance_score']=float('nan')
        with self.assertRaises(ValueError):metrics(rows,['a','b'],threshold=-3.)
        rows=self.rows()
        for r in rows:del r['acceptance_score']
        with self.assertRaises(ValueError):metrics(rows,['a','b'],threshold=-3.)


class GeometryTests(unittest.TestCase):
    def test_distances_agree_with_explicit_reference_formulas(self):
        from research.phase2.rejection import fit_geometry,geometry_scores,unit
        rng=np.random.default_rng(7);training=rng.normal(size=(100,6));labels=np.repeat(np.arange(10),10)
        queries=rng.normal(size=(4,6));g=fit_geometry(training,labels,dimensions=3,k=3)
        values=geometry_scores(queries,g);x=unit(queries)
        np.testing.assert_allclose(g['pca_mean'],unit(training).mean(0),atol=1e-12)
        expected=np.sort(x.astype('float32')@g['references'].T,axis=1)[:,-3]
        np.testing.assert_allclose(values['nearest_neighbor'],expected,atol=1e-6)
        projection=(x-g['pca_mean'])@g['pca_components'].T
        expected=-np.array([min((v-m)@g['precision']@(v-m) for m in g['means']) for v in projection])
        np.testing.assert_allclose(values['mahalanobis'],expected,atol=1e-10)

    def test_threshold_preserves_ties_and_orientation(self):
        from research.phase2.rejection import threshold
        values=np.array([-10.,-2.,-2.,-1.,0.]);cutoff=threshold(values,.8)
        self.assertEqual(cutoff,-2.)
        self.assertEqual(int((values>=cutoff).sum()),4)


class PublishedAnalysisTests(unittest.TestCase):
    def test_float32_saved_logits_are_analyzed_in_float64(self):
        from research.phase2.analyze import performance,probabilities
        z=np.random.default_rng(17).normal(size=(4,10)).astype('float32');y=np.arange(4)
        actual=performance(z,y,1.,np.ones(4),0.)['nll']
        reference=float(-np.log(probabilities(z,1.)[np.arange(4),y]).mean())
        self.assertAlmostEqual(actual,reference,places=12)
    def test_zero_observed_errors_do_not_imply_zero_binomial_uncertainty(self):
        from research.phase2.analyze import binomial_interval
        result=binomial_interval(0,296)
        self.assertEqual(result['lower_95'],0.)
        self.assertGreater(result['upper_95'],.01)
        self.assertLess(result['upper_95'],.02)
        self.assertEqual(binomial_interval(296,296)['upper_95'],1.)
    def test_rank_auc_gives_half_credit_to_cross_class_ties(self):
        from research.phase2.analyze import auc
        self.assertAlmostEqual(auc(np.array([True,True,True,False,False]),np.array([0.,1.,1.,1.,2.])),1/6)
        self.assertEqual(auc(np.array([True,False]),np.array([1.,0.])),1.)

    def test_extreme_wrong_logits_preserve_raw_nll_instead_of_clipping(self):
        from research.phase2.analyze import performance
        result=performance(np.array([[10000.,0.,0.,0.,0.,0.,0.,0.,0.,0.]]),np.array([1]),1.,np.array([1.]),0.)
        self.assertEqual(result['nll'],10000.)
        self.assertEqual(result['brier'],2.)


class RecoveryAndUnfreezingTests(unittest.TestCase):
    def test_reader_retries_windows_share_locks_but_rejects_corrupt_json(self):
        from research.phase2.io import read_json
        with patch('research.phase2.io.Path.read_text',side_effect=[PermissionError('busy'),'{"complete": true}']),patch('research.phase2.io.time.sleep'):
            self.assertEqual(read_json('progress.json'),{'complete':True})
        with patch('research.phase2.io.Path.read_text',return_value='corrupt'):
            with self.assertRaises(ValueError):read_json('progress.json')

    def test_temporary_windows_lock_retried_but_permanent_failure_raised(self):
        from research.phase2.io import replace_with_retry
        with patch('research.phase2.io.os.replace',side_effect=[PermissionError('busy'),None]) as replace,patch('research.phase2.io.time.sleep'):
            replace_with_retry('temporary','destination');self.assertEqual(replace.call_count,2)
        with patch('research.phase2.io.os.replace',side_effect=PermissionError('busy')) as replace,patch('research.phase2.io.time.sleep'):
            with self.assertRaises(PermissionError):replace_with_retry('temporary','destination')
            self.assertEqual(replace.call_count,100)

    def test_progressive_stages_and_bn_statistics_are_explicit(self):
        from torch import nn
        from research.phase2.adapt import configure
        model=nn.Module();model.encoder=nn.Module()
        model.encoder.features=nn.Sequential(*[nn.Sequential(nn.Linear(2,2),nn.BatchNorm1d(2)) for _ in range(3)])
        model.encoder.norm=nn.LayerNorm(2);model.head=nn.Linear(2,10)
        configure(model,'swin_t','progressive',0)
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        configure(model,'swin_t','progressive',2)
        self.assertTrue(all(p.requires_grad for p in model.encoder.features[-1].parameters()))
        self.assertFalse(any(p.requires_grad for p in model.encoder.features[0].parameters()))
        configure(model,'swin_t','progressive',5)
        self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))
        configure(model,'swin_t','full',0)
        self.assertTrue(all(not m.training for m in model.encoder.modules() if isinstance(m,nn.BatchNorm1d)))
        configure(model,'swin_t','full_train_bn',0)
        self.assertTrue(all(m.training for m in model.encoder.modules() if isinstance(m,nn.BatchNorm1d)))


if __name__=='__main__':unittest.main()
