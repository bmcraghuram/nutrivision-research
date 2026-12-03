"""Frozen-feature development candidate with an artifact-bound rejection rule."""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from threading import Lock
from .core import Calibration, summarize_probabilities
from .policy import sha256
from .research_utils import softmax


def encoder_digest(model):
    h=hashlib.sha256()
    for name,value in sorted(model.encoder.state_dict().items()):
        h.update(name.encode());h.update(str(tuple(value.shape)).encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class FeaturePolicy:
    def __init__(self,data,digest):
        self.data=data;self.digest=digest;self.classes=tuple(data['classes'])
        self.temperature=data['temperature'];self.threshold=data['rejection_threshold'];self.method=data['rejection_method']
        self.model_sha256=data['model_sha256'];self.calibration_sha256=data['calibration_sha256']

    def payload(self):
        return {**self.data,'method':self.method,'threshold':self.threshold,'probability_threshold':self.data['threshold']}


class FeatureModelService:
    def __init__(self,run_dir):
        self.run_dir=Path(run_dir);self.lock=Lock();self.model=None;self.error='No feature model loaded.'

    def verify_artifacts(self):
        if sha256(self.run_dir/'model.pt')!=self.data['model_sha256'] or sha256(self.run_dir/'geometry.npz')!=self.data['geometry_sha256']:
            raise ValueError('Feature classifier or geometry artifact changed')

    def load(self):
        self.model=None
        try:
            import numpy as np
            import torch
            from research.phase2.common import FeatureClassifier, KNOWN, tfms
            from research.phase2.rejection import METHODS
            raw=(self.run_dir/'deployment.json').read_bytes();data=json.loads(raw)
            expected=os.environ.get('NUTRIVISION_EXPECTED_POLICY_SHA256')
            if expected and hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Deployment metadata differs from the configured policy hash')
            if data['schema_version']!=2 or data['kind']!='frozen_feature_classifier':raise ValueError('Unsupported feature contract')
            if data['preprocessing']!='EXIF RGB resize256 center224 ImageNet; L2 encoder vector':raise ValueError('Unsupported feature preprocessing')
            if tuple(data['classes'])!=KNOWN or data['rejection_method'] not in METHODS:raise ValueError('Unsupported class order or decision score')
            if not math.isfinite(data['rejection_threshold']):raise ValueError('Nonfinite rejection threshold')
            self.data=data;self.verify_artifacts();calibration=Calibration.parse(data)
            model=FeatureClassifier(data['architecture'],False,data.get('dino_revision'))
            model.load_state_dict(torch.load(self.run_dir/'model.pt',map_location='cpu',weights_only=True));model.eval()
            if encoder_digest(model)!=data['encoder_tensor_sha256']:raise ValueError('Encoder does not match the geometry lineage')
            with np.load(self.run_dir/'geometry.npz',allow_pickle=False) as a:self.geometry={k:a[k] for k in a.files}
            dimension=model.head.in_features;components=self.geometry['pca_components'].shape[0]
            if (self.geometry['pca_mean'].shape!=(dimension,) or self.geometry['pca_components'].shape!=(components,dimension)
                or self.geometry['means'].shape!=(10,components) or self.geometry['precision'].shape!=(components,components)
                or self.geometry['prototypes'].shape!=(10,dimension) or self.geometry['references'].ndim!=2
                or self.geometry['references'].shape[1]!=dimension or not 1<=int(self.geometry['k'])<=len(self.geometry['references'])
                or any(not np.isfinite(value).all() for value in self.geometry.values())):
                raise ValueError('Invalid geometry dimensions or values')
            self.transform=tfms(False);self.calibration=calibration;self.digest=hashlib.sha256(raw).hexdigest()
            self.policy=FeaturePolicy(data,self.digest);self.model=model;self.error=None
        except Exception:
            self.error='Feature classifier could not be loaded; inspect the artifact registry and server logs.'
            logging.getLogger(__name__).exception('Feature model startup failed')

    def status(self):
        return dict(ready=self.model is not None,detail=self.error,explanation_available=False,
                    stage='frozen Phase 2 candidate; see separate evaluation records',classes=list(self.calibration.classes) if self.model else [],
                    model_sha256=self.calibration.model_sha256 if self.model else None,
                    policy=self.policy.payload() if self.model else None,policy_sha256=self.digest if self.model else None)

    def predict(self,image,explain=False):
        import torch
        from research.phase2.rejection import classifier_scores, geometry_scores
        if self.model is None:raise RuntimeError(self.error)
        with self.lock,torch.inference_mode():
            features=self.model.embed(self.transform(image.convert('RGB')).unsqueeze(0))
            logits=self.model.head(features).numpy();probabilities=softmax(logits,self.calibration.temperature)[0]
            method=self.data['rejection_method']
            scores=classifier_scores(logits,self.calibration.temperature) if method in ('confidence','inverse_entropy','energy') else geometry_scores(features.numpy(),self.geometry,methods=(method,))
            value=float(scores[method][0]);cutoff=self.data['rejection_threshold']
            result=summarize_probabilities(probabilities,self.calibration)
            result.update(decision='accepted' if value>=cutoff else 'abstained',acceptance_score=value,acceptance_threshold=cutoff,acceptance_method=method,
                          probabilities=probabilities.tolist(),classes=list(self.calibration.classes),model_sha256=self.data['model_sha256'],
                          policy_sha256=self.digest,calibration_sha256=self.data['calibration_sha256'],policy_method=method,
                          explanation_scope=None,heatmap_png=None,research_stage='development_candidate')
            return result
