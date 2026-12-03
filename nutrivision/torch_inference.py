"""Artifact-bound benchmark inference using the identical evaluation transform."""
import hashlib
import json
import logging
from pathlib import Path
from threading import Lock
from .core import Calibration, summarize_probabilities
from .policy import sha256
from .research_utils import softmax


class TorchPolicy:
    """Read-only policy interface shared with the application evaluator."""
    method='full'

    def __init__(self,data,digest):
        self._data=dict(data);self.digest=digest
        self.classes=tuple(data['classes']);self.temperature=data['temperature'];self.threshold=data['threshold']
        self.model_sha256=data['model_sha256'];self.calibration_sha256=data['calibration_sha256']

    def payload(self):
        return {**self._data,'method':self.method}


class TorchModelService:
    def __init__(self, run_dir):
        self.run_dir=Path(run_dir);self.lock=Lock();self.model=None
        self.error='No validated PyTorch deployment is configured.'

    def load(self):
        self.model=None
        try:
            import torch
            from research.fresh_benchmark.benchmark import make_model, tfms, KNOWN
            raw=(self.run_dir/'deployment.json').read_bytes();data=json.loads(raw)
            if data['schema_version']!=1 or data['preprocessing']!='torchvision-resize256-centercrop224-imagenet-v1':raise ValueError('Unsupported deployment contract')
            if sha256(self.run_dir/'model.pt')!=data['model_sha256']:raise ValueError('Checkpoint hash mismatch')
            cal=Calibration.parse(data)
            if cal.classes!=KNOWN:raise ValueError('Deployment class order differs from the benchmark head')
            model,_=make_model(data['architecture'],False,data.get('dino_revision'))
            model.load_state_dict(torch.load(self.run_dir/'model.pt',map_location='cpu',weights_only=True));model.eval()
            self.transform=tfms(False);self.calibration=cal;self.data=data
            self.digest=hashlib.sha256(raw).hexdigest();self.policy=TorchPolicy(data,self.digest);self.model=model;self.error=None
        except Exception:
            self.error='PyTorch model could not be loaded; inspect deployment artifacts and server logs.'
            logging.getLogger(__name__).exception('PyTorch startup failed')

    def status(self):
        return dict(ready=self.model is not None,detail=self.error,
                    explanation_available=False,
                    classes=list(self.calibration.classes) if self.model else [],
                    model_sha256=self.calibration.model_sha256 if self.model else None,
                    policy=self.data if self.model else None,policy_sha256=self.digest if self.model else None)

    def predict(self,image,explain=False):
        import torch
        if self.model is None:raise RuntimeError(self.error)
        with self.lock,torch.inference_mode():
            z=self.model(self.transform(image.convert('RGB')).unsqueeze(0)).numpy()
            probabilities=softmax(z,self.calibration.temperature)[0]
            result=summarize_probabilities(probabilities,self.calibration)
            result.update(probabilities=probabilities.tolist(),classes=list(self.calibration.classes),
                          model_sha256=self.calibration.model_sha256,policy_sha256=self.digest,
                          calibration_sha256=self.data['calibration_sha256'],policy_method='full',
                          heatmap_png=None,explanation_scope=None)
            return result


def model_service(run_dir,policy_path=None):
    if (Path(run_dir)/'deployment.json').is_file():
        if policy_path:raise ValueError('PyTorch deployment policy is fixed in deployment.json')
        try:
            version=json.loads((Path(run_dir)/'deployment.json').read_text()).get('schema_version')
        except (ValueError,OSError):version=None
        if version==2:
            from .feature_inference import FeatureModelService
            return FeatureModelService(run_dir)
        return TorchModelService(run_dir)
    from .inference import ModelService
    return ModelService(run_dir,policy_path)
