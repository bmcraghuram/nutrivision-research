import base64
import io
from pathlib import Path
from threading import Lock
import numpy as np
from PIL import Image
from .core import prepare_views, summarize_probabilities
from .research_utils import softmax
from .policy import resolve_policy


class ModelService:
    def __init__(self, run_dir, policy_path=None):
        self.run_dir = Path(run_dir)
        self.policy_path = policy_path
        self.policy = None
        self.model = None
        self.calibration = None
        self.lock = Lock()
        self.error = 'No trained model is configured.'

    def load(self):
        self.model = self.calibration = self.policy = None
        self.error = 'No trained model is configured.'
        model_path = self.run_dir / 'model.keras'
        calibration_path = self.run_dir / 'calibration.json'
        if not model_path.is_file() or not calibration_path.is_file():
            return
        try:
            import tensorflow as tf
            calibration = resolve_policy(self.run_dir, self.policy_path)
            model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
            if tuple(model.input_shape[1:]) != (224, 224, 3) or model.output_shape[-1] != len(calibration.classes):
                raise ValueError('Unsupported model input or output shape.')
            activation = getattr(model.layers[-1], 'activation', None)
            if getattr(activation, '__name__', '') != 'linear':
                raise ValueError('Expected raw-logit model output, not softmax probabilities.')
            self.model, self.calibration, self.policy, self.error = model, calibration, calibration, None
        except Exception:
            self.error = 'Model could not be loaded; check the run artifacts and server logs.'
            import logging
            logging.getLogger(__name__).exception('Model startup failed')

    def status(self):
        return {'ready': self.model is not None, 'detail': self.error,
                'explanation_available': self.model is not None,
                'classes': list(self.calibration.classes) if self.calibration else [],
                'model_sha256': self.calibration.model_sha256 if self.calibration else None,
                'policy': self.policy.payload() if self.policy else None,
                'policy_sha256': self.policy.digest if self.policy else None}

    def predict(self, image, explain=False):
        if self.model is None:
            raise RuntimeError(self.error)
        with self.lock:
            array = prepare_views(image, self.policy.method)
            logits = np.asarray(self.model(array, training=False))
            if logits.shape != (len(array), len(self.policy.classes)):
                raise ValueError('Unexpected logit dimensions.')
            probabilities = softmax(logits, self.policy.temperature).mean(axis=0)
            result = summarize_probabilities(probabilities, self.policy)
            result.update(probabilities=probabilities.tolist(), classes=list(self.policy.classes),
                          policy_sha256=self.policy.digest, policy_method=self.policy.method,
                          calibration_sha256=self.policy.calibration_sha256,
                          explanation_scope='full_image_logits' if explain else None)
            result['model_sha256'] = self.calibration.model_sha256
            result['heatmap_png'] = self.gradcam(array[:1], int(np.argmax(probabilities))) if explain else None
        return result

    def gradcam(self, array, class_index):
        import tensorflow as tf
        # The training builder keeps the backbone graph flat so this activation is connected.
        grad_model = tf.keras.Model(self.model.input, [self.model.get_layer('top_activation').output, self.model.output])
        with tf.GradientTape() as tape:
            conv, logits = grad_model(array, training=False)
            score = logits[:, class_index]
        grads = tape.gradient(score, conv)
        if grads is None:
            raise RuntimeError('Model has no differentiable activation path.')
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        heat = tf.maximum(tf.reduce_sum(conv[0] * weights, axis=-1), 0).numpy()
        heat /= max(float(heat.max()), 1e-12)
        heat = np.asarray(Image.fromarray(np.uint8(heat * 255)).resize((224, 224), Image.Resampling.BILINEAR)) / 255
        color = np.stack([heat, .2 * (1 - heat), 1 - heat], axis=-1) * 255
        overlay = np.uint8(np.clip(.65 * array[0] + .35 * color, 0, 255))
        buffer = io.BytesIO()
        Image.fromarray(overlay).save(buffer, format='PNG')
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()
