import hashlib
import io
import math
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from .research_utils import softmax

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000


def read_image(data: bytes):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Upload a nonempty image under 8 MiB.')
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in ('JPEG', 'PNG', 'WEBP'):
                raise ValueError('Use JPEG, PNG, or WEBP.')
            if source.width * source.height > MAX_PIXELS:
                raise ValueError('Image exceeds 20 million pixels.')
            source.load()
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Image could not be decoded.') from exc
    return image, hashlib.sha256(data).hexdigest()


def prepare_views(image, method='full'):
    full = prepare(image)
    if method == 'full':
        return full
    if method != 'average':
        raise ValueError('Unknown inference method.')
    w, h = image.size
    cw, ch = max(1, round(.8 * w)), max(1, round(.8 * h))
    left, top = (w - cw) // 2, (h - ch) // 2
    crop = image.crop((left, top, left + cw, top + ch))
    return np.concatenate([full, prepare(crop)])


def prepare(image):
    # EfficientNetV2 includes its own preprocessing: input remains [0,255].
    return np.asarray(image.resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32)[None]


@dataclass(frozen=True)
class Calibration:
    classes: tuple
    temperature: float
    threshold: float
    model_sha256: str

    @classmethod
    def parse(cls, data):
        classes = data.get('classes', [])
        if not isinstance(classes, list) or len(classes) < 2 or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
            raise ValueError('Calibration requires unique class names.')
        temperature, threshold = float(data['temperature']), float(data['threshold'])
        if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Invalid calibration values.')
        digest = data['model_sha256']
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid model digest.')
        return cls(tuple(classes), temperature, threshold, digest)


def summarize(logits, calibration):
    z = np.asarray(logits, dtype=float)
    if z.shape != (1, len(calibration.classes)):
        raise ValueError('Model output and class registry disagree.')
    return summarize_probabilities(softmax(z, calibration.temperature)[0], calibration)


def summarize_probabilities(probabilities, calibration):
    probs = np.asarray(probabilities, dtype=float)
    if (probs.shape != (len(calibration.classes),) or not np.isfinite(probs).all() or
            np.any(probs < 0) or np.any(probs > 1) or not np.isclose(probs.sum(), 1, atol=1e-6)):
        raise ValueError('Invalid model probabilities.')
    order = np.argsort(-probs, kind='stable')[:5]
    confidence = float(probs[order[0]])
    entropy = float(np.clip(-np.sum(probs * np.log(np.clip(probs, 1e-15, 1))) / np.log(len(probs)), 0, 1))
    return {'decision': 'accepted' if confidence >= calibration.threshold else 'abstained',
            'predicted_class': calibration.classes[int(order[0])], 'confidence': confidence,
            'normalized_entropy': entropy, 'threshold': calibration.threshold,
            'temperature': calibration.temperature,
            'top_predictions': [{'label': calibration.classes[int(i)], 'probability': float(probs[i])} for i in order]}
