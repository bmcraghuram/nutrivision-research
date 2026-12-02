"""Two-stage EfficientNetV2 fine-tuning with isolated calibration and test splits."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
from .research_utils import validate_manifest, fit_temperature, softmax, select_threshold
from .evaluate_predictions import load_predictions, metrics
from .core import read_image, prepare


def pixels(path, condition='clean'):
    image, _ = read_image(Path(path).read_bytes())
    image = Image.fromarray(prepare(image)[0].astype(np.uint8))
    if condition == 'blur':
        image = image.filter(ImageFilter.GaussianBlur(2))
    elif condition in ('dark', 'bright'):
        image = ImageEnhance.Brightness(image).enhance(.5 if condition == 'dark' else 1.5)
    elif condition != 'clean':
        raise ValueError('Unknown condition')
    return np.asarray(image, dtype=np.float32)


def build_model(tf, class_count, seed=42, weights='imagenet'):
    inputs = tf.keras.Input(shape=(224, 224, 3), name='rgb_pixels')
    x = tf.keras.layers.RandomFlip('horizontal', seed=seed)(inputs)
    x = tf.keras.layers.RandomRotation(.05, seed=seed + 1)(x)
    x = tf.keras.layers.RandomZoom(.1, seed=seed + 2)(x)
    base = tf.keras.applications.EfficientNetV2B0(include_top=False, weights=weights, input_tensor=x,
                                                include_preprocessing=True)
    for layer in base.layers:
        layer.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D(name='food_pool')(base.output)
    x = tf.keras.layers.Dropout(.3, seed=seed + 3, name='food_dropout')(x)
    outputs = tf.keras.layers.Dense(class_count, name='food_logits')(x)
    return tf.keras.Model(inputs, outputs), base


def dataset(tf, rows, indexes, batch_size, seed, training=False):
    def generate():
        for row in rows:
            yield pixels(row['absolute_path']), np.eye(len(indexes), dtype=np.float32)[indexes[row['class_name']]]
    ds = tf.data.Dataset.from_generator(generate, output_signature=(
        tf.TensorSpec((224, 224, 3), tf.float32), tf.TensorSpec((len(indexes),), tf.float32)))
    ds = ds.apply(tf.data.experimental.assert_cardinality(len(rows)))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    ds = ds.with_options(options)
    if training:
        ds = ds.shuffle(min(len(rows), 2048), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(1)


def predict_rows(model, rows, batch_size, condition='clean'):
    output = []
    for start in range(0, len(rows), batch_size):
        batch = np.stack([pixels(r['absolute_path'], condition) for r in rows[start:start + batch_size]])
        output.append(np.asarray(model(batch, training=False)))
    return np.concatenate(output)


def run(args):
    if args.head_epochs < 1 or args.fine_epochs < 1 or args.batch_size < 1 or not 0 < args.coverage <= 1:
        raise ValueError('Epochs and batch size must be positive; coverage must be in (0,1].')
    rows, classes = validate_manifest(args.manifest)
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new or empty run directory.')
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    output.mkdir(parents=True, exist_ok=True)
    indexes = {c: i for i, c in enumerate(classes)}
    split = {s: [r for r in rows if r['split'] == s] for s in ('train', 'calibration', 'validation', 'test')}
    validation_id = [r for r in split['validation'] if r['class_name'] in indexes]
    train_ds = dataset(tf, split['train'], indexes, args.batch_size, args.seed, True)
    val_ds = dataset(tf, validation_id, indexes, args.batch_size, args.seed)
    model, base = build_model(tf, len(classes), args.seed, None if args.random_weights else 'imagenet')
    histories = {}
    def fit(stage, epochs, learning_rate):
        model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
                      loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=.1),
                      metrics=[tf.keras.metrics.CategoricalAccuracy(name='accuracy')])
        callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
                     tf.keras.callbacks.CSVLogger(str(output / f'{stage}_history.csv')),
                     tf.keras.callbacks.TerminateOnNaN()]
        histories[stage] = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                                    callbacks=callbacks, shuffle=False, verbose=2).history
    fit('head', args.head_epochs, 1e-3)
    # Fine-tune the final backbone stage; keep BatchNorm statistics fixed.
    for layer in base.layers:
        layer.trainable = layer.name.startswith(('block6', 'top_')) and not isinstance(layer, tf.keras.layers.BatchNormalization)
    fit('fine', args.fine_epochs, 1e-5)
    model_path = output / 'model.keras'
    model.save(model_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    cal = split['calibration']
    cal_logits = predict_rows(model, cal, args.batch_size)
    temperature, details = fit_temperature(cal_logits, [indexes[r['class_name']] for r in cal])
    val_logits = predict_rows(model, validation_id, args.batch_size)
    thresholds = {name: select_threshold(softmax(val_logits, t), args.coverage)
                  for name, t in [('raw', 1.), ('calibrated', temperature)]}
    registry = {'classes': classes, 'temperature': temperature, 'threshold': thresholds['calibrated'],
                'comparison_thresholds': thresholds, 'model_sha256': digest,
                'input': 'RGB 224x224 pixels in [0,255]; EfficientNetV2 preprocessing inside model',
                'seed': args.seed, 'target_validation_coverage': args.coverage, **details}
    (output / 'calibration.json').write_text(json.dumps(registry, indent=2) + '\n')
    from .policy import freeze
    freeze(output, output / 'policy.json')
    # Training, calibration, and decision policy are finalized before test scoring.
    with (output / 'predictions.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['model', 'condition', 'sample_id', 'split', 'is_id', 'y_true'] + ['prob_' + c for c in classes])
        for condition in ('clean', 'blur', 'dark', 'bright'):
            z = predict_rows(model, split['test'], args.batch_size, condition)
            for name, t in [('raw', 1.), ('calibrated', temperature)]:
                for row, p in zip(split['test'], softmax(z, t)):
                    known = row['class_name'] in indexes
                    writer.writerow([name, condition, row['sample_id'], 'test', int(known),
                                     row['class_name'] if known else '', *p.tolist()])
    groups, labels = load_predictions(output / 'predictions.csv')
    results = [{'model': name, 'condition': condition, **metrics(group, labels, threshold=thresholds[name])}
               for (name, condition), group in sorted(groups.items())]
    (output / 'metrics.json').write_text(json.dumps({'seed': args.seed, 'results': results}, indent=2, allow_nan=False) + '\n')
    provenance = {'arguments': vars(args), 'python': platform.python_version(), 'tensorflow': tf.__version__,
                  'numpy': np.__version__, 'manifest_sha256': hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                  'images': rows, 'training_history': histories,
                  'corruptions_after_resize': {'blur': 'Gaussian radius 2', 'dark': 'brightness x0.5', 'bright': 'brightness x1.5'},
                  'note': 'Single seed; confidence threshold is not a guarantee of OOD detection. Pretraining overlap unaudited.'}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Run complete: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest')
    parser.add_argument('--output', required=True)
    parser.add_argument('--head-epochs', type=int, default=5)
    parser.add_argument('--fine-epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--coverage', type=float, default=.8)
    parser.add_argument('--random-weights', action='store_true', help='Smoke testing only; disables pretrained weight download.')
    run(parser.parse_args())
