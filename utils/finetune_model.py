import os
import logging
import tensorflow as tf
import keras
from keras import layers, models, callbacks
from keras.src.applications.mobilenet_v2 import MobileNetV2
from .data_augmentation import create_data_augmentation_generator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _build_mobilenet_base(freeze=True):
    # Shared helper: builds MobileNetV2 base with optional freezing
    base = MobileNetV2(input_shape=(32, 32, 3), include_top=False, weights='imagenet')
    base.trainable = not freeze
    return base


def build_finetune_model():
    # MobileNetV2 fine-tune model for 10-class classification
    inputs = layers.Input(shape=(28, 28, 1))
    x = layers.Resizing(32, 32)(inputs)                                    # 28x28 → 32x32
    x = layers.Lambda(lambda t: tf.repeat(t, 3, axis=-1))(x)              # grayscale → RGB
    x = layers.Rescaling(scale=2.0, offset=-1.0)(x)                       # [0,1] → [-1,1] (MobileNetV2 expected range)

    base_model = _build_mobilenet_base(freeze=True)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(10, activation='softmax')(x)

    model = models.Model(inputs, outputs, name='mobilenetv2_multiclass')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=[keras.metrics.SparseCategoricalAccuracy()]
    )
    model.summary()
    return model, base_model


def build_finetune_binary_model():
    # MobileNetV2 fine-tune model for binary classification (Footwear vs Non-Footwear)
    inputs = layers.Input(shape=(28, 28, 1))
    x = layers.Resizing(32, 32)(inputs)
    x = layers.Lambda(lambda t: tf.repeat(t, 3, axis=-1))(x)
    x = layers.Rescaling(scale=2.0, offset=-1.0)(x)

    base_model = _build_mobilenet_base(freeze=True)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs, outputs, name='mobilenetv2_binary')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['binary_accuracy']
    )
    model.summary()
    return model, base_model


def _get_callbacks(checkpoint_path, monitor_metric):
    return [
        callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor=monitor_metric,
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=5,
            mode='max',
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            verbose=1
        )
    ]


def train_finetune_phase1(model, x_train, y_train, x_val, y_val,
                           batch_size=64, epochs=10,
                           checkpoint_path="./models/finetune_phase1_best.keras",
                           monitor_metric='val_sparse_categorical_accuracy'):
    # Phase 1: Train only the new classification head, base weights frozen
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    logger.info("=== Fine-tune Phase 1: Training head only (base frozen) ===")

    datagen = create_data_augmentation_generator()
    datagen.fit(x_train)

    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=batch_size, shuffle=True),
        epochs=epochs,
        validation_data=(x_val, y_val),
        callbacks=_get_callbacks(checkpoint_path, monitor_metric),
        steps_per_epoch=len(x_train) // batch_size
    )

    model.load_weights(checkpoint_path)
    logger.info("Phase 1 complete. Best weights loaded.")
    return model, history


def unfreeze_and_finetune(model, base_model, x_train, y_train, x_val, y_val,
                           batch_size=64, epochs=20,
                           checkpoint_path="./models/finetune_phase2_best.keras",
                           monitor_metric='val_sparse_categorical_accuracy',
                           is_binary=False):
    # Phase 2: Unfreeze last 20 MobileNetV2 layers and fine-tune with low LR
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    logger.info("=== Fine-tune Phase 2: Unfreezing last 20 base layers (lr=1e-5) ===")

    # Unfreeze only the top layers of the base
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    trainable_count = sum(1 for l in base_model.layers if l.trainable)
    logger.info(f"Trainable base layers: {trainable_count} / {len(base_model.layers)}")

    # Recompile with much lower learning rate to avoid destroying pretrained weights
    if is_binary:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss='binary_crossentropy',
            metrics=['binary_accuracy']
        )
    else:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss='sparse_categorical_crossentropy',
            metrics=[keras.metrics.SparseCategoricalAccuracy()]
        )

    datagen = create_data_augmentation_generator()
    datagen.fit(x_train)

    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=batch_size, shuffle=True),
        epochs=epochs,
        validation_data=(x_val, y_val),
        callbacks=_get_callbacks(checkpoint_path, monitor_metric),
        steps_per_epoch=len(x_train) // batch_size
    )

    model.load_weights(checkpoint_path)
    logger.info("Phase 2 fine-tuning complete. Best weights loaded.")
    return model, history


def combine_histories(h1, h2):
    # Merge two Keras History objects for full training curve visualization
    combined = {k: h1.history[k] + h2.history[k] for k in h1.history}
    class _CombinedHistory:
        def __init__(self, d):
            self.history = d
    return _CombinedHistory(combined)
