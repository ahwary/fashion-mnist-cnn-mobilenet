import sys
import time
import logging
from utils.data_loader import load_fashion_mnist
from utils.cnn_model import prepare_data_for_cnn
from utils.model_evaluation import evaluate_model, save_complete_model
from utils.finetune_model import (
    build_finetune_model,
    train_finetune_phase1,
    combine_histories
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    try:
        # Load & prepare data
        logger.info("Loading Fashion MNIST data...")
        x_train, y_train, x_val, y_val, x_test, y_test, class_names = load_fashion_mnist()
        x_train_cnn, x_val_cnn, x_test_cnn = prepare_data_for_cnn(x_train, x_val, x_test)

        logger.info("\n" + "="*60)
        logger.info("Fine-Tune MobileNetV2 — Multi-Class RETRAIN (extended)")
        logger.info("="*60)

        model_mc, base_mc = build_finetune_model()
        start_time = time.time()

        # Phase 1: Train head only
        # More epochs + more patience to ensure head is well-warmed-up before unfreezing
        model_mc, history_p1 = train_finetune_phase1(
            model_mc, x_train_cnn, y_train, x_val_cnn, y_val,
            batch_size=64,
            epochs=15,                                          # was 10 → increased
            checkpoint_path="./models/retrain_mc_phase1_best.keras",
            monitor_metric='val_sparse_categorical_accuracy'
        )

        # Phase 2: Fine-tune top layers
        # The model was still improving at epoch 20 last time, so give it 50 epochs
        # Patience raised to 8 so it doesn't stop too early
        from keras import callbacks
        from utils.data_augmentation import create_data_augmentation_generator
        import keras
        import os

        os.makedirs("./models", exist_ok=True)
        checkpoint_path_p2 = "./models/retrain_mc_phase2_best.keras"

        # Unfreeze more layers for more capacity to adapt
        base_mc.trainable = True
        for layer in base_mc.layers[:-30]:
            layer.trainable = False

        trainable_count = sum(1 for l in base_mc.layers if l.trainable)
        logger.info(f"Trainable base layers (Phase 2): {trainable_count} / {len(base_mc.layers)}")

        model_mc.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss='sparse_categorical_crossentropy',
            metrics=[keras.metrics.SparseCategoricalAccuracy()]
        )

        cb = [
            callbacks.ModelCheckpoint(
                checkpoint_path_p2,
                monitor='val_sparse_categorical_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            callbacks.EarlyStopping(
                monitor='val_sparse_categorical_accuracy',
                patience=8,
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

        datagen = create_data_augmentation_generator()
        datagen.fit(x_train_cnn)

        history_p2 = model_mc.fit(
            datagen.flow(x_train_cnn, y_train, batch_size=64, shuffle=True),
            epochs=50,
            validation_data=(x_val_cnn, y_val),
            callbacks=cb,
            steps_per_epoch=len(x_train_cnn) // 64
        )

        model_mc.load_weights(checkpoint_path_p2)
        logger.info("Phase 2 complete. Best weights loaded.")

        elapsed = time.time() - start_time
        h, rem = divmod(elapsed, 3600); m, s = divmod(rem, 60)
        logger.info(f"Total retrain time: {int(h)}h {int(m)}m {s:.2f}s")

        # ── Combine histories & evaluate ─────────────────────────────────────
        history_combined = combine_histories(history_p1, history_p2)

        logger.info("=== Evaluating Retrained Multi-Class Fine-Tune Model ===")
        evaluate_model(model_mc, x_test_cnn, y_test, class_names, history=history_combined)

        save_complete_model(model_mc, model_name="finetune_mobilenetv2_multiclass_v2")

        logger.info("\nMulti-class fine-tune retrain COMPLETE ✓")

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()