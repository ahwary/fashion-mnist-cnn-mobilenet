import sys
import time
from utils.data_loader import load_fashion_mnist
from utils.cnn_model import prepare_data_for_cnn
from utils.model_evaluation import evaluate_binary_model, save_complete_model
from utils.binary_utils import create_binary_labels, BINARY_CLASS_NAMES
from utils.finetune_model import (
    build_finetune_binary_model,
    train_finetune_phase1,
    unfreeze_and_finetune,
    combine_histories
)
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    try:
        # Load data
        logger.info("Starting Fashion MNIST data loading...")
        x_train, y_train, x_val, y_val, x_test, y_test, class_names = load_fashion_mnist()

        # Prepare for CNN input shape (28x28x1)
        # The finetune model handles resizing to 32x32 internally
        logger.info("=== Preparing Data ===")
        x_train_cnn, x_val_cnn, x_test_cnn = prepare_data_for_cnn(x_train, x_val, x_test)

        # TASK 2 — Binary classification (Footwear vs Non-Footwear)
        logger.info("\n" + "="*60)
        logger.info("TASK 2: Fine-Tune MobileNetV2 — Binary (Footwear vs Non-Footwear)")
        logger.info("="*60)

        y_train_bin, y_val_bin, y_test_bin = create_binary_labels(y_train, y_val, y_test)

        model_bin, base_bin = build_finetune_binary_model()
        start_time = time.time()

        # Phase 1: frozen base
        model_bin, history_bin_p1 = train_finetune_phase1(
            model_bin, x_train_cnn, y_train_bin, x_val_cnn, y_val_bin,
            batch_size=64,
            epochs=10,
            checkpoint_path="./models/finetune_bin_phase1_best.keras",
            monitor_metric='val_binary_accuracy'
        )

        # Phase 2: unfreeze top layers
        model_bin, history_bin_p2 = unfreeze_and_finetune(
            model_bin, base_bin, x_train_cnn, y_train_bin, x_val_cnn, y_val_bin,
            batch_size=64,
            epochs=20,
            checkpoint_path="./models/finetune_bin_phase2_best.keras",
            monitor_metric='val_binary_accuracy',
            is_binary=True
        )

        elapsed = time.time() - start_time
        h, rem = divmod(elapsed, 3600); m, s = divmod(rem, 60)
        logger.info(f"Binary fine-tune total time: {int(h)}h {int(m)}m {s:.2f}s")

        history_bin_combined = combine_histories(history_bin_p1, history_bin_p2)

        logger.info("=== Evaluating Fine-Tuned Binary Model ===")
        evaluate_binary_model(model_bin, x_test_cnn, y_test_bin, BINARY_CLASS_NAMES, history=history_bin_combined)

        save_complete_model(model_bin, model_name="finetune_mobilenetv2_binary")

        logger.info("\nModel 2 (MobileNetV2 Fine-Tuning) — ALL TASKS COMPLETE ✓")

    except Exception as e:
        logger.error(f"Error in main execution: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()