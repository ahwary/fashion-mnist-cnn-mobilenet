import sys
import time
import logging
from utils.data_loader import load_fashion_mnist
from utils.cnn_model import prepare_data_for_cnn, build_cnn_binary_model, train_binary_model
from utils.model_evaluation import evaluate_binary_model, save_complete_model
from utils.binary_utils import create_binary_labels, BINARY_CLASS_NAMES

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    try:
        # Load and prepare data
        logger.info("Loading Fashion MNIST data...")
        x_train, y_train, x_val, y_val, x_test, y_test, class_names = load_fashion_mnist()

        x_train_cnn, x_val_cnn, x_test_cnn = prepare_data_for_cnn(x_train, x_val, x_test)

        # Binary labels
        y_train_bin, y_val_bin, y_test_bin = create_binary_labels(y_train, y_val, y_test)

        # TASK 2 — Binary Classification (Footwear vs Non-Footwear)
        logger.info("\n" + "="*60)
        logger.info("TASK 2: CNN from Scratch — Binary Classification")
        logger.info("="*60)

        model_bin = build_cnn_binary_model()
        start_time = time.time()

        model_bin, history_bin = train_binary_model(
            model_bin,
            x_train_cnn, y_train_bin,
            x_val_cnn, y_val_bin,
            batch_size=128,
            epochs=40,
            augment=False
        )

        elapsed = time.time() - start_time
        h, rem = divmod(elapsed, 3600)
        m, s = divmod(rem, 60)
        logger.info(f"Binary training time: {int(h)}h {int(m)}m {s:.2f}s")

        logger.info("=== Evaluating Binary CNN Model ===")
        evaluate_binary_model(model_bin, x_test_cnn, y_test_bin, BINARY_CLASS_NAMES, history=history_bin)

        save_complete_model(model_bin, model_name="cnn_scratch_binary")

        logger.info("\nModel 1 Binary Task — COMPLETE ✓")

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
