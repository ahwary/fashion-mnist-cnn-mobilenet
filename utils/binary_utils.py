import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Footwear: Sandal (5), Sneaker (7), Ankle boot (9)
FOOTWEAR_CLASSES = [5, 7, 9]
BINARY_CLASS_NAMES = ['Non-Footwear', 'Footwear']


def create_binary_labels(y_train, y_val, y_test):
    # Convert multi-class labels to binary: Footwear (1) vs Non-Footwear (0)
    y_train_bin = np.isin(y_train, FOOTWEAR_CLASSES).astype(np.int32)
    y_val_bin   = np.isin(y_val,   FOOTWEAR_CLASSES).astype(np.int32)
    y_test_bin  = np.isin(y_test,  FOOTWEAR_CLASSES).astype(np.int32)

    logger.info("Binary labels created — Footwear: Sandal, Sneaker, Ankle boot")
    logger.info(f"  Train  → Non-Footwear: {np.sum(y_train_bin == 0):,} | Footwear: {np.sum(y_train_bin == 1):,}")
    logger.info(f"  Val    → Non-Footwear: {np.sum(y_val_bin   == 0):,} | Footwear: {np.sum(y_val_bin   == 1):,}")
    logger.info(f"  Test   → Non-Footwear: {np.sum(y_test_bin  == 0):,} | Footwear: {np.sum(y_test_bin  == 1):,}")

    return y_train_bin, y_val_bin, y_test_bin