# Fashion MNIST CNN vs MobileNetV2

Deep-learning benchmark comparing a custom CNN trained from scratch against MobileNetV2 transfer learning on Fashion MNIST. The project includes binary footwear/non-footwear classification and multiclass classification across all 10 Fashion MNIST classes.

## Highlights

- Custom CNN from scratch for binary and multiclass classification.
- MobileNetV2 transfer-learning / fine-tuning experiments.
- Binary CNN test accuracy: 99.93%.
- MobileNetV2 binary test accuracy: 99.61%.
- Multiclass CNN test accuracy: 92.53%.
- Training logs and model-evaluation utilities included.

## Tech Stack

- Python
- TensorFlow / Keras
- scikit-learn
- NumPy
- Matplotlib

## Repository Structure

```text
main_binary_scratch.py          Binary CNN from scratch
main_binary_finetune.py         Binary MobileNetV2 fine-tuning
main_multiclass_scratch.py      Multiclass CNN from scratch
main_multiclass_finetune.py     Multiclass MobileNetV2 fine-tuning
utils/                          Data loading, augmentation, model, evaluation helpers
Logs of Training (Outputs)/     Training/evaluation logs
requirements.txt                Python dependencies
```

## How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main_binary_scratch.py
```

Run the other `main_*.py` files for the remaining experiments.

## Results

| Experiment | Test Result |
|---|---:|
| Binary CNN from scratch | 99.93% accuracy |
| Binary MobileNetV2 fine-tuning | 99.61% accuracy |
| Multiclass CNN from scratch | 92.53% accuracy |

The training logs are kept in `Logs of Training (Outputs)/` as evidence for the reported results.

## My Role

I implemented the training scripts, model utilities, evaluation pipeline, and experiment comparison.

## Limitations and Next Steps

- Export confusion matrices and sample predictions as images.
- Add a short notebook for quick reproducibility.
- Add model-card notes about dataset limitations.
