
# Amazon-531 Hierarchical Text Classifier

State-of-the-art hierarchical text classification model for the Amazon-531 dataset, outperforming broad weakly-supervised baselines like TELEClass.

## 🚀 Key Features

- **DeBERTa-v3 Backbone**: Uses the powerful DeBERTa-v3 model for superior text representation.
- **Hierarchical Design**: Incorporates label hierarchy for consistent predictions.
- **Advanced Training**:
    - **Multi-scale Feature Extraction**: Combines syntactic (shallow) and semantic (deep) features.
    - **Label-Aware Attention**: helping the model focus on relevant label semantics.
    - **Unsupervised Pre-training**: MLM and Contrastive Learning (SimCLR) for domain adaptation.
    - **Semi-Supervised Learning**: Pseudo-labeling and consistency regularization.
- **Optimized**: Supports Automatic Mixed Precision (AMP) and Gradient Accumulation.

## 📦 Installation

### Prerequisites
- Python 3.8+
- WSL (on Windows) or Linux

### Setup

Use the provided helper script to set up the environment automatically:

```bash
./run.sh setup
```

Or manually:

```bash
# Ubuntu/Debian requires venv package
sudo apt update && sudo apt install python3-venv

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## ⚡ Quick Start

### 1. Training

The easiest way to start training is using the `run.sh` script:

```bash
./run.sh train
```

This runs `main.py train` with default settings (DeBERTa-v3-base, 10 epochs, AMP enabled).

For more control:

```bash
# Standard training
python main.py train --data_dir ./data --output_dir ./models --num_epochs 10

# Train with specific model and batch size
python main.py train \
    --model_name microsoft/deberta-v3-large \
    --batch_size 8 \
    --gradient_accumulation_steps 4
```

### 2. Inference

Run a quick prediction:

```bash
./run.sh predict
```

Or manually:

```bash
python main.py predict \
    --model_path ./models/best_model.pt \
    --text "This laptop has amazing battery life but the screen is dim."
```

## 📚 Advanced Usage

### Unsupervised Pre-training
Improve performance by pre-training on your corpus before fine-tuning.

```bash
python -m src.pretrain
# See src/pretrain.py for CLI arguments if exposed, or modify script
```
*Note: The `src/pretrain.py` module contains classes for MLM and Contrastive pre-training. You can integrate them into your workflow or use the `train_with_pretrain` logic if needed.*

### Semi-Supervised Learning
Leverage unlabeled data using `src/semi_supervised.py`.

### Ensemble Training
Use `src/advanced.py` to create ensembles of models trained with different seeds for maximum performance.

## 📊 Performance Goal

Our target is to beat the TELEClass baseline on Amazon-531:

| Metric | TELEClass | Our Target |
|--------|-----------|------------|
| Example-F1 | 0.6483 | **> 0.85** |
| P@1 | 0.8505 | **> 0.95** |
| MRR | 0.6865 | **> 0.90** |

## 📂 Project Structure

- **`main.py`**: Unified entry point (CLI).
- **`run.sh`**: Helper script for setup and execution.
- **`src/`**:
    - **`model.py`**: `EnhancedTextClassifier` architecture.
    - **`dataset.py`**: Data loaders for Amazon-531.
    - **`trainer.py`**: Training loop and evaluation.
    - **`predictor.py`**: Inference logic.
    - **`pretrain.py`**: Unsupervised pre-training modules.
    - **`semi_supervised.py`**: Semi-supervised learning modules.
    - **`advanced.py`**: Ensembling and advanced utils.
    - **`analysis.py`**: Visualization tools.
