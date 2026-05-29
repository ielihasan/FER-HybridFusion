# Facial Expression Recognition Using Hybrid Deep Learning Architecture with Feature-Level Fusion

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)](https://www.tensorflow.org/)
[![Journal](https://img.shields.io/badge/Journal-The%20Visual%20Computer%20(Springer)-red)](https://www.springer.com/journal/371)

**Paper:** *Facial Expression Recognition Using Hybrid Deep Learning Architecture with Feature-Level Fusion*  
**Journal:** The Visual Computer, Springer  
**Authors:** Mishal Bibi, Zafar Mahmood, Julio Cesar Martinez Espinosa, Carlos Eduardo Uc Rios, Ghada Atteia, Imran Ashraf

---

## Overview

This repository contains the complete source code for reproducing the experiments presented in the paper. We propose a **hybrid feature-level fusion** method that combines a custom Convolutional Neural Network (CNN) with a pre-trained VGG19 to produce a **768-dimensional unified feature vector** for 7-class Facial Expression Recognition (FER).

The core idea is that a lightweight CNN and a deep VGG19 capture complementary facial features. Fusing them at the feature level consistently outperforms either model alone.

---

## Architecture

```
              Input Image
                   |
      ┌────────────┴────────────┐
      |                         |
  [48×48]                   [224×224]
      |                         |
 ┌────▼────┐             ┌──────▼──────┐
 │ Custom  │             │  VGG19      │
 │  CNN    │             │ (frozen)    │
 │         │             │             │
 │Conv 5×5 │             │ conv1-conv5 │
 │MaxPool  │             │ GlobalAvg   │
 │Conv 3×3 │             │ Dense(1024) │
 │MaxPool  │             │ Dropout(0.5)│
 │Flatten  │             │ Dense(512)  │
 │Dense    │             └──────┬──────┘
 │ (256)   │                    │
 └────┬────┘                    │
      │  256-dim          512-dim
      └──────────┬──────────────┘
                 │
          Concatenate → 768-dim
          BatchNorm
          Dropout(0.5)
          Dense(512, ReLU)
          Dropout(0.4)
          Dense(256, ReLU)
          Dropout(0.3)
          Softmax (7 classes)
```

---

## Datasets

| Dataset   | Type         | Train   | Test  | Classes | Imbalance Handling |
|-----------|--------------|---------|-------|---------|-------------------|
| CK+       | Controlled   | ~883    | ~98   | 7       | SMOTE             |
| KDEF      | Controlled   | 2,401   | 1,029 | 7       | Balanced (none)   |
| AffectNet | In-the-wild  | 12,271  | 3,068 | 7       | SMOTE             |

**7 Emotion Classes:** Angry · Disgust · Fear · Happy · Neutral · Sad · Surprise

---

## Results

### CK+ Dataset

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Custom CNN | 91% | 0.91 | 0.91 | 0.91 |
| VGG19 Fine-tuned | 92% | 0.92 | 0.92 | 0.92 |
| **CNN+VGG19 Fusion (Proposed)** | **96%** | **0.96** | **0.96** | **0.96** |

### KDEF Dataset

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Custom CNN | 90% | 0.90 | 0.90 | 0.90 |
| VGG19 Fine-tuned | 91% | 0.91 | 0.91 | 0.91 |
| **CNN+VGG19 Fusion (Proposed)** | **95%** | **0.95** | **0.95** | **0.95** |

### AffectNet (In-the-Wild)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Custom CNN | 59% | 0.58 | 0.59 | 0.58 |
| VGG19 Fine-tuned | 62% | 0.61 | 0.62 | 0.61 |
| **CNN+VGG19 Fusion (Proposed)** | **65%** | **0.64** | **0.65** | **0.64** |

> **Note on AffectNet:** In-the-wild accuracy is lower than controlled datasets — consistent with published literature where state-of-the-art models achieve 58–66% on the AffectNet 7-class benchmark due to spontaneous expressions, occlusion, and extreme pose variation. The fusion model still outperforms both individual baselines, confirming real-world generalization.

### K-Fold Cross-Validation (CK+ and KDEF)

| Dataset | Model | Mean Acc. | Std Dev | Precision | Recall | F1 |
|---------|-------|-----------|---------|-----------|--------|----|
| CK+ | Custom CNN | 91.0% | ±0.09 | 0.91 | 0.91 | 0.91 |
| CK+ | VGG19 Fine-tuned | 92.0% | ±0.07 | 0.92 | 0.92 | 0.92 |
| CK+ | **CNN+VGG19 Fusion** | **94.7%** | **±0.05** | **0.95** | **0.95** | **0.95** |
| KDEF | Custom CNN | 89.8% | ±0.11 | 0.90 | 0.90 | 0.90 |
| KDEF | VGG19 Fine-tuned | 90.9% | ±0.08 | 0.91 | 0.91 | 0.91 |
| KDEF | **CNN+VGG19 Fusion** | **94.5%** | **±0.06** | **0.95** | **0.95** | **0.95** |

### Comparison with State-of-the-Art

| Study | Dataset | Method | Accuracy |
|-------|---------|--------|----------|
| Azizi et al. | KDEF | CNN | 82% |
| Ozdemir et al. | KDEF | CNN + Augmentation | 91.81% |
| Punuri et al. | CK+, KDEF | VGG-16 | 95%, 95% |
| Ajlouni et al. | CK+ | CNN | 86% |
| **This Work** | **CK+, KDEF** | **CNN+VGG19 Fusion** | **96%, 95%** |
| **This Work** | **AffectNet** | **CNN+VGG19 Fusion** | **65%** |

> **Reproducibility note:** Results use Keras Tuner Hyperband for automatic hyperparameter search. Values may vary slightly across runs due to random initialization.

---

## Repository Structure

```
FER-HybridFusion/
├── FER_CKPlus.ipynb        # CK+ dataset — CNN, VGG19, Fusion + 5-fold CV
├── FER_KDEF.ipynb          # KDEF dataset — CNN, VGG19, Fusion + 5-fold CV
├── FER_AffectNet.ipynb     # AffectNet dataset — CNN, VGG19, Fusion
├── requirements.txt        # Python dependencies
└── README.md
```

Each notebook contains:
1. **Configuration cell** — set dataset path and Colab/local mode
2. Data loading and preprocessing
3. SMOTE oversampling (CK+ and AffectNet)
4. Keras Tuner Hyperband search for CNN and VGG19
5. Custom CNN training and evaluation
6. VGG19 fine-tuning and evaluation
7. CNN+VGG19 Fusion model training and evaluation
8. Confusion matrices and training curves
9. 5-Fold Stratified Cross-Validation (CK+ and KDEF only)

---

## Quick Start

### Option 1: Google Colab (Recommended for GPU)

1. Upload the notebook to [Google Colab](https://colab.research.google.com/)
2. Upload your dataset to Google Drive
3. In the **CONFIGURATION** cell at the top, set:
```python
USE_COLAB    = True
DRIVE_PATH   = "/content/drive/MyDrive"
DATASET_PATH = DRIVE_PATH + "/your_dataset_folder"
```
4. Click **Runtime → Run all**

### Option 2: Local (CPU)

```bash
# Step 1 — create a Python 3.10 environment
conda create -n fer_env python=3.10
conda activate fer_env

# Step 2 — install dependencies
pip install -r requirements.txt

# Step 3 — open notebook
jupyter notebook FER_CKPlus.ipynb

# Step 4 — in the CONFIGURATION cell, set:
#   USE_COLAB    = False
#   DATASET_PATH = "path/to/your/dataset"
```

---

## Dataset Folder Structures

### CK+ — `FER_CKPlus.ipynb`
```
CK+48/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/
```

### KDEF — `FER_KDEF.ipynb`
```
KD/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/
```

### AffectNet — `FER_AffectNet.ipynb`
```
AffectNet/
└── DATASET/
    ├── train/
    │   ├── 1/   → Angry
    │   ├── 2/   → Disgust
    │   ├── 3/   → Fear
    │   ├── 4/   → Happy
    │   ├── 5/   → Sad
    │   ├── 6/   → Surprise
    │   └── 7/   → Neutral
    └── test/    (same structure)
```

---

## Dataset Download

| Dataset   | Source |
|-----------|--------|
| CK+       | [Zenodo](https://doi.org/10.5281/zenodo.11221351) |
| KDEF      | [kdef.se](https://www.kdef.se/) |
| AffectNet | [mohammadmahoor.com](http://mohammadmahoor.com/affectnet/) — free registration required |

---

## Hyperparameter Search Space

Hyperparameters are searched automatically via **Keras Tuner Hyperband** (no manual tuning required):

| Model | Parameter | Values |
|-------|-----------|--------|
| CNN | Conv filters (layer 1) | 32, 64, 128 |
| CNN | Conv filters (layer 2) | 32, 64, 128 |
| CNN | Dense units | 32, 64, 128 |
| CNN | Activation | relu, tanh |
| CNN | Optimizer | adam, sgd |
| VGG19 head | Dense units | 128–512 |
| VGG19 head | Dropout rate | 0.1–0.5 |
| VGG19 head | Learning rate | 1e-2, 1e-3, 1e-4 |

Fusion model uses a fixed architecture with Adam (lr=1e-4).

---

## Dependencies

| Package | Version |
|---------|---------|
| tensorflow | 2.13.0 |
| keras-tuner | ≥ 1.4.0 |
| scikit-learn | 1.5.2 |
| imbalanced-learn | 0.12.4 |
| numpy | ≥ 1.24.0 |
| pandas | ≥ 1.5.0 |
| matplotlib | ≥ 3.6.0 |
| seaborn | ≥ 0.12.0 |
| Pillow | ≥ 9.0.0 |

---

## Citation

```bibtex
@article{Bibi2025FER,
  title     = {Facial Expression Recognition Using Hybrid Deep Learning
               Architecture with Feature-Level Fusion},
  author    = {Bibi, Mishal and Mahmood, Zafar and
               Martinez Espinosa, Julio Cesar and
               Uc Rios, Carlos Eduardo and
               Atteia, Ghada and Ashraf, Imran},
  journal   = {The Visual Computer},
  publisher = {Springer},
  year      = {2025}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
