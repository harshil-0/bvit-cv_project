# 🧠 Autonomous Multi-Organ Diagnostic Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/MONAI-Framework-4285F4?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Kaggle-Notebooks-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

> A two-tier autonomous diagnostic pipeline extending Brain Tumor segmentation (BViT) to a scalable multi-organ framework covering **Brain** and **Pancreas**, with Bayesian uncertainty quantification throughout.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Results](#-results)
- [Notebooks](#-notebooks)
- [Setup & Installation](#-setup--installation)
- [Usage](#-usage)
- [Datasets](#-datasets)
- [Team](#-team)

---

## 🔍 Overview

This project builds upon prior work in brain tumor segmentation and extends it into a **scalable multi-organ diagnostic system**. The pipeline intelligently routes medical scans to organ-specific specialist models using a lightweight Gatekeeper classifier, then performs precise 3D segmentation using a custom **Bayesian Vision Transformer (BViT)**.

**Key capabilities:**
- Autonomous organ routing — no manual scan labeling required
- 3D segmentation for Brain tumors (BraTS) and Pancreas (MSD Task07)
- Bayesian uncertainty estimation for clinical decision support
- Designed to extend to additional organs without architectural changes

---

## 🏗️ Architecture

```
Input Medical Scan
        │
        ▼
┌───────────────────┐
│  Tier 1: Gatekeeper│   EfficientNet-B0 (grayscale-modified)
│  (Router)          │   Loss: 0.0538 | Near-perfect accuracy
└────────┬──────────┘
         │
    ┌────┴─────┐
    ▼          ▼
  Brain     Pancreas
    │          │
    ▼          ▼
┌────────┐  ┌──────────────┐
│ BViT   │  │ BViT         │
│ Brain  │  │ Pancreas Seg │
│ Tumor  │  │              │
│ Seg    │  └──────────────┘
│        │
│ +Alz.  │
│ Detect │
└────────┘
```

### Tier 1 — Gatekeeper (Router)

| Property | Detail |
|---|---|
| Backbone | EfficientNet-B0 |
| Input | 1-channel grayscale medical scans |
| Training Data | MedMNIST OrganAMNIST |
| Final Avg Loss | **0.0538** |
| Inference Speed | Instantaneous on T4 GPU |
| Confidence Threshold | >95% before triggering BViT |

### Tier 2 — BViT Specialist Models

| Property | Brain | Pancreas |
|---|---|---|
| Architecture | 3D Bayesian ViT | 3D Bayesian ViT |
| Dataset | BraTS (Task01) | MSD Task07 |
| Input Channels | 4 (multi-modal MRI) | 1 (CT) |
| Patch Size | 16×16×16 | 16×16×16 |
| Volume Size | 96×96×96 | 96×96×96 |
| ViT Layers | 6 | 6 |
| Attention Heads | 8 | 8 |
| Loss Function | DiceCE + DIoU | DiceCE + DIoU |
| Uncertainty | Bayesian sampling (n=10) | Bayesian sampling (n=10) |

**Brain tumor output classes:**
- 🔴 Necrotic Core (label 1)
- 🟦 Peritumoral Edema (label 2)
- 🟡 Enhancing Tumor (label 4)

---

## 📊 Results

### Gatekeeper Classification
| Metric | Value |
|---|---|
| Final Average Loss | 0.0538 |
| Organ Classification Accuracy | Near-perfect |
| Inference Latency (T4 GPU) | ~instant |

### Why BViT over 3D U-Net
| Capability | BViT (Ours) | 3D U-Net (Baseline) |
|---|---|---|
| Global context via self-attention | ✅ | ❌ |
| Bayesian uncertainty output | ✅ | ❌ |
| Multi-organ consistent performance | ✅ | ⚠️ Struggles |
| Handles irregular, low-contrast structures | ✅ | ⚠️ |
| Clinical confidence intervals | ✅ | ❌ |

### Why EfficientNet-B0 over ResNet-50
| Capability | EfficientNet-B0 (Ours) | ResNet-50 |
|---|---|---|
| Compound scaling (depth/width/res) | ✅ | ❌ |
| Inference speed on T4 GPU | Faster | Slower |
| Memory efficiency | Better | Higher overhead |
| Loss on OrganAMNIST | **0.0538** | Higher |

---

## 📓 Notebooks

| Notebook | Description | Open |
|---|---|---|
| `bvit-segment-training_brain.ipynb` | Full BViT training pipeline for Brain Tumor Segmentation on BraTS dataset. Includes BayesianLinear layers, DIoU loss, Bayesian inference, and clinical visualization. | ![](https://raw.githubusercontent.com/harshil-0/bvit-cv_project/main/images/brain_results/b608fa9d-82f0-43e6-ae13-0cf68409fa1d.png) |
| `bvit-segment-training_pancreas.ipynb` | BViT training adapted for Pancreas segmentation on MSD Task07. Includes CT-specific preprocessing (HU windowing), CacheDataset, and uncertainty visualization. | ![](https://raw.githubusercontent.com/harshil-0/bvit-cv_project/main/images/pancreas_result/ed487338-8547-4a24-8366-c73740a82536.png) |

---

## ⚙️ Setup & Installation

### Requirements

- Python 3.9+
- CUDA-capable GPU (T4 or better recommended)
- ~20GB disk space for datasets

### Install Dependencies

```bash
pip install "monai[nibabel,tqdm]"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install scikit-learn matplotlib medmnist
```

Or using the provided requirements file:

```bash
pip install -r requirements.txt
```

### Running on Kaggle (Recommended)

These notebooks are designed for Kaggle with T4 GPU:

1. Upload the notebook to [kaggle.com/code](https://kaggle.com/code)
2. Enable **GPU T4 x2** accelerator
3. Enable **Internet** access (for dataset streaming)
4. Run all cells

---

## 🚀 Usage

### Brain Tumor Segmentation

The brain notebook (`bvit-segment-training_brain.ipynb`) will:

1. Download the BraTS dataset (Task01) from MSD automatically
2. Initialize BayesianViTSeg with a 3D ViT backbone
3. Train with DiceCE + DIoU loss over configurable epochs
4. Save model checkpoint (`.pth`)
5. Run Bayesian inference (n=10 samples) for uncertainty maps
6. Visualize: MRI input → Confidence heatmap → Ground truth → BViT prediction

**Model output:** Three segmentation channels per scan (Necrotic, Edema, Enhancing).

### Pancreas Segmentation

The pancreas notebook (`bvit-segment-training_pancreas.ipynb`) will:

1. Stream the MSD Task07 dataset (first 200 pairs) to conserve disk space
2. Apply CT-specific preprocessing: HU windowing `[-87, 199]`, resampling to `1.5×1.5×2.0mm`
3. Train BViT with the same two-tier loss
4. Output binary segmentation mask with Bayesian confidence

### Key Model Components

```python
# Bayesian Linear Layer — replaces standard nn.Linear
class BayesianLinear(nn.Module):
    # Uses weight_mu + softplus(weight_rho) * epsilon for stochastic forward passes
    # KL divergence computed against unit Gaussian prior

# BayesianViTSeg — the full segmentation model
class BayesianViTSeg(nn.Module):
    # Wraps MONAI ViT backbone
    # Reshapes token sequence → 3D spatial grid → upsamples to 96³
    # Outputs [B, num_classes, 96, 96, 96]

# DIoU Loss (3D) — centroid-distance penalty on top of IoU
def diou_loss_3d(pred, target):
    # Penalizes spatial misalignment of predicted vs ground truth centroids
```

---

## 📦 Datasets

| Dataset | Organ | Source | Size |
|---|---|---|---|
| MSD Task01 BrainTumour | Brain | [MSD AWS](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar) | ~7GB |
| MSD Task07 Pancreas | Pancreas | [MSD AWS](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task07_Pancreas.tar) | Streamed (top 200 pairs) |
| MedMNIST OrganAMNIST | Multi-organ (Router) | [medmnist.com](https://medmnist.com) | Small |

Datasets are downloaded automatically by the notebooks.

---

## 🗂️ Repository Structure

```
├── notebooks/
│   ├── bvit-segment-training_brain.ipynb       # Brain BViT training
│   └── bvit-segment-training_pancreas.ipynb    # Pancreas BViT training
├── docs/
│   └── architecture.md                         # Detailed architecture notes
├── models/
│   └── README.md                               # Model checkpoint download links
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 👥 Team

| Name | Role |
|---|---|
| Prabhjot Singh | Lead — BViT architecture & Bayesian integration |
| Harshil | Gatekeeper router training & MedMNIST pipeline |
| Anusha Rana | Pancreas segmentation & CT preprocessing |
| Kanha Shrikant Kale | Evaluation, visualization & clinical metrics |

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [MONAI](https://monai.io/) — Medical Open Network for AI
- [Medical Segmentation Decathlon](http://medicaldecathlon.com/) — datasets
- [MedMNIST](https://medmnist.com/) — standardized medical imaging benchmarks
- Built and trained on [Kaggle](https://kaggle.com) T4 GPUs
