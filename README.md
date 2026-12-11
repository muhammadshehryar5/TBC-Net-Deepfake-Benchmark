<div align="center">

# TBC-Net Deepfake Detection Benchmark

### *Leakage-Controlled Benchmarking of Multi-Foundation Deepfake Video Detection*

[![Paper](https://img.shields.io/badge/Paper-PJEAS%20Under%20Review-blue?style=flat-square&logo=readthedocs)](https://github.com/muhammadshehryar5/TBC-Net-Deepfake-Benchmark)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green?style=flat-square&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)
[![Clips](https://img.shields.io/badge/Benchmark-3%2C890%20clips-orange?style=flat-square)]()
[![Groups](https://img.shields.io/badge/Disjoint%20Groups-293-red?style=flat-square)]()

<br>

**Shahzada Muhammad Shehryar · Arbaz Khan · Asma Sarfraz · Bisma Riaz · Mussamna Zamurd**

*Department of Computer Science, The University of Lahore, Sargodha Campus*

<br>

> **TL;DR** — Most deepfake detectors report inflated accuracy because the same people appear in both training and test data. We prove this, quantify it (+46.51 percentage points of fake accuracy), fix it, and release the full benchmark.

</div>

---

## The Core Problem We Solve

Standard deepfake benchmarks split videos randomly. This means the AI sees **the same celebrity in training and testing** — it memorizes faces instead of learning to detect manipulation.

```
Random Split (old way)       Actor-Disjoint Split (our way)
─────────────────────        ──────────────────────────────
Train: Person A fake   →     Train: Person A fake
Test:  Person A real   ←     Test:  Person B real   ✓ never seen
       ↑ leakage!
```

**We isolate this effect with a controlled 2×2 experiment:**

| Split Strategy | No SVD Projection | SVD Projection |
|:---|:---:|:---:|
| **Random clip-level** | 96.60% accuracy | 97.21% accuracy |
| **Actor-disjoint (ours)** | 50.09% ± 2.41% | **86.11%** |

The **+46.51 percentage point gap** between random and actor-disjoint splitting is pure identity leakage — not real detection performance.

---

## Key Results

### Protocol A — Actor-Disjoint Within-Pool (5-seed ensemble, τ = 0.50)

| Model | Pooled AUC | Accuracy | Balanced Acc | Seed-Mean AUC |
|:---|:---:|:---:|:---:|:---:|
| **TBC-Net** | **0.9352** | **85.30%** | 86.15% | 0.9150 ± 0.0046 |
| 2-Layer 3D-CNN | 0.9344 | 85.22% | 86.08% | 0.9160 ± 0.0079 |
| Frame-Level MLP | 0.9365 | 86.35% | 87.05% | 0.9261 ± 0.0059 |

> Paired cluster-bootstrap tests confirm **no statistically significant difference** among heads:
> TBC-Net vs 3D-CNN p = 0.495 · TBC-Net vs Frame-Level p = 0.424
>
> **Conclusion: representation quality and leakage-free evaluation matter more than classifier head complexity.**

### Protocol B — Zero-Shot Leave-One-Dataset-Out (source-only nested hyperparameter selection)

| Target Dataset | TBC-Net AUC | 3D-CNN AUC | Frame-Level AUC |
|:---|:---:|:---:|:---:|
| Leave-FF++ out | 0.6954 | 0.6540 | 0.6809 |
| Leave-CDF out | 0.7026 | 0.6759 | 0.7153 |
| Leave-DFDC out | 0.8280 | 0.8286 | 0.8374 |
| **Macro Average** | **0.7420** | **0.7195** | **0.7445** |

---

## Benchmark Dataset

| Dataset | Clips | Real | Fake | Disjoint Groups | ARI | NMI | Purity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| FaceForensics++ C23 | 1,200 | 600 | 600 | 157 | 0.892 | 0.878 | 95.3% |
| Celeb-DF-v2 | 2,290 | 890 | 1,400 | 59 | 1.000 | 1.000 | 100% |
| DFDC (subset) | 400 | 77 | 323 | 77 | 1.000 | 1.000 | 100% |
| **Pooled** | **3,890** | **1,567** | **2,323** | **293** | **0.951** | **0.942** | **97.6%** |

**Cross-fold actor overlap: 0.0%** — no identity ever appears in both training and test across all five seed-shuffled splits.

---

## Feature Architecture

Each video clip is represented as **8 uniformly-sampled frames**, each encoded as an 8,228-dimensional multi-foundation vector:

```
┌──────────────────────────────────────────────────────────────┐
│                  8,228-dim Feature Vector                    │
├──────────────┬──────────────┬──────────────┬────────────────┤
│  Slice 1     │  Slice 2     │  Slice 3     │  Slice 4       │
│  CLIP ViT-L  │  DINOv2 ViT-L│  EVA-02 ViT-L│  SRM Filter   │
│  3,072-d     │  4,096-d     │  1,024-d     │  36-d          │
│  w = 1.30    │  w = 1.55    │  w = 1.20    │  w = 1.10      │
│  Layers      │  Layers      │  Final [CLS] │  Y/Cb/Cr       │
│  11, 17, 23  │  15, 23      │  token       │  3-kernel SRM  │
└──────────────┴──────────────┴──────────────┴────────────────┘
```

**Pretrained checkpoints (via timm):**
- Slice 1: `vit_large_patch14_clip_224.openai`
- Slice 2: `vit_large_patch14_dinov2.lvd142m`
- Slice 3: `eva02_large_patch14_224.mim_in22k`
- Slice 4: Fixed SRM filter-bank — no pretrained weights

**SVD rank cap:** `r_k = min(n_orth, D_k − 1)` — prevents eliminating the full subspace of small slices (e.g. Slice 4 with D=36 caps at r=35 when n_orth ≥ 36).

---

## Three Classifier Heads (Identical Input, Different Architecture)

```
Input: (Z, ΔZ, z_std)  ←  same preprocessed tensors for all three heads
         │
   ┌─────┼──────────────────────────────┐
   │     │                              │
   ▼     ▼                              ▼
TBC-Net          2-Layer 3D-CNN     Frame-Level MLP
Spatial branch   Linear → 8×8 grid  Temporal avg
+ Motion branch  Conv3D(64)         Dropout → FC(512)
+ Attention gate Conv3D(128)        → BatchNorm → GELU
+ Cosine+Linear  AdaptivePool       → FC(128) → FC(2)
  gated logits   → FC(512) → FC(2)
```

All three heads trained with:
- AdamW · lr = 1e-3 · batch = 128 · 20 epochs
- Cosine annealing · label smoothing = 0.04
- Fixed threshold τ = 0.50 (never tuned on test data)

---

## Ablation Study (Protocol A, TBC-Net)

| Configuration | Seed-Mean AUC | Ensemble AUC | Accuracy | ΔAUC vs Baseline |
|:---|:---:|:---:|:---:|:---:|
| v1: n_orth=0, λ=0.01 | 0.9088 ± 0.0057 | 0.9253 | 85.12% | −0.0098 (p = 0.061) |
| v2: n_orth=16, λ=0.01 | 0.9171 ± 0.0060 | 0.9399 | 85.86% | +0.0047 (p = 0.517) |
| v3: n_orth=0, λ=0.05 | 0.9090 ± 0.0056 | 0.9254 | 84.96% | −0.0098 (p = 0.067) |
| **final: n_orth=16, λ=0.05** ← selected | **0.9150 ± 0.0046** | **0.9352** | **85.30%** | **Reference** |
| sens: n_orth=32, λ=0.05 | 0.9058 ± 0.0076 | 0.9298 | 84.83% | −0.0054 (p = 0.023) |
| sens: n_orth=64, λ=0.05 | 0.8883 ± 0.0067 | 0.9208 | 82.75% | −0.0144 (p < 0.001) |
| ablate: no temporal branch | 0.9242 ± 0.0052 | 0.9402 | 86.56% | +0.0050 (p = 0.002) |

Hyperparameters selected via **nested 4-fold inner-group CV** (inner val AUC = 0.8873).  
p-values from paired cluster-bootstrap (1,000 iterations) with Holm-Bonferroni correction.

---

## Empirical Failure Modes Documented

We document **4 failure modes** encountered during benchmark development so others can avoid them:

| # | Failure | Symptom | Fix Applied |
|:---|:---|:---|:---|
| 1 | Actor/Source Overlap | Random split inflated CDF accuracy from 86% → 97% | Agglomerative cosine clustering, actor-disjoint GroupKFold |
| 2 | LODO Feature Collapse | SBI mixing after z-scoring collapsed real recall to 0.000 | Removed synthetic mixing, source-domain stats only |
| 3 | Uncalibrated τ = 0.50 | DFDC accuracy 49.75% despite AUC = 0.828 | ROC-AUC as primary metric, no threshold tuning |
| 4 | Attribution Bias | TBC-Net appeared +20.6% above 3D-CNN before same-feature test | Identical embeddings for all heads |

---

## Repository Contents

```
TBC-Net-Deepfake-Benchmark/
│
├── TBCNet_Benchmark.ipynb     ← Full pipeline: feature extraction, SVD projection,
│                                 actor-disjoint CV, Protocol A/B, cluster bootstrap,
│                                 ablations, figure generation
│
├── actor_groups.csv           ← 3,890 clip → group assignments (293 disjoint groups)
│                                 columns: clip_idx, dataset, label, group_id
│
├── predictions_per_clip.csv   ← 19,450 rows (3,890 clips × 5 seeds)
│                                 columns: clip_idx, dataset, label, group_id,
│                                          seed, fold_a, prob_a_tbcnet, prob_a_3dcnn,
│                                          prob_a_frame, prob_b_tbcnet, prob_b_3dcnn,
│                                          prob_b_frame
│
├── final_results.json         ← All logged metrics: Protocol A/B, ablations,
│                                 paired bootstrap tests, nested selection
│
├── config.json                ← Evaluation configuration:
│                                 n_clips=3890, n_groups=293, threshold=0.5,
│                                 seeds=[42,77,123,999,2026]
│
└── requirements.txt           ← Python dependencies
```

---

## Quick Start

### 1. Install dependencies
```bash
git clone https://github.com/muhammadshehryar5/TBC-Net-Deepfake-Benchmark.git
cd TBC-Net-Deepfake-Benchmark
pip install -r requirements.txt
```

### 2. Reproduce Protocol A results from saved predictions
```python
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score

pred = pd.read_csv('predictions_per_clip.csv')

# 5-seed ensemble
ens = pred.groupby(['clip_idx', 'label'])[['prob_a_tbcnet']].mean().reset_index()
print("TBC-Net Ensemble AUC:", round(roc_auc_score(ens['label'], ens['prob_a_tbcnet']), 4))
# → 0.9352
print("TBC-Net Accuracy:    ", round(accuracy_score(ens['label'], (ens['prob_a_tbcnet'] >= 0.5).astype(int)), 4))
# → 0.853
```

### 3. Inspect actor-disjoint groups
```python
groups = pd.read_csv('actor_groups.csv')
print(groups.groupby('dataset')['group_id'].nunique())
# dataset
# cdf     59
# dfdc    77
# ffpp   157
# Total: 293 disjoint groups
```

### 4. Full pipeline
Open `TBCNet_Benchmark.ipynb` in Jupyter or Kaggle — it runs end-to-end from raw frames to final tables.

---

## Requirements

```
torch >= 2.0
timm >= 0.9
scikit-learn >= 1.3
pandas >= 2.0
numpy >= 1.24
opencv-python >= 4.8
```

See `requirements.txt` for the complete pinned environment.

---

## Citation

If you use this benchmark, code, or dataset splits in your research, please cite:

```bibtex
@article{shehryar2025tbcnet,
  title   = {Evaluating Identity Leakage, Orthogonal Subspace Projection,
             and Classifier Heads in Multi-Foundation Deepfake Video Detection:
             A Leakage-Controlled Benchmark Study},
  author  = {Shehryar, Shahzada Muhammad and Khan, Arbaz and Sarfraz, Asma
             and Riaz, Bisma and Zamurd, Mussamna},
  journal = {Pakistan Journal of Engineering and Applied Sciences (PJEAS)},
  year    = {2025},
  note    = {Under Review}
}
```

---

## Contact

| Author | Email |
|:---|:---|
| Shahzada Muhammad Shehryar *(Corresponding)* | muhammadshehryar514@gmail.com |
| Arbaz Khan | arbxaz@gmail.com |
| Asma Sarfraz | asmasarfraz68@gmail.com |
| Bisma Riaz | bismariaz971@gmail.com |
| Mussamna Zamurd | mussamnazamurd007@gmail.com |

---

<div align="center">

**University of Lahore, Sargodha Campus · Department of Computer Science**

*If this benchmark helps your research, please consider giving it a ⭐*

</div>
