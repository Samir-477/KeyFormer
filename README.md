# KeyFormer

A transformer-based keystroke dynamics model for user authentication. KeyFormer identifies users from their typing patterns alone — no passwords required.

## Overview

KeyFormer v3 classifies users by analysing sequences of 64 consecutive keystrokes. It achieves:

| Metric | Score |
|---|---|
| Window-level test accuracy | **79.79%** |
| User majority-vote accuracy | **100%** (148/148 users) |
| User confidence-weighted vote | **100%** |
| Best validation accuracy | **85.69%** |

The model is trained on 148 users with ~16,668 keystrokes each (temporal 70/10/20 train/val/test split).

## Architecture

```
Input (B, 64, 25)
   ↓
TCN Stem  — 3× dilated depthwise-separable Conv1d (dilation 1, 2, 4)
            receptive field ≈ 29 keystrokes
   ↓
CLS token + learnable positional embedding
   ↓
Transformer Encoder — 6 layers, 8 heads, d_model=192, Pre-LN, GELU
                       stochastic depth (DropPath, rate 0 → 0.1)
   ↓
Gated Pooling  — attention-weighted combination of CLS, mean, attn pool
   ↓
MLP Head  →  N-class softmax (N = number of enrolled users)
```

**Total parameters:** 2,973,112

## Features (25)

Each keystroke is represented by 25 features across three generations:

| Group | Features |
|---|---|
| v1 (10) | Hold time, UD/DD/UU flight times, speed, acceleration, jerk, normalised hold, pause, is_backspace |
| v2 (7) | UD/hold ratios, digraph DD/UU, rhythm variance, key category, consecutive same key |
| v3 (8) | Hold norm vs previous, flight balance, trigraph flight, overlap, hold/speed ratio, inter-session norm, bigram hold sum, modifier context |

Log-transform is applied to timing features before training.

## Key Design Decisions (v3 vs v2)

v2 was capped at ~77% accuracy due to several bugs and architectural weaknesses fixed in v3:

- **Epoch-level warmup** — v2 used step-level warmup which suppressed LR for >1 full epoch
- **Gradient flush** — trailing batches in each epoch no longer lose their gradients
- **Decoupled weight decay** — LayerNorm and bias parameters are excluded from AdamW decay
- **DropPath stochastic depth** — linearly increasing rate (0→0.1) across 6 transformer layers
- **Gated pooling** — replaces simple CLS+mean+max concatenation with a learned attention gate
- **TCN stem** — dilated Conv1d replaces 2×Conv1d(k=3) for wider local receptive field
- **CutMix + Mixup** — randomly alternates between both augmentation strategies per batch
- **SGDR** — CosineAnnealingWarmRestarts (T_0=20) escapes plateaus missed by plain cosine decay

## Training

```python
BATCH_SIZE   = 64   # effective 256 with gradient accumulation ×4
EPOCHS       = 70   (early stopping, patience=12)
LR           = 3e-4
WARMUP_EPOCHS= 3
MIXUP_ALPHA  = 0.3
LABEL_SMOOTH = 0.05
SEQ_LEN      = 64   keystrokes per window
STRIDE       = 16
```

Trained on Google Colab (GPU). Data loaded from Google Drive.

## Requirements

```
torch
numpy
pandas
scikit-learn
```

## Usage

Open `keyformer.ipynb` in Google Colab, mount your Drive, and point `DATA_DIR` at a folder of per-user CSV files with the 25 feature columns.

To predict a single file after training:

```python
predict_file("/path/to/user_csv.csv")
# → Predicted: user_042  (confidence: 94.17%)  [203 × 64 keystroke windows]
```

## Data

The processed keystroke sequences (`Processed_Sequences_v3/`) are not tracked in this repository due to size (~500 MB). Each CSV contains one user's keystroke session with the 25 feature columns listed above.
