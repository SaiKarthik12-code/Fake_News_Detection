"""
config.py — TruthLens Configuration
=====================================
Only edit this file. Everything else reads from here.

YOUR MODELS:
  TEXT  → Fine-tuned RoBERTa  (you have this already)
  IMAGE → Fine-tune CLIP on CIFAKE dataset, then point path here
"""

import torch

# ──────────────────────────────────────────────────────────────
# TEXT MODEL — Your fine-tuned RoBERTa
# ──────────────────────────────────────────────────────────────
# Local folder:   "./models/roberta-fakenews"
# HuggingFace hub: "your-username/roberta-fakenews"
TEXT_MODEL_PATH = "./models/roberta-fakenews"   # ← REPLACE with your path
TEXT_MAX_LEN    = 512
TEXT_LABELS     = {0: "REAL", 1: "FAKE"}        # swap if predictions are flipped

# ──────────────────────────────────────────────────────────────
# IMAGE MODEL — CLIP (train using train_image_model.py first)
# ──────────────────────────────────────────────────────────────
# Before training:  "openai/clip-vit-base-patch32"  (pretrained base)
# After training:   "./models/clip-fakenews"         (your fine-tuned)
IMAGE_MODEL_PATH = "./models/clip-fakenews"  # ← replace after training
IMAGE_MODEL_TYPE = "clip"                           # always "clip" now

# ──────────────────────────────────────────────────────────────
# ENSEMBLE FUSION WEIGHTS  (must sum to 1.0)
# Start 50/50. Adjust after evaluating both models individually.
# ──────────────────────────────────────────────────────────────
TEXT_WEIGHT  = 0.5
IMAGE_WEIGHT = 0.5

# ──────────────────────────────────────────────────────────────
# THRESHOLDS
# ──────────────────────────────────────────────────────────────
FAKE_THRESHOLD      = 0.65   # above this → FAKE
REAL_THRESHOLD      = 0.40   # below this → REAL
                              # between   → UNCERTAIN

# ──────────────────────────────────────────────────────────────
# HARDWARE
# ──────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
