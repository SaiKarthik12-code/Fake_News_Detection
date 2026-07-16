"""
eval.py — Fixed Evaluation Script (RoBERTa + CLIP)
"""

import os, json, random, warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
from PIL import Image
from tqdm import tqdm

# ================= CONFIG =================
TEXT_MODEL_PATH  = "./models/roberta-fakenews"
IMAGE_MODEL_PATH = "./models/clip-fakenews"

CSV_PATH       = "./Datasets/WELFake.csv"   # <-- YOUR CSV
TEXT_COLUMN    = "title"
LABEL_COLUMN   = "label"   # 0 = FAKE, 1 = REAL

CLIP_VAL_DIR   = "./Datasets/cifake_20k/train"  # <-- YOUR IMAGE DATA

N_TEXT_SAMPLES = 1000
N_IMAGE_EACH   = 200

OUTPUT_FILE = "evaluation_results.png"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================= CLIP HEAD =================
class CLIPHead(nn.Sequential):
    def __init__(self, hidden_dim=512):
        super().__init__(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )


def _extract(raw):
    if torch.is_tensor(raw): return raw
    if hasattr(raw, "pooler_output") and raw.pooler_output is not None:
        return raw.pooler_output
    if hasattr(raw, "last_hidden_state"):
        return raw.last_hidden_state[:, 0, :]
    raise ValueError("Cannot extract features")


# ================= TEXT EVALUATION =================
def evaluate_roberta():
    print("\n" + "="*50)
    print("Evaluating RoBERTa")
    print("="*50)

    if not os.path.exists(CSV_PATH):
        print("CSV not found:", CSV_PATH)
        return None

    from transformers import RobertaTokenizer, RobertaForSequenceClassification

    df = pd.read_csv(CSV_PATH).dropna(subset=[TEXT_COLUMN])
    df = df.sample(min(N_TEXT_SAMPLES, len(df)), random_state=42)

    tokenizer = RobertaTokenizer.from_pretrained(TEXT_MODEL_PATH)
    model = RobertaForSequenceClassification.from_pretrained(TEXT_MODEL_PATH)
    model.eval().to(DEVICE)

    preds, labels = [], []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        text = str(row[TEXT_COLUMN])[:2000]
        label = int(row[LABEL_COLUMN])

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length"
        ).to(DEVICE)

        with torch.no_grad():
            logits = model(**inputs).logits
            pred = torch.argmax(logits, dim=-1).item()

        preds.append(pred)
        labels.append(label)

    cm = confusion_matrix(labels, preds)

    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n")
    print(classification_report(labels, preds, target_names=["FAKE","REAL"]))

    return cm


# ================= IMAGE EVALUATION =================
def evaluate_clip():
    print("\n" + "="*50)
    print("Evaluating CLIP")
    print("="*50)

    if not os.path.exists(CLIP_VAL_DIR):
        print("Image folder not found:", CLIP_VAL_DIR)
        return None

    from transformers import CLIPProcessor, CLIPModel

    processor = CLIPProcessor.from_pretrained(IMAGE_MODEL_PATH)
    backbone = CLIPModel.from_pretrained(IMAGE_MODEL_PATH)
    backbone.eval().to(DEVICE)

    head = CLIPHead().to(DEVICE)
    head.load_state_dict(torch.load(
        os.path.join(IMAGE_MODEL_PATH, "classifier_head.pt"),
        map_location=DEVICE
    ))
    head.eval()

    samples = []

    for label_name, label_idx in [("real",0), ("fake",1)]:
        folder = os.path.join(CLIP_VAL_DIR, label_name)
        if not os.path.exists(folder): continue

        files = os.listdir(folder)
        random.shuffle(files)

        for f in files[:N_IMAGE_EACH]:
            samples.append((os.path.join(folder, f), label_idx))

    preds, labels = [], []

    for path, label in tqdm(samples):
        try:
            img = Image.open(path).convert("RGB")
        except:
            continue

        inputs = processor(images=img, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            feats = _extract(backbone.get_image_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            logits = head(feats)
            pred = torch.argmax(logits, dim=-1).item()

        preds.append(pred)
        labels.append(label)

    cm = confusion_matrix(labels, preds)

    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n")
    print(classification_report(labels, preds, target_names=["REAL","FAKE"]))

    return cm


# ================= PLOT =================
def plot_confusion_matrix(cm, labels, title):
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title(title)

    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")


# ================= MAIN =================
if __name__ == "__main__":
    print("\nRunning Evaluation...\n")

    cm_text = evaluate_roberta()
    cm_img  = evaluate_clip()

    if cm_text is not None:
        plot_confusion_matrix(cm_text, ["FAKE","REAL"], "RoBERTa")

    if cm_img is not None:
        plot_confusion_matrix(cm_img, ["REAL","FAKE"], "CLIP")

    plt.savefig(OUTPUT_FILE)
    plt.show()

    print("\nSaved as:", OUTPUT_FILE)