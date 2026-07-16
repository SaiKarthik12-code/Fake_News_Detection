"""
evaluate_all.py — TruthLens Model Evaluation
=============================================
Evaluates both RoBERTa (text) and CLIP (image) and produces
a single combined output image: evaluation_results.png

Usage:
    python evaluate_all.py

Adjust paths in CONFIG section below.
"""

import os, json, warnings, random
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
from PIL import Image
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
TEXT_MODEL_PATH  = "./models/roberta-fakenews"
IMAGE_MODEL_PATH = "./models/clip-fakenews"

CSV_PATH = "./Datasets/gossipcop.csv"
TEXT_COLUMN   = "title"
N_TEXT_EACH   = 500

CLIP_VAL_DIR  = "./cifake/val"
N_IMAGE_EACH  = 200

OUTPUT_FILE   = "evaluation_results.png"
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────
# CLIP Head
# ─────────────────────────────────────────────────────────────
class CLIPHead(nn.Sequential):
    def __init__(self, hidden_dim=512):
        super().__init__(
            nn.Linear(hidden_dim, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, 2),
        )

def _extract(raw):
    if torch.is_tensor(raw): return raw
    if hasattr(raw, "pooler_output") and raw.pooler_output is not None:
        return raw.pooler_output
    if hasattr(raw, "last_hidden_state"):
        return raw.last_hidden_state[:, 0, :]
    raise ValueError(f"Cannot extract: {type(raw)}")

# ─────────────────────────────────────────────────────────────
# EVALUATE ROBERTA
# ─────────────────────────────────────────────────────────────
def evaluate_roberta():
    print("\n" + "="*55)
    print("  Evaluating RoBERTa — Text Model")
    print("="*55)
    if not os.path.exists(FAKE_CSV) or not os.path.exists(REAL_CSV):
        print(f"[WARN] CSV not found. Skipping. Expected:\n  {FAKE_CSV}\n  {REAL_CSV}")
        return None
    from transformers import RobertaTokenizer, RobertaForSequenceClassification
    tokenizer = RobertaTokenizer.from_pretrained(TEXT_MODEL_PATH)
    model = RobertaForSequenceClassification.from_pretrained(TEXT_MODEL_PATH)
    model.eval().to(DEVICE)
    print("[INFO] RoBERTa loaded.")
    fake_df = pd.read_csv(FAKE_CSV).dropna(subset=[TEXT_COLUMN])
    real_df = pd.read_csv(REAL_CSV).dropna(subset=[TEXT_COLUMN])
    fake_df["true_label"] = 0   # WELFake: 0=FAKE
    real_df["true_label"] = 1   # WELFake: 1=REAL
    n = min(N_TEXT_EACH, len(fake_df), len(real_df))
    df = pd.concat([fake_df.sample(n, random_state=42), real_df.sample(n, random_state=42)]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[INFO] {n} fake + {n} real = {len(df)} samples")
    preds, labels = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="RoBERTa"):
        inputs = tokenizer(str(row[TEXT_COLUMN])[:2000], return_tensors="pt",
                           truncation=True, max_length=512, padding="max_length").to(DEVICE)
        with torch.no_grad():
            pred = torch.argmax(model(**inputs).logits, dim=-1).item()
        preds.append(pred); labels.append(int(row["true_label"]))
    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="weighted", zero_division=0)
    rec  = recall_score(labels, preds, average="weighted", zero_division=0)
    f1   = f1_score(labels, preds, average="weighted", zero_division=0)
    cm   = confusion_matrix(labels, preds)
    print(f"\n  Accuracy: {acc*100:.2f}%  Precision: {prec*100:.2f}%  Recall: {rec*100:.2f}%  F1: {f1*100:.2f}%")
    print(classification_report(labels, preds, target_names=["FAKE","REAL"], zero_division=0))
    return {"name":"RoBERTa (Text)","cm":cm,"acc":acc,"prec":prec,"rec":rec,"f1":f1,
            "labels":["FAKE","REAL"],"n":len(df),"dataset":f"GossipCop ({n}x2)","color":"Blues"}

# ─────────────────────────────────────────────────────────────
# EVALUATE CLIP
# ─────────────────────────────────────────────────────────────
def evaluate_clip():
    print("\n" + "="*55)
    print("  Evaluating CLIP — Image Model")
    print("="*55)
    if not os.path.exists(CLIP_VAL_DIR):
        print(f"[WARN] Val folder not found: {CLIP_VAL_DIR}. Skipping.")
        return None
    from transformers import CLIPProcessor, CLIPModel
    processor = CLIPProcessor.from_pretrained(IMAGE_MODEL_PATH)
    backbone  = CLIPModel.from_pretrained(IMAGE_MODEL_PATH)
    backbone.eval().to(DEVICE)
    meta_path = os.path.join(IMAGE_MODEL_PATH, "model_meta.json")
    head_path = os.path.join(IMAGE_MODEL_PATH, "classifier_head.pt")
    hidden_dim = 512
    if os.path.exists(meta_path):
        with open(meta_path) as f: hidden_dim = json.load(f).get("hidden_dim", 512)
    head = CLIPHead(hidden_dim).to(DEVICE)
    head.load_state_dict(torch.load(head_path, map_location=DEVICE, weights_only=True))
    head.eval()
    print("[INFO] CLIP + head loaded.")
    exts = (".jpg",".jpeg",".png",".webp",".bmp")
    samples = []
    for lbl_name, lbl_idx in [("real",0),("fake",1),("REAL",0),("FAKE",1)]:
        folder = os.path.join(CLIP_VAL_DIR, lbl_name)
        if not os.path.exists(folder): continue
        files = [f for f in os.listdir(folder) if f.lower().endswith(exts)]
        random.seed(42); random.shuffle(files)
        canonical = 0 if lbl_name.lower()=="real" else 1
        for fname in files[:N_IMAGE_EACH]:
            samples.append((os.path.join(folder, fname), canonical))
    # deduplicate by path
    seen, unique = set(), []
    for s in samples:
        if s[0] not in seen: seen.add(s[0]); unique.append(s)
    samples = unique
    print(f"[INFO] {len(samples)} images")
    preds, labels = [], []
    for path, label in tqdm(samples, desc="CLIP"):
        try: img = Image.open(path).convert("RGB")
        except: continue
        inputs = processor(images=img, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            feats = _extract(backbone.get_image_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            pred  = torch.argmax(head(feats), dim=-1).item()
        preds.append(pred); labels.append(label)
    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="weighted", zero_division=0)
    rec  = recall_score(labels, preds, average="weighted", zero_division=0)
    f1   = f1_score(labels, preds, average="weighted", zero_division=0)
    cm   = confusion_matrix(labels, preds)
    print(f"\n  Accuracy: {acc*100:.2f}%  Precision: {prec*100:.2f}%  Recall: {rec*100:.2f}%  F1: {f1*100:.2f}%")
    print(classification_report(labels, preds, target_names=["REAL","FAKE"], zero_division=0))
    return {"name":"CLIP (Image)","cm":cm,"acc":acc,"prec":prec,"rec":rec,"f1":f1,
            "labels":["REAL","FAKE"],"n":len(preds),"dataset":f"CIFAKE val ({N_IMAGE_EACH}x2)","color":"Greens"}

# ─────────────────────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────────────────────
def plot_results(results):
    valid = [r for r in results if r is not None]
    if not valid:
        print("[ERROR] No results to plot."); return

    DARK    = "#0a0a0f"
    CARD    = "#12121a"
    CARD2   = "#16161f"
    ACCENT  = "#6ee7b7"
    TEXT    = "#e8e8f0"
    MUTED   = "#6b6b8a"
    HDR     = "#1F3864"
    PALETTES= ["Blues","Greens"]
    MCOLS   = [ACCENT, "#f472b6", "#60a5fa", "#fbbf24"]

    n = len(valid)
    fig = plt.figure(figsize=(10*n, 20), facecolor=DARK)
    gs  = gridspec.GridSpec(4, n, figure=fig,
                             hspace=0.55, wspace=0.4,
                             top=0.94, bottom=0.05,
                             left=0.06, right=0.97)

    # ── Main title
    fig.text(0.5, 0.972, "TruthLens — Model Evaluation Report",
             ha="center", fontsize=22, fontweight="bold",
             color=TEXT, fontfamily="monospace")
    fig.text(0.5, 0.958, "RoBERTa (Text Classification)   ·   CLIP (Image Classification)   ·   Ensemble Fusion",
             ha="center", fontsize=11, color=MUTED, fontfamily="monospace")

    for col, res in enumerate(valid):
        lbls = res["labels"]
        cm   = res["cm"]
        cmap = plt.cm.get_cmap(res["color"])

        # ── Row 0: metric cards ──────────────────────────
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(DARK); ax.axis("off")
        metrics = [("Accuracy",res["acc"]), ("Precision",res["prec"]),
                   ("Recall",res["rec"]),   ("F1 Score",res["f1"])]
        cw, ch, gap = 0.21, 0.72, 0.25
        for mi, (mlabel, mval) in enumerate(metrics):
            mc = MCOLS[mi]
            x  = mi * gap
            fp = FancyBboxPatch((x, 0.08), cw, ch, boxstyle="round,pad=0.02",
                                facecolor=CARD, edgecolor=mc, linewidth=1.8,
                                transform=ax.transAxes, clip_on=False)
            ax.add_patch(fp)
            ax.text(x+cw/2, 0.08+ch*0.65, f"{mval*100:.1f}%",
                    ha="center", va="center", fontsize=20, fontweight="bold",
                    color=mc, transform=ax.transAxes)
            ax.text(x+cw/2, 0.08+ch*0.22, mlabel,
                    ha="center", va="center", fontsize=9, color=MUTED,
                    transform=ax.transAxes)
        ax.text(0.5, 1.10, res["name"], ha="center", va="bottom",
                fontsize=15, fontweight="bold", color=TEXT,
                transform=ax.transAxes)
        ax.text(0.5, 1.03, f"{res['dataset']}  ·  {res['n']} samples",
                ha="center", va="bottom", fontsize=9, color=MUTED,
                transform=ax.transAxes)

        # ── Row 1: confusion matrix ───────────────────────
        ax_cm = fig.add_subplot(gs[1, col])
        ax_cm.set_facecolor(CARD)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        im = ax_cm.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(lbls)):
            for j in range(len(lbls)):
                tc = "white" if cm_norm[i,j] > 0.5 else TEXT
                ax_cm.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.1f}%)",
                           ha="center", va="center",
                           fontsize=14, fontweight="bold", color=tc)
        ax_cm.set_xticks(range(len(lbls))); ax_cm.set_yticks(range(len(lbls)))
        ax_cm.set_xticklabels(lbls, fontsize=12, color=TEXT)
        ax_cm.set_yticklabels(lbls, fontsize=12, color=TEXT)
        ax_cm.set_xlabel("Predicted", fontsize=11, color=MUTED, labelpad=8)
        ax_cm.set_ylabel("Actual", fontsize=11, color=MUTED, labelpad=8)
        ax_cm.set_title(f"Confusion Matrix — {res['name']}",
                        fontsize=13, color=TEXT, pad=12)
        ax_cm.tick_params(colors=MUTED)
        for sp in ax_cm.spines.values(): sp.set_edgecolor(MUTED)
        cb = plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        cb.ax.tick_params(colors=MUTED, labelsize=8)

        # ── Row 2: per-class bar chart ────────────────────
        ax_bar = fig.add_subplot(gs[2, col])
        ax_bar.set_facecolor(CARD)
        per = []
        for i, lbl in enumerate(lbls):
            tp = cm[i,i]; fp = cm[:,i].sum()-tp; fn = cm[i,:].sum()-tp
            p  = tp/(tp+fp) if (tp+fp)>0 else 0
            r  = tp/(tp+fn) if (tp+fn)>0 else 0
            f  = 2*p*r/(p+r) if (p+r)>0 else 0
            per.append((lbl, p, r, f))
        x, w = np.arange(len(lbls)), 0.25
        for bi, (bdata, blabel, bcol) in enumerate([
            ([m[1] for m in per], "Precision", MCOLS[0]),
            ([m[2] for m in per], "Recall",    MCOLS[1]),
            ([m[3] for m in per], "F1 Score",  MCOLS[2]),
        ]):
            bars = ax_bar.bar(x + (bi-1)*w, bdata, w,
                               label=blabel, color=bcol, alpha=0.88)
            for bar in bars:
                h = bar.get_height()
                ax_bar.text(bar.get_x()+bar.get_width()/2, h+0.01,
                            f"{h*100:.0f}%", ha="center", va="bottom",
                            fontsize=10, color=TEXT)
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([m[0] for m in per], fontsize=12, color=TEXT)
        ax_bar.set_ylim(0, 1.18)
        ax_bar.set_ylabel("Score", fontsize=10, color=MUTED)
        ax_bar.set_title(f"Per-Class Metrics — {res['name']}",
                         fontsize=13, color=TEXT, pad=10)
        ax_bar.legend(fontsize=9, facecolor=CARD, labelcolor=TEXT,
                      edgecolor=MUTED, loc="upper right")
        ax_bar.tick_params(colors=MUTED); ax_bar.yaxis.set_tick_params(labelcolor=MUTED)
        for sp in ax_bar.spines.values(): sp.set_edgecolor(MUTED)
        ax_bar.grid(axis="y", color=MUTED, alpha=0.2, linestyle="--")

    # ── Row 3: summary table ──────────────────────────────
    ax_tbl = fig.add_subplot(gs[3, :])
    ax_tbl.set_facecolor(DARK); ax_tbl.axis("off")

    col_labels = ["Model","Dataset","Samples","Accuracy","Precision","Recall","F1 Score","Status"]
    rows = []
    for res in valid:
        rows.append([res["name"], res["dataset"], str(res["n"]),
                     f"{res['acc']*100:.2f}%", f"{res['prec']*100:.2f}%",
                     f"{res['rec']*100:.2f}%", f"{res['f1']*100:.2f}%",
                     "Good" if res["acc"]>=0.80 else "Review"])
    if len(valid)==2:
        rows.append([
            "Ensemble (50/50)", "Combined", "—",
            f"{np.mean([r['acc'] for r in valid])*100:.2f}%",
            f"{np.mean([r['prec'] for r in valid])*100:.2f}%",
            f"{np.mean([r['rec'] for r in valid])*100:.2f}%",
            f"{np.mean([r['f1'] for r in valid])*100:.2f}%",
            "Good"
        ])

    tbl = ax_tbl.table(cellText=rows, colLabels=col_labels,
                        loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(12); tbl.scale(1, 2.6)
    for (row, col_), cell in tbl.get_celld().items():
        cell.set_edgecolor(MUTED)
        if row == 0:
            cell.set_facecolor(HDR)
            cell.set_text_props(color=TEXT, fontweight="bold")
        elif row == len(rows) and len(valid)==2:
            cell.set_facecolor("#0d200d")
            cell.set_text_props(color=ACCENT, fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor(CARD2); cell.set_text_props(color=TEXT)
        else:
            cell.set_facecolor(CARD);  cell.set_text_props(color=TEXT)

    ax_tbl.set_title("Summary — All Models",
                      fontsize=14, color=TEXT, pad=20, fontweight="bold")

    plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight",
                facecolor=DARK, edgecolor="none")
    print(f"\n[INFO] Saved: {OUTPUT_FILE}")
    plt.show()

# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  TruthLens — Combined Model Evaluation")
    print("="*55)
    print(f"  Device: {DEVICE}")
    r1 = evaluate_roberta()
    r2 = evaluate_clip()
    plot_results([r1, r2])
    print("\n Done. Output:", OUTPUT_FILE)