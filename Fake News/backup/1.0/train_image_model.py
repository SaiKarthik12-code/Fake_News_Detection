"""
train_image_model.py — Fine-tune CLIP on CIFAKE dataset
=========================================================

DATASET: CIFAKE (https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)

Expected folder structure after renaming:
    cifake/
        train/
            real/   50,000 images
            fake/   50,000 images
        val/
            real/   10,000 images
            fake/   10,000 images

Run:
    python train_image_model.py
    python train_image_model.py --data_dir ./cifake --epochs 5 --batch_size 16
    python train_image_model.py --freeze_clip   (use if GPU < 8GB or CPU only)

After training, update config.py:
    IMAGE_MODEL_PATH = "./models/clip-fakenews"
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from transformers import CLIPProcessor, CLIPModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import json


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────
class FakeNewsImageDataset(Dataset):
    def __init__(self, root_dir: str, processor: CLIPProcessor):
        """
        root_dir must contain two subfolders: real/ and fake/
        Handles both lowercase (real/fake) and uppercase (REAL/FAKE).
        """
        self.samples   = []
        self.processor = processor
        label_map      = {}

        for name in os.listdir(root_dir):
            path = os.path.join(root_dir, name)
            if not os.path.isdir(path):
                continue
            lower = name.lower()
            if lower == "real":
                label_map[name] = 0
            elif lower == "fake":
                label_map[name] = 1

        if not label_map:
            raise ValueError(
                f"Could not find 'real' or 'fake' subfolders in: {root_dir}\n"
                f"Found: {os.listdir(root_dir)}"
            )

        for folder_name, label_idx in label_map.items():
            folder = os.path.join(root_dir, folder_name)
            exts   = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
            files  = [
                os.path.join(folder, f)
                for f in os.listdir(folder)
                if f.lower().endswith(exts)
            ]
            self.samples.extend([(f, label_idx) for f in files])
            print(f"  [{folder_name}] → {len(files)} images  (label={label_idx})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            # Return a blank image if file is corrupted
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))

        inputs = self.processor(images=image, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].squeeze(0)
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(label, dtype=torch.long),
        }


# ──────────────────────────────────────────────────────────────
# CLIP Classification Head
# ──────────────────────────────────────────────────────────────
class CLIPFakeNewsClassifier(nn.Module):
    """
    CLIP image encoder + a 2-class linear head.

    freeze_clip=True  → only trains the head  (fast, low GPU)
    freeze_clip=False → trains everything      (better accuracy, needs more GPU)
    """
    def __init__(self, clip_model: CLIPModel, freeze_clip: bool = False):
        super().__init__()
        self.clip       = clip_model
        self.freeze_clip = freeze_clip

        if freeze_clip:
            for param in self.clip.parameters():
                param.requires_grad = False
            print("[INFO] CLIP backbone frozen — training head only.")
        else:
            print("[INFO] Full fine-tune — all layers trainable.")

        hidden_dim = self.clip.config.projection_dim  # 512 for ViT-B/32

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )

    def forward(self, pixel_values, labels=None):
        # Get image embeddings from CLIP
        # .get_image_features() returns a tensor directly in most versions,
        # but some HF versions wrap it in a BaseModelOutputWithPooling object
        image_features = self.clip.get_image_features(pixel_values=pixel_values)
        if hasattr(image_features, "pooler_output"):
            image_features = image_features.pooler_output
        elif hasattr(image_features, "last_hidden_state"):
            image_features = image_features.last_hidden_state[:, 0, :]
        # L2-normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        # Classify
        logits = self.classifier(image_features)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return loss, logits

    def get_probabilities(self, pixel_values):
        """Returns softmax probabilities for inference."""
        _, logits = self.forward(pixel_values)
        return torch.softmax(logits, dim=-1)


# ──────────────────────────────────────────────────────────────
# Prepare folders (rename REAL/FAKE → real/fake if needed)
# ──────────────────────────────────────────────────────────────
def normalize_folder_names(data_dir: str):
    """Renames REAL → real and FAKE → fake (and test → val) automatically."""
    renames = {
        "REAL": "real", "FAKE": "fake",
        "Real": "real", "Fake": "fake",
        "test": "val",  "TEST": "val",
    }
    changed = False
    for split in ["train", "val", "test"]:
        split_path = os.path.join(data_dir, split)
        if not os.path.exists(split_path):
            continue
        for old_name, new_name in renames.items():
            old_path = os.path.join(split_path, old_name)
            new_path = os.path.join(split_path, new_name)
            if os.path.exists(old_path) and not os.path.exists(new_path):
                os.rename(old_path, new_path)
                print(f"[INFO] Renamed: {old_path} → {new_path}")
                changed = True
        # Handle test → val at top level
    test_path = os.path.join(data_dir, "test")
    val_path  = os.path.join(data_dir, "val")
    if os.path.exists(test_path) and not os.path.exists(val_path):
        os.rename(test_path, val_path)
        print(f"[INFO] Renamed: {test_path} → {val_path}")
        changed = True
    if not changed:
        print("[INFO] Folder names already correct.")


# ──────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Device: {device}")
    if str(device) == "cpu":
        print("[WARN] Training on CPU. This will be slow.")
        print("       Consider reducing --batch_size to 8 and --epochs to 3.")

    # ── Rename folders if needed ──
    print("\n[INFO] Checking folder structure...")
    normalize_folder_names(args.data_dir)

    train_dir = os.path.join(args.data_dir, "train")
    val_dir   = os.path.join(args.data_dir, "val")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"train/ folder not found in {args.data_dir}")
    if not os.path.exists(val_dir):
        raise FileNotFoundError(f"val/ folder not found in {args.data_dir}")

    # ── Load CLIP ──
    BASE = "openai/clip-vit-base-patch32"
    print(f"\n[INFO] Loading CLIP base: {BASE}")
    processor  = CLIPProcessor.from_pretrained(BASE)
    clip_model = CLIPModel.from_pretrained(BASE)

    model = CLIPFakeNewsClassifier(clip_model, freeze_clip=args.freeze_clip)
    model = model.to(device)

    # ── Datasets ──
    print(f"\n[INFO] Loading training data from: {train_dir}")
    train_ds = FakeNewsImageDataset(train_dir, processor)
    print(f"\n[INFO] Loading validation data from: {val_dir}")
    val_ds   = FakeNewsImageDataset(val_dir,   processor)

    print(f"\n[INFO] Training samples : {len(train_ds)}")
    print(f"[INFO] Validation samples: {len(val_ds)}")

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(str(device) == "cuda"),
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(str(device) == "cuda"),
    )

    # ── Optimizer + scheduler ──
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = len(train_dl) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_val_acc = 0.0
    history      = []

    print(f"\n{'='*55}")
    print(f"  Starting training for {args.epochs} epochs")
    print(f"  Batch size : {args.batch_size}")
    print(f"  LR         : {args.lr}")
    print(f"  Output     : {args.output_dir}")
    print(f"{'='*55}\n")

    for epoch in range(args.epochs):

        # ── Train ──
        model.train()
        total_loss = 0
        for batch in tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs} [train]"):
            pixel_values = batch["pixel_values"].to(device)
            labels       = batch["labels"].to(device)

            loss, _ = model(pixel_values, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_dl)

        # ── Validate ──
        model.eval()
        correct = 0
        total   = 0
        all_preds  = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(val_dl, desc=f"Epoch {epoch+1}/{args.epochs} [val]  "):
                pixel_values = batch["pixel_values"].to(device)
                labels       = batch["labels"].to(device)
                _, logits    = model(pixel_values)
                preds        = logits.argmax(dim=-1)
                correct     += (preds == labels).sum().item()
                total       += labels.size(0)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        val_acc = correct / total
        print(f"\n  Epoch {epoch+1} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} ({correct}/{total})")
        print(classification_report(all_labels, all_preds, target_names=["REAL", "FAKE"]))

        cm = confusion_matrix(all_labels, all_preds)
        print(f"  Confusion matrix:\n{cm}\n")

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(avg_loss, 4),
            "val_acc": round(val_acc, 4),
        })

        # ── Save best ──
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save CLIP backbone
            model.clip.save_pretrained(args.output_dir)
            processor.save_pretrained(args.output_dir)
            # Save classifier head separately
            torch.save(
                model.classifier.state_dict(),
                os.path.join(args.output_dir, "classifier_head.pt"),
            )
            # Save metadata
            meta = {
                "best_val_acc": round(best_val_acc, 4),
                "epoch": epoch + 1,
                "freeze_clip": args.freeze_clip,
                "hidden_dim": model.clip.config.projection_dim,
                "label_map": {"0": "REAL", "1": "FAKE"},
            }
            with open(os.path.join(args.output_dir, "model_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            print(f"  ✅ Best model saved → {args.output_dir}  (val_acc={val_acc:.4f})")

    # Save training history
    with open(os.path.join(args.output_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Best val accuracy : {best_val_acc:.4f}")
    print(f"  Model saved to    : {args.output_dir}")
    print(f"{'='*55}\n")
    print("Next step → update config.py:")
    print(f'  IMAGE_MODEL_PATH = "{args.output_dir}"')


# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune CLIP for fake news image detection")
    parser.add_argument("--data_dir",    type=str,   default="./cifake",
                        help="Path to dataset folder (must contain train/ and val/ subfolders)")
    parser.add_argument("--output_dir",  type=str,   default="./models/clip-fakenews",
                        help="Where to save the trained model")
    parser.add_argument("--epochs",      type=int,   default=5)
    parser.add_argument("--batch_size",  type=int,   default=16)
    parser.add_argument("--lr",          type=float, default=2e-5)
    parser.add_argument("--num_workers", type=int,   default=2,
                        help="DataLoader workers (set 0 on Windows if errors occur)")
    parser.add_argument("--freeze_clip", action="store_true",
                        help="Freeze CLIP backbone, train classifier head only (use if GPU < 8GB)")
    args = parser.parse_args()
    train(args)
