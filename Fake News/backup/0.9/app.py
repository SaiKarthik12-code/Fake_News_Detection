"""
app.py — TruthLens Backend (PyTorch only, no TensorFlow)
=========================================================
  Text  → Fine-tuned RoBERTa
  Image → Fine-tuned CLIP (trained via train_image_model.py)
  Both  → Weighted ensemble

Run:
    python app.py
    → http://localhost:8000
    → http://localhost:8000/docs
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import io, os, json, traceback

from config import (
    TEXT_MODEL_PATH,
    TEXT_MAX_LEN,
    TEXT_LABELS,
    IMAGE_MODEL_PATH,
    IMAGE_MODEL_TYPE,
    TEXT_WEIGHT,
    IMAGE_WEIGHT,
    FAKE_THRESHOLD,
    REAL_THRESHOLD,
    DEVICE,
)

app = FastAPI(title="TruthLens API", version="3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Global model holders
# ──────────────────────────────────────────────
text_tokenizer  = None
text_model      = None
clip_processor  = None
clip_backbone   = None
clip_classifier = None   # the 2-class head


# ──────────────────────────────────────────────
# CLIP classifier head (must match train_image_model.py)
# ──────────────────────────────────────────────
class CLIPHead(nn.Module):
    """Keys saved as '0.weight', '3.weight' — match by not wrapping in named submodule."""
    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        # DO NOT use self.net = ... — that adds "net." prefix to all keys
        # Use add_module with numeric string keys to match saved state_dict
        self.add_module("0", nn.Linear(hidden_dim, 256))
        self.add_module("1", nn.ReLU())
        self.add_module("2", nn.Dropout(0.3))
        self.add_module("3", nn.Linear(256, 2))

    def forward(self, x):
        for m in self.children():
            x = m(x)
        return x


# ──────────────────────────────────────────────
# Startup: load all models
# ──────────────────────────────────────────────
@app.on_event("startup")
async def load_models():
    global text_tokenizer, text_model
    global clip_processor, clip_backbone, clip_classifier

    # ── TEXT: RoBERTa ─────────────────────────
    try:
        from transformers import RobertaTokenizer, RobertaForSequenceClassification
        print(f"\n[INFO] Loading RoBERTa from: {TEXT_MODEL_PATH}")
        text_tokenizer = RobertaTokenizer.from_pretrained(TEXT_MODEL_PATH)
        text_model     = RobertaForSequenceClassification.from_pretrained(TEXT_MODEL_PATH)
        text_model.eval().to(DEVICE)
        print("[INFO] ✅ RoBERTa loaded.")
    except Exception as e:
        print(f"[WARN] RoBERTa not loaded: {e}")
        print("       Text prediction will be unavailable until model path is set.")

    # ── IMAGE: CLIP ───────────────────────────
    try:
        from transformers import CLIPProcessor, CLIPModel
        print(f"\n[INFO] Loading CLIP from: {IMAGE_MODEL_PATH}")
        clip_processor = CLIPProcessor.from_pretrained(IMAGE_MODEL_PATH)
        clip_backbone  = CLIPModel.from_pretrained(IMAGE_MODEL_PATH)
        clip_backbone.eval().to(DEVICE)

        # Load fine-tuned classifier head (if it exists)
        head_path = os.path.join(IMAGE_MODEL_PATH, "classifier_head.pt")
        meta_path = os.path.join(IMAGE_MODEL_PATH, "model_meta.json")

        if os.path.exists(head_path):
            hidden_dim = 512  # default
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                hidden_dim = meta.get("hidden_dim", 512)
                print(f"[INFO] Model meta: val_acc={meta.get('best_val_acc')}, epoch={meta.get('epoch')}")

            clip_classifier = CLIPHead(hidden_dim).to(DEVICE)
            clip_classifier.load_state_dict(torch.load(head_path, map_location=DEVICE))
            clip_classifier.eval()
            print(f"[INFO] ✅ CLIP + fine-tuned classifier head loaded.")
        else:
            # Pretrained base only — zero-shot mode
            print("[INFO] No classifier_head.pt found — using zero-shot CLIP mode.")
            print("       Train the image model first: python train_image_model.py")

    except Exception as e:
        print(f"[WARN] CLIP not loaded: {e}")
        traceback.print_exc()


# ──────────────────────────────────────────────
# Text prediction
# ──────────────────────────────────────────────
def predict_text(text: str) -> dict:
    if text_model is None or text_tokenizer is None:
        raise HTTPException(status_code=503, detail="Text model not loaded. Check TEXT_MODEL_PATH in config.py.")

    inputs = text_tokenizer(
        text,
        max_length=TEXT_MAX_LEN,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        logits = text_model(**inputs).logits

    probs     = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
    real_prob = float(probs[TEXT_LABELS_INVERSE("REAL")])
    fake_prob = float(probs[TEXT_LABELS_INVERSE("FAKE")])
    label     = "FAKE" if fake_prob > real_prob else "REAL"

    return {
        "label":     label,
        "fake_prob": round(fake_prob, 4),
        "real_prob": round(real_prob, 4),
    }

def TEXT_LABELS_INVERSE(label_name: str) -> int:
    for k, v in TEXT_LABELS.items():
        if v == label_name:
            return k
    return 1 if label_name == "FAKE" else 0


# ──────────────────────────────────────────────
# Image prediction
# ──────────────────────────────────────────────
def predict_image(pil_image: Image.Image, text_hint: Optional[str] = None) -> dict:
    if clip_backbone is None or clip_processor is None:
        raise HTTPException(status_code=503, detail="CLIP model not loaded. Check IMAGE_MODEL_PATH in config.py.")

    inputs       = clip_processor(images=pil_image, return_tensors="pt", padding=True).to(DEVICE)
    pixel_values = inputs["pixel_values"]

    with torch.no_grad():
        image_features = clip_backbone.get_image_features(pixel_values=pixel_values)
        if hasattr(image_features, "pooler_output"):       image_features = image_features.pooler_output
        elif hasattr(image_features, "last_hidden_state"): image_features = image_features.last_hidden_state[:, 0, :]
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        if clip_classifier is not None:
            # Fine-tuned head → proper classification
            logits    = clip_classifier(image_features)
            probs     = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
            real_prob = float(probs[0])
            fake_prob = float(probs[1])
        else:
            # Zero-shot fallback using text prompts
            real_caption = text_hint or "A real, authentic news photograph."
            fake_caption = "A fake, AI-generated, or manipulated image."
            text_inputs  = clip_processor(
                text=[real_caption, fake_caption],
                return_tensors="pt",
                padding=True,
            ).to(DEVICE)
            text_features = clip_backbone.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarity    = (image_features @ text_features.T).squeeze()
            probs         = torch.softmax(similarity * 100, dim=-1).cpu().numpy()
            real_prob     = float(probs[0])
            fake_prob     = float(probs[1])

    label = "FAKE" if fake_prob > real_prob else "REAL"
    return {
        "label":     label,
        "fake_prob": round(fake_prob, 4),
        "real_prob": round(real_prob, 4),
    }


# ──────────────────────────────────────────────
# Ensemble fusion
# ──────────────────────────────────────────────
def fuse(text_result: Optional[dict], image_result: Optional[dict]) -> dict:
    if text_result and image_result:
        fake_prob = (
            text_result["fake_prob"]  * TEXT_WEIGHT +
            image_result["fake_prob"] * IMAGE_WEIGHT
        )
    elif text_result:
        fake_prob = text_result["fake_prob"]
    elif image_result:
        fake_prob = image_result["fake_prob"]
    else:
        raise ValueError("No results to fuse.")

    real_prob = 1.0 - fake_prob

    if fake_prob >= FAKE_THRESHOLD:
        label = "FAKE"
    elif fake_prob <= REAL_THRESHOLD:
        label = "REAL"
    else:
        label = "UNCERTAIN"

    return {
        "label":      label,
        "fake_prob":  round(fake_prob, 4),
        "real_prob":  round(real_prob, 4),
        "confidence": round(max(fake_prob, real_prob), 4),
    }


# ──────────────────────────────────────────────
# API Endpoints
# ──────────────────────────────────────────────

class TextRequest(BaseModel):
    text: str

@app.post("/predict/text")
async def api_text(req: TextRequest):
    """Classify news text using RoBERTa."""
    result = predict_text(req.text)
    return {
        "mode":        "text",
        "text_model":  result,
        "image_model": None,
        "ensemble":    fuse(result, None),
    }


@app.post("/predict/image")
async def api_image(file: UploadFile = File(...)):
    """Classify a news image using CLIP."""
    raw       = await file.read()
    pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
    result    = predict_image(pil_image)
    return {
        "mode":        "image",
        "text_model":  None,
        "image_model": result,
        "ensemble":    fuse(None, result),
    }


@app.post("/predict/multimodal")
async def api_multimodal(
    text: Optional[str]        = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """Classify using text + image ensemble."""
    text_result  = None
    image_result = None

    if text and text.strip():
        text_result = predict_text(text.strip())

    if file:
        raw          = await file.read()
        pil_image    = Image.open(io.BytesIO(raw)).convert("RGB")
        image_result = predict_image(pil_image, text_hint=text)

    if not text_result and not image_result:
        raise HTTPException(status_code=400, detail="Provide at least text or an image.")

    return {
        "mode":        "multimodal",
        "text_model":  text_result,
        "image_model": image_result,
        "ensemble":    fuse(text_result, image_result),
    }


@app.get("/health")
def health():
    return {
        "status":             "ok",
        "text_model_loaded":  text_model is not None,
        "clip_loaded":        clip_backbone is not None,
        "clip_head_loaded":   clip_classifier is not None,
        "text_model_path":    TEXT_MODEL_PATH,
        "image_model_path":   IMAGE_MODEL_PATH,
        "device":             str(DEVICE),
        "text_weight":        TEXT_WEIGHT,
        "image_weight":       IMAGE_WEIGHT,
    }


@app.get("/")
def root():
    return {
        "message": "TruthLens API v3 — visit /docs for Swagger UI",
        "endpoints": ["/predict/text", "/predict/image", "/predict/multimodal", "/health"],
    }
@app.get("/model-info")
def model_info():
    import json, os

    # RoBERTa info
    roberta_info = {}
    config_path  = os.path.join(TEXT_MODEL_PATH, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        roberta_info = {
            "model_type":    cfg.get("model_type", "roberta"),
            "hidden_size":   cfg.get("hidden_size"),
            "num_layers":    cfg.get("num_hidden_layers"),
            "num_labels":    cfg.get("num_labels"),
            "max_length":    TEXT_MAX_LEN,
            "labels":        TEXT_LABELS,
        }

    # CLIP info
    clip_info = {}
    meta_path = os.path.join(IMAGE_MODEL_PATH, "model_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            clip_info = json.load(f)

    clip_cfg_path = os.path.join(IMAGE_MODEL_PATH, "config.json")
    if os.path.exists(clip_cfg_path):
        with open(clip_cfg_path) as f:
            ccfg = json.load(f)
        clip_info["base_model"]       = ccfg.get("model_type", "clip")
        clip_info["vision_model"]     = ccfg.get("vision_config", {}).get("model_type")
        clip_info["image_size"]       = ccfg.get("vision_config", {}).get("image_size")
        clip_info["projection_dim"]   = ccfg.get("projection_dim")

    return {
        "roberta": {
            "path":          TEXT_MODEL_PATH,
            "loaded":        text_model is not None,
            "config":        roberta_info,
        },
        "clip": {
            "path":          IMAGE_MODEL_PATH,
            "loaded":        clip_backbone is not None,
            "head_loaded":   clip_classifier is not None,
            "training_info": clip_info,
        },
        "ensemble": {
            "text_weight":   TEXT_WEIGHT,
            "image_weight":  IMAGE_WEIGHT,
            "fake_threshold": FAKE_THRESHOLD,
            "real_threshold": REAL_THRESHOLD,
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
