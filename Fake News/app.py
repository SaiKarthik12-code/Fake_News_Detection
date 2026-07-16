"""
app.py — TruthLens Backend  (PyTorch only, no TensorFlow)
=========================================================
  Text   → Fine-tuned RoBERTa  (WELFake)
  Image  → Fine-tuned CLIP     (CIFAKE)
  Both   → Weighted ensemble

Features:
  ✅ Rate limiting        (20 req/min per IP)
  ✅ Input validation     (text length cap, image size cap)
  ✅ Sliding-window text  (handles articles > 512 tokens)
  ✅ Prediction caching   (lru_cache — avoids repeat RoBERTa calls)
  ✅ Batch text endpoint  (/predict/batch — up to 20 texts)
  ✅ CSV history export   (/history/{username}/export)
  ✅ Thread-safe SQLite
  ✅ CLIPHead key fix     (nn.Sequential)
  ✅ Feature extraction   (_extract_features handles HF version diff)
  ✅ Smart head search    (looks in multiple locations for classifier_head.pt)

Run:
    pip install -r requirements.txt
    python app.py
    → http://localhost:8000
    → http://localhost:8000/docs
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from pydantic import BaseModel, validator
from typing import Optional, List
from functools import lru_cache
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import io, os, json, traceback, sqlite3, datetime, csv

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

# ─────────────────────────────────────────────
# Rate limiter
# ─────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="TruthLens API", version="4.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
MAX_TEXT_CHARS  = 10_000
MAX_IMAGE_BYTES = 10 * 1024 * 1024   # 10 MB
MAX_BATCH_SIZE  = 20

# ─────────────────────────────────────────────
# Global model holders
# ─────────────────────────────────────────────
text_tokenizer  = None
text_model      = None
clip_processor  = None
clip_backbone   = None
clip_classifier = None


# ─────────────────────────────────────────────
# CLIP classifier head
# nn.Sequential → saved keys: "0.weight", "3.weight"
# ─────────────────────────────────────────────
class CLIPHead(nn.Sequential):
    def __init__(self, hidden_dim: int = 512):
        super().__init__(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )


# ─────────────────────────────────────────────
# Find classifier_head.pt in multiple locations
# ─────────────────────────────────────────────
def find_head_path(model_dir: str) -> Optional[str]:
    """
    Search for classifier_head.pt in several likely locations.
    Returns the path if found, None otherwise.
    """
    candidates = [
        os.path.join(model_dir, "classifier_head.pt"),
        os.path.join(os.path.dirname(model_dir), "classifier_head.pt"),
        os.path.join(".", "classifier_head.pt"),
        os.path.join(".", "models", "classifier_head.pt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            print(f"[INFO] Found classifier_head.pt at: {p}")
            return p
    return None


# ─────────────────────────────────────────────
# Startup: load all models
# ─────────────────────────────────────────────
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
        print("       Text prediction will be unavailable until TEXT_MODEL_PATH is set.")

    # ── IMAGE: CLIP ───────────────────────────
    try:
        from transformers import CLIPProcessor, CLIPModel
        print(f"\n[INFO] Loading CLIP from: {IMAGE_MODEL_PATH}")
        clip_processor = CLIPProcessor.from_pretrained(IMAGE_MODEL_PATH)
        clip_backbone  = CLIPModel.from_pretrained(IMAGE_MODEL_PATH)
        clip_backbone.eval().to(DEVICE)

        # Search for classifier head in multiple locations
        head_path = find_head_path(IMAGE_MODEL_PATH)
        meta_path = os.path.join(IMAGE_MODEL_PATH, "model_meta.json")

        if head_path:
            hidden_dim = 512
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                hidden_dim = meta.get("hidden_dim", 512)
                print(f"[INFO] Model meta: val_acc={meta.get('best_val_acc')}, epoch={meta.get('epoch')}")

            clip_classifier = CLIPHead(hidden_dim).to(DEVICE)
            clip_classifier.load_state_dict(
                torch.load(head_path, map_location=DEVICE, weights_only=True)
            )
            clip_classifier.eval()
            print("[INFO] ✅ CLIP + fine-tuned classifier head loaded.")
        else:
            print("[WARN] classifier_head.pt not found in any expected location.")
            print("       Searched in:")
            print(f"         {IMAGE_MODEL_PATH}/classifier_head.pt")
            print(f"         {os.path.dirname(IMAGE_MODEL_PATH)}/classifier_head.pt")
            print(f"         ./classifier_head.pt")
            print("       CLIP running in zero-shot mode until head is found.")

    except Exception as e:
        print(f"[WARN] CLIP not loaded: {e}")
        traceback.print_exc()


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def TEXT_LABELS_INVERSE(label_name: str) -> int:
    for k, v in TEXT_LABELS.items():
        if v == label_name:
            return k
    return 1 if label_name == "FAKE" else 0


def _extract_features(raw):
    """Handle both plain tensor and HF model output objects."""
    if torch.is_tensor(raw):
        return raw
    if hasattr(raw, "pooler_output") and raw.pooler_output is not None:
        return raw.pooler_output
    if hasattr(raw, "last_hidden_state"):
        return raw.last_hidden_state[:, 0, :]
    raise ValueError(f"Cannot extract features from: {type(raw)}")


def _sliding_window_text(text: str) -> str:
    """
    For articles longer than TEXT_MAX_LEN tokens:
    keep first half + last half of token budget.
    Captures headline + conclusion without silent truncation.
    """
    tokens     = text_tokenizer.encode(text, add_special_tokens=False)
    max_tokens = TEXT_MAX_LEN - 2
    if len(tokens) <= max_tokens:
        return text
    half   = max_tokens // 2
    tokens = tokens[:half] + tokens[-half:]
    return text_tokenizer.decode(tokens, skip_special_tokens=True)


# ─────────────────────────────────────────────
# Text prediction  (with LRU cache)
# ─────────────────────────────────────────────
@lru_cache(maxsize=512)
def _predict_text_cached(text: str) -> tuple:
    if text_model is None or text_tokenizer is None:
        raise RuntimeError("Text model not loaded.")

    processed = _sliding_window_text(text)
    inputs    = text_tokenizer(
        processed,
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
    return fake_prob, real_prob


def predict_text(text: str) -> dict:
    try:
        fake_prob, real_prob = _predict_text_cached(text)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    label = "FAKE" if fake_prob > real_prob else "REAL"
    return {
        "label":     label,
        "fake_prob": round(fake_prob, 4),
        "real_prob": round(real_prob, 4),
    }


# ─────────────────────────────────────────────
# Image prediction
# ─────────────────────────────────────────────
def predict_image(pil_image: Image.Image, text_hint: Optional[str] = None) -> dict:
    if clip_backbone is None or clip_processor is None:
        raise HTTPException(status_code=503, detail="CLIP model not loaded.")

    inputs       = clip_processor(images=pil_image, return_tensors="pt", padding=True).to(DEVICE)
    pixel_values = inputs["pixel_values"]

    with torch.no_grad():
        image_features = _extract_features(
            clip_backbone.get_image_features(pixel_values=pixel_values)
        )
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        if clip_classifier is not None:
            # Fine-tuned head
            logits    = clip_classifier(image_features)
            probs     = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
            real_prob = float(probs[0])
            fake_prob = float(probs[1])
        else:
            # Zero-shot fallback
            real_caption = text_hint or "A real, authentic news photograph."
            fake_caption = "A fake, AI-generated, or manipulated image."
            text_inputs  = clip_processor(
                text=[real_caption, fake_caption],
                return_tensors="pt",
                padding=True,
            ).to(DEVICE)
            text_features = _extract_features(
                clip_backbone.get_text_features(**text_inputs)
            )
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


# ─────────────────────────────────────────────
# Ensemble fusion
# ─────────────────────────────────────────────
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


# ─────────────────────────────────────────────
# Pydantic models with validation
# ─────────────────────────────────────────────
class TextRequest(BaseModel):
    text: str

    @validator("text")
    def validate_text(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("Text cannot be empty.")
        if len(v) > MAX_TEXT_CHARS:
            raise ValueError(f"Text too long — max {MAX_TEXT_CHARS:,} characters.")
        return v


class BatchTextRequest(BaseModel):
    texts: List[str]

    @validator("texts")
    def validate_texts(cls, v):
        if not v:
            raise ValueError("Texts list cannot be empty.")
        if len(v) > MAX_BATCH_SIZE:
            raise ValueError(f"Too many texts — max {MAX_BATCH_SIZE} per batch.")
        return [t.strip() for t in v if t.strip()]


class SaveRequest(BaseModel):
    username:   str
    verdict:    str
    confidence: float
    mode:       str
    snippet:    Optional[str] = None


# ─────────────────────────────────────────────
# Prediction endpoints
# ─────────────────────────────────────────────
@app.post("/predict/text")
@limiter.limit("20/minute")
async def api_text(request: Request, req: TextRequest):
    """Classify news text using RoBERTa."""
    result = predict_text(req.text)
    return {
        "mode":        "text",
        "text_model":  result,
        "image_model": None,
        "ensemble":    fuse(result, None),
    }


@app.post("/predict/image")
@limiter.limit("20/minute")
async def api_image(request: Request, file: UploadFile = File(...)):
    """Classify a news image using CLIP."""
    raw = await file.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large — max {MAX_IMAGE_BYTES // 1024 // 1024}MB."
        )
    pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
    result    = predict_image(pil_image)
    return {
        "mode":        "image",
        "text_model":  None,
        "image_model": result,
        "ensemble":    fuse(None, result),
    }


@app.post("/predict/multimodal")
@limiter.limit("20/minute")
async def api_multimodal(
    request: Request,
    text: Optional[str]        = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """Classify using text + image ensemble."""
    text_result  = None
    image_result = None

    if text and text.strip():
        t = text.strip()
        if len(t) > MAX_TEXT_CHARS:
            raise HTTPException(
                status_code=400,
                detail=f"Text too long — max {MAX_TEXT_CHARS:,} chars."
            )
        text_result = predict_text(t)

    if file:
        raw = await file.read()
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image too large — max 10MB.")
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


@app.post("/predict/batch")
@limiter.limit("5/minute")
async def api_batch(request: Request, req: BatchTextRequest):
    """Classify up to 20 news texts in a single call."""
    results = []
    for text in req.texts:
        try:
            r = predict_text(text)
            results.append({
                "text":     text[:80] + ("…" if len(text) > 80 else ""),
                "result":   r,
                "ensemble": fuse(r, None),
            })
        except Exception as e:
            results.append({"text": text[:80], "error": str(e)})
    return {"count": len(results), "results": results}


# ─────────────────────────────────────────────
# Info endpoints
# ─────────────────────────────────────────────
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


@app.get("/model-info")
def model_info():
    roberta_info = {}
    config_path  = os.path.join(TEXT_MODEL_PATH, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        roberta_info = {
            "model_type":  cfg.get("model_type", "roberta"),
            "hidden_size": cfg.get("hidden_size"),
            "num_layers":  cfg.get("num_hidden_layers"),
            "num_labels":  cfg.get("num_labels"),
            "max_length":  TEXT_MAX_LEN,
            "labels":      TEXT_LABELS,
        }

    clip_info     = {}
    meta_path     = os.path.join(IMAGE_MODEL_PATH, "model_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            clip_info = json.load(f)
    clip_cfg_path = os.path.join(IMAGE_MODEL_PATH, "config.json")
    if os.path.exists(clip_cfg_path):
        with open(clip_cfg_path) as f:
            ccfg = json.load(f)
        clip_info["base_model"]     = ccfg.get("model_type", "clip")
        clip_info["image_size"]     = ccfg.get("vision_config", {}).get("image_size")
        clip_info["projection_dim"] = ccfg.get("projection_dim")

    return {
        "roberta": {
            "path":   TEXT_MODEL_PATH,
            "loaded": text_model is not None,
            "config": roberta_info,
        },
        "clip": {
            "path":          IMAGE_MODEL_PATH,
            "loaded":        clip_backbone is not None,
            "head_loaded":   clip_classifier is not None,
            "training_info": clip_info,
        },
        "ensemble": {
            "text_weight":    TEXT_WEIGHT,
            "image_weight":   IMAGE_WEIGHT,
            "fake_threshold": FAKE_THRESHOLD,
            "real_threshold": REAL_THRESHOLD,
        },
    }


@app.get("/", response_class=HTMLResponse)
def serve_home():
    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# ─────────────────────────────────────────────
# SQLite History DB
# ─────────────────────────────────────────────
DB_PATH = "./history.db"


def get_db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    con = get_db()
    con.execute("""
        CREATE TABLE IF NOT EXISTS searches (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            username   TEXT    NOT NULL,
            verdict    TEXT    NOT NULL,
            confidence REAL    NOT NULL,
            mode       TEXT    NOT NULL,
            snippet    TEXT,
            timestamp  TEXT    NOT NULL
        )
    """)
    con.commit()
    con.close()


init_db()


@app.post("/history/save")
def save_history(req: SaveRequest):
    if not req.username.strip():
        raise HTTPException(status_code=400, detail="Username required.")
    ts  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    con = get_db()
    con.execute(
        "INSERT INTO searches (username, verdict, confidence, mode, snippet, timestamp) "
        "VALUES (?,?,?,?,?,?)",
        (req.username.strip(), req.verdict, req.confidence, req.mode, req.snippet or "", ts)
    )
    con.commit()
    con.close()
    return {"status": "saved"}


@app.get("/history/{username}")
def get_history(username: str, limit: int = 50):
    con  = get_db()
    rows = con.execute(
        "SELECT verdict, confidence, mode, snippet, timestamp FROM searches "
        "WHERE username=? ORDER BY id DESC LIMIT ?",
        (username.strip(), limit)
    ).fetchall()
    con.close()
    return {
        "username": username,
        "searches": [
            {"verdict": r[0], "confidence": r[1], "mode": r[2], "snippet": r[3], "time": r[4]}
            for r in rows
        ],
    }


@app.delete("/history/{username}")
def clear_history(username: str):
    con = get_db()
    con.execute("DELETE FROM searches WHERE username=?", (username.strip(),))
    con.commit()
    con.close()
    return {"status": "cleared"}


@app.get("/history/{username}/export")
def export_history(username: str):
    """Download full search history as CSV."""
    con  = get_db()
    rows = con.execute(
        "SELECT id, username, verdict, confidence, mode, snippet, timestamp "
        "FROM searches WHERE username=? ORDER BY id DESC",
        (username.strip(),)
    ).fetchall()
    con.close()

    buf = io.StringIO()
    w   = csv.writer(buf)
    w.writerow(["id", "username", "verdict", "confidence", "mode", "snippet", "timestamp"])
    for row in rows:
        w.writerow(list(row))
    buf.seek(0)

    fname = f"{username}_history_{datetime.date.today()}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)