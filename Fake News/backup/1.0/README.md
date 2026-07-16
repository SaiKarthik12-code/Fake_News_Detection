# TruthLens — AI Fake News Detection
### RoBERTa (text) + CLIP (image) · Pure PyTorch · No TensorFlow

---

## File Structure

```
fake-news-detector/
├── index.html                ← Open in browser (frontend)
├── app.py                    ← FastAPI backend
├── config.py                 ← ⬅ EDIT THIS — all settings here
├── train_image_model.py      ← Fine-tune CLIP on CIFAKE
├── test_api.py               ← Smoke-test the API
├── requirements.txt
│
├── models/
│   ├── roberta-fakenews/     ← ⬅ your fine-tuned RoBERTa (already have)
│   └── clip-fakenews/        ← ⬅ created after training
│       ├── config.json
│       ├── pytorch_model.bin
│       ├── classifier_head.pt
│       └── model_meta.json
│
└── cifake/                   ← ⬅ CIFAKE dataset (download from Kaggle)
    ├── train/
    │   ├── real/
    │   └── fake/
    └── val/
        ├── real/
        └── fake/
```

---

## Step-by-Step Setup

### 1. Install requirements
```bash
pip install -r requirements.txt
```

### 2. Place your RoBERTa model
```
models/roberta-fakenews/   ← your existing fine-tuned RoBERTa folder
```
Update `config.py` if the path is different.

### 3. Download CIFAKE dataset
https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

Unzip it. The script auto-renames REAL→real, FAKE→fake, test→val.

### 4. Train CLIP image model

**With GPU (recommended):**
```bash
python train_image_model.py --data_dir ./cifake --epochs 5 --batch_size 16
```

**On CPU / low GPU RAM (use freeze):**
```bash
python train_image_model.py --data_dir ./cifake --epochs 3 --batch_size 8 --freeze_clip
```

**On Windows if DataLoader crashes:**
```bash
python train_image_model.py --data_dir ./cifake --num_workers 0
```

Training saves the best model to `./models/clip-fakenews/` automatically.

### 5. Update config.py after training
```python
IMAGE_MODEL_PATH = "./models/clip-fakenews"
```

### 6. Start the API
```bash
python app.py
```
→ http://localhost:8000
→ http://localhost:8000/docs  (Swagger UI)

### 7. Open frontend
Open `index.html` in your browser.
Green dot in the header = API connected.

### 8. Test everything
```bash
python test_api.py
python test_api.py --image ./cifake/val/fake/0001.jpg
```

---

## config.py Quick Reference

| Key | Default | What it does |
|---|---|---|
| `TEXT_MODEL_PATH` | `./models/roberta-fakenews` | Your RoBERTa folder |
| `IMAGE_MODEL_PATH` | `openai/clip-vit-base-patch32` | → change to `./models/clip-fakenews` after training |
| `TEXT_WEIGHT` | `0.5` | Ensemble weight for text model |
| `IMAGE_WEIGHT` | `0.5` | Ensemble weight for image model |
| `FAKE_THRESHOLD` | `0.65` | Above this → FAKE |
| `REAL_THRESHOLD` | `0.40` | Below this → REAL |

---

## API Endpoints

| Endpoint | Method | Body |
|---|---|---|
| `GET  /health` | GET | — |
| `POST /predict/text` | POST JSON | `{"text": "..."}` |
| `POST /predict/image` | POST form | `file=image` |
| `POST /predict/multimodal` | POST form | `text=...` + `file=image` |

---

## Troubleshooting

**Predictions seem flipped (FAKE shown as REAL)**
→ In `config.py`: swap `TEXT_LABELS = {0: "FAKE", 1: "REAL"}`

**DataLoader error on Windows**
→ Add `--num_workers 0` to training command

**CUDA out of memory**
→ Reduce `--batch_size` to 8 or 4, or add `--freeze_clip`

**CLIP head not loaded (shown in /health)**
→ Training not done yet. Run `train_image_model.py` first.
→ Until then, CLIP runs in zero-shot mode (less accurate but works).
