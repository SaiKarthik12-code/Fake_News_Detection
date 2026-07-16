"""
test_api.py — Smoke test for TruthLens API
===========================================
Run AFTER starting app.py in another terminal.

Usage:
    python test_api.py
    python test_api.py --image ./cifake/val/fake/0001.jpg
    python test_api.py --text "Moon made of cheese, leaked NASA docs confirm"
"""

import argparse, requests, json, sys

BASE = "http://localhost:8000"

def pr(data):
    print(json.dumps(data, indent=2))
    e = data.get("ensemble", {})
    if e:
        print(f"\n  ▶  {e['label']}  |  confidence: {e['confidence']*100:.1f}%\n")

def check_health():
    print("\n── /health ──────────────────────────────────────────")
    r = requests.get(f"{BASE}/health")
    d = r.json()
    print(json.dumps(d, indent=2))
    if not d.get("text_model_loaded"):
        print("\n  ⚠  RoBERTa not loaded — set TEXT_MODEL_PATH in config.py")
    if not d.get("clip_loaded"):
        print("\n  ⚠  CLIP not loaded — set IMAGE_MODEL_PATH in config.py")
    if not d.get("clip_head_loaded"):
        print("\n  ⚠  CLIP head not trained yet — run train_image_model.py first")

def check_text(text):
    print(f"\n── /predict/text ────────────────────────────────────")
    r = requests.post(f"{BASE}/predict/text", json={"text": text})
    pr(r.json())

def check_image(path):
    print(f"\n── /predict/image ───────────────────────────────────")
    with open(path, "rb") as f:
        r = requests.post(f"{BASE}/predict/image", files={"file": f})
    pr(r.json())

def check_multimodal(text, path):
    print(f"\n── /predict/multimodal ──────────────────────────────")
    with open(path, "rb") as f:
        r = requests.post(f"{BASE}/predict/multimodal", data={"text": text}, files={"file": f})
    pr(r.json())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text",  default="Scientists discover that vaccines contain microchips, leaked government document confirms.")
    parser.add_argument("--image", default=None)
    args = parser.parse_args()

    try:
        check_health()
        check_text(args.text)
        if args.image:
            check_image(args.image)
            check_multimodal(args.text, args.image)
        else:
            print("\n  (Pass --image path/to/image.jpg to test image + multimodal endpoints)")
    except requests.exceptions.ConnectionError:
        print("\n❌ API not reachable. Run this first:\n   python app.py\n")
        sys.exit(1)
