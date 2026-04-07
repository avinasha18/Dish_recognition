"""
Check if the trained model file loads and runs without errors.
Run from backend: python check_model.py

Usage:
  python check_model.py          # full check (load model + forward pass)
  python check_model.py --quick  # only check file exists and size
"""
import json
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "model"
WEIGHTS_PATH = MODEL_DIR / "best_model.pt"
if not WEIGHTS_PATH.exists():
    WEIGHTS_PATH = MODEL_DIR / "indian_food_model.pt"
CLASS_MAP_PATH = MODEL_DIR / "class_map.json"


def quick_check():
    """Only verify file exists and has reasonable size (no torch needed)."""
    if not WEIGHTS_PATH.exists():
        print(f"FAIL: Model file not found: {WEIGHTS_PATH}")
        return 1
    size_mb = WEIGHTS_PATH.stat().st_size / (1024 * 1024)
    print(f"OK: {WEIGHTS_PATH.name} exists ({size_mb:.2f} MB).")
    if size_mb < 0.01:
        print("WARN: File is very small; may be corrupted or empty.")
    return 0


def main():
    if "--quick" in sys.argv:
        return quick_check()

    # Set before importing torch to avoid OMP errors on some systems
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    print(f"Checking model at: {WEIGHTS_PATH}")
    print("-" * 50)

    if not WEIGHTS_PATH.exists():
        print("FAIL: Model file not found.")
        sys.exit(1)
    print("OK: Model file exists.")

    if not CLASS_MAP_PATH.exists():
        print("FAIL: class_map.json not found.")
        sys.exit(1)
    with CLASS_MAP_PATH.open("r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    num_classes = len(class_to_idx)
    print(f"OK: class_map.json loaded ({num_classes} classes).")

    print("Loading PyTorch and model file...")
    import torch

    # 1. Load model file (no extra model code — use only the file you provide)
    try:
        checkpoint = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"FAIL: Could not load model file: {e}")
        sys.exit(1)
    print("OK: Model file loaded.")

    # 2. Get nn.Module from file (saved model or checkpoint['model'])
    try:
        if isinstance(checkpoint, torch.nn.Module):
            model = checkpoint
        elif isinstance(checkpoint, dict):
            model = checkpoint.get("model") or checkpoint.get("module")
            if model is None or not isinstance(model, torch.nn.Module):
                print("FAIL: Model file must contain an nn.Module or dict with 'model' key.")
                sys.exit(1)
        else:
            print("FAIL: Model file must be a saved nn.Module or dict with 'model' key.")
            sys.exit(1)
        model.eval()
    except Exception as e:
        print(f"FAIL: Model load failed: {e}")
        sys.exit(1)
    print("OK: Model ready.")

    # 3. Dummy forward pass
    try:
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            out = model(dummy)
        assert out.shape == (1, num_classes), f"Expected (1, {num_classes}), got {out.shape}"
        probs = torch.softmax(out, dim=1)
        top_prob, top_idx = probs.max(dim=1)
        idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}
        pred_name = idx_to_class.get(top_idx.item(), "?")
        print(f"OK: Forward pass works. Example: top class index {top_idx.item()} -> '{pred_name}'")
    except Exception as e:
        print(f"FAIL: Forward pass failed: {e}")
        sys.exit(1)

    print("-" * 50)
    print("Model check passed: file is valid and runnable.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
