"""
Verify which model file is used and what output it gives.
Run from backend: python verify_model.py [path/to/image.jpg]
If no image is given, runs on a dummy 224x224 image and prints top-3 predictions.
"""
import sys
from pathlib import Path

# Optional: reduce OMP noise on some systems
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Add backend to path if needed
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inference import (
    WEIGHTS_PATH,
    MODEL_DIR,
    load_inference_artifacts,
    predict_topk,
    build_preprocess,
)
from PIL import Image


def main():
    # 1. Which file is actually used?
    if WEIGHTS_PATH.exists():
        resolved = WEIGHTS_PATH.resolve()
        size_mb = WEIGHTS_PATH.stat().st_size / (1024 * 1024)
        print(f"Model file in use: {resolved}")
        print(f"File size: {size_mb:.2f} MB")
        print()
    else:
        print(f"ERROR: No model file found. Looked for: {WEIGHTS_PATH}")
        return 1

    # 2. Load model and run one inference
    print("Loading model and class map...")
    artifacts = load_inference_artifacts()
    print(f"Class map: {len(artifacts.idx_to_class)} classes")
    print()

    # 3. Get image: from path or dummy
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
        if not image_path.exists():
            print(f"Image not found: {image_path}")
            return 1
        image = Image.open(image_path).convert("RGB")
        print(f"Using image: {image_path}")
    else:
        # Dummy image (gray 224x224) so we can see model output shape and top classes
        image = Image.new("RGB", (224, 224), color=(128, 128, 128))
        print("Using dummy image (224x224). Pass an image path to test on a real photo.")
    print()

    # 4. Run prediction and print output
    top_k = predict_topk(image, artifacts, k=3)
    print("Model output (top-3 predictions):")
    for i, item in enumerate(top_k, 1):
        print(f"  {i}. {item['food']!r}  confidence={item['confidence']:.4f}")
    print()
    print("Verification done. The same model file and pipeline are used by the API.")


if __name__ == "__main__":
    sys.exit(main() or 0)
