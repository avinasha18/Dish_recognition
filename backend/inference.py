"""
Image classification using only the model file you provide.
Supports: (1) full model or checkpoint['model'], (2) checkpoint['state_dict'] with expected architecture.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import torch

logger = logging.getLogger(__name__)
from PIL import Image
from torchvision import transforms

from nutrition import compute_group_nutrition

MODEL_DIR = Path(__file__).parent / "model"
# Model file: indian_food_model_2.pt (fallback indian_food_model.pt)
WEIGHTS_PATH = MODEL_DIR / "indian_food_model_2.pt"
if not WEIGHTS_PATH.exists():
    WEIGHTS_PATH = MODEL_DIR / "indian_food_model.pt"
CLASS_MAP_PATH = MODEL_DIR / "class_map.json"

# Canonical class order: index i -> class name. Must match model output and class_map.json.
# Pipeline: model logits -> topk indices -> idx_to_class[index] -> name -> API / nutrition.
CLASS_NAMES_BY_INDEX = [
    "idli",
    "masala dosa",
    "uttapam",
    "medu vada",
    "appam",
    "chapati",
    "ras malai",
    "mysore pak",
    "sheera",
    "fried fish",
    "biryani",
    "butter chicken",
    "paneer butter masala",
    "dal makhani",
    "chole bhature",
    "rajma",
    "aloo gobi",
    "aloo tikki",
    "bhindi masala",
    "kadai paneer",
    "samosa",
    "pani puri",
    "bhel puri",
    "vada pav",
    "pav bhaji",
    "kachori",
    "raj kachori",
    "gulab jamun",
    "jalebi",
    "rasgulla",
    "kulfi",
    "modak",
    "gajar ka halwa",
    "pizza",
    "fried rice",
    "spring rolls",
    "ice cream",
]
NUM_CLASSES = len(CLASS_NAMES_BY_INDEX)
NUTRITION_DB_PATH = MODEL_DIR / "nutrition_database.json"
FOOD_GROUPS_PATH = MODEL_DIR / "food_groups.json"

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ModelArtifacts:
    def __init__(
        self,
        model: torch.nn.Module,
        idx_to_class: Dict[int, str],
        nutrition_db: Dict[str, dict],
        food_groups: Dict[str, dict],
        food_to_group: Dict[str, str],
        device: torch.device,
    ):
        self.model = model
        self.idx_to_class = idx_to_class
        self.nutrition_db = nutrition_db
        self.food_groups = food_groups
        self.food_to_group = food_to_group
        self.device = device


class InferenceArtifacts:
    def __init__(self, model: torch.nn.Module, idx_to_class: Dict[int, str], device: torch.device):
        self.model = model
        self.idx_to_class = idx_to_class
        self.device = device


def _load_class_map() -> Dict[int, str]:
    """Load class_map.json and lock: index -> name must match CLASS_NAMES_BY_INDEX."""
    if not CLASS_MAP_PATH.exists():
        raise FileNotFoundError(f"Missing class map at {CLASS_MAP_PATH}")
    with CLASS_MAP_PATH.open("r", encoding="utf-8") as handle:
        class_to_idx = json.load(handle)
    if not isinstance(class_to_idx, dict) or not class_to_idx:
        raise ValueError("class_map.json must be a non-empty mapping")
    idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}
    # Lock: every index 0..NUM_CLASSES-1 must map to canonical name
    for i in range(NUM_CLASSES):
        name = idx_to_class.get(i)
        expected = CLASS_NAMES_BY_INDEX[i]
        if name != expected:
            raise ValueError(
                f"class_map index {i}: got {name!r}, expected {expected!r}. "
                "class_map.json must match CLASS_NAMES_BY_INDEX in inference.py."
            )
    return idx_to_class


def _load_model_file() -> torch.nn.Module:
    """Load the model from your .pt file: full model, checkpoint['model'], or checkpoint['state_dict']."""
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Missing model file at {WEIGHTS_PATH}")
    logger.info("Loading model from: %s", WEIGHTS_PATH.resolve())
    checkpoint = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, torch.nn.Module):
        model = checkpoint
    elif isinstance(checkpoint, dict):
        # Prefer full model if saved under any common key
        model = (
            checkpoint.get("model")
            or checkpoint.get("module")
            or checkpoint.get("net")
            or checkpoint.get("network")
        )
        if model is not None and isinstance(model, torch.nn.Module):
            pass
        else:
            # Checkpoint has only state_dict (weights): build expected architecture and load
            state_dict = checkpoint.get("state_dict", checkpoint)
            if not isinstance(state_dict, dict) or not state_dict:
                raise ValueError(
                    "Model file must contain an nn.Module (e.g. checkpoint['model']) "
                    "or a state_dict (e.g. checkpoint['state_dict'])."
                )
            # All keys look like parameter names (e.g. "conv.weight") -> state_dict
            def _is_state_dict(d: dict) -> bool:
                for v in list(d.values())[:3]:
                    if not hasattr(v, "shape"):
                        return False
                return True
            if not _is_state_dict(state_dict):
                raise ValueError(
                    "Model file dict has no 'model'/'module' and no valid 'state_dict'. "
                    "Save as torch.save(model, path) or torch.save({'model': model}, path)."
                )
            import timm
            num_classes = NUM_CLASSES
            model = timm.create_model(
                "efficientnet_b3", pretrained=False, num_classes=num_classes
            )
            cleaned = {}
            model_state = model.state_dict()
            for k, v in state_dict.items():
                ck = k.replace("module.", "")
                if ck in model_state and model_state[ck].shape == v.shape:
                    cleaned[ck] = v
            model.load_state_dict(cleaned, strict=False)
            model.eval()
            logger.info("Model loaded from state_dict in %s", WEIGHTS_PATH.name)
            return model
    else:
        raise ValueError("Model file must be a saved nn.Module or dict with 'model' or 'state_dict'.")

    model.eval()
    logger.info("Model loaded from full model in %s", WEIGHTS_PATH.name)
    return model


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON at {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"{path.name} must be a non-empty JSON object")
    return payload


def _build_food_to_group(food_groups: dict) -> Dict[str, str]:
    groups = food_groups.get("groups")
    if not isinstance(groups, dict):
        raise ValueError("food_groups.json must include a 'groups' object")
    food_to_group: Dict[str, str] = {}
    for group_name, group_data in groups.items():
        for food in group_data.get("foods", []):
            food_to_group[str(food)] = str(group_name)
    if not food_to_group:
        raise ValueError("food_groups.json does not contain any food mappings")
    return food_to_group


def load_artifacts() -> ModelArtifacts:
    idx_to_class = _load_class_map()
    model = _load_model_file()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    nutrition_db = _load_json(NUTRITION_DB_PATH)
    food_groups = _load_json(FOOD_GROUPS_PATH)
    food_to_group = _build_food_to_group(food_groups)
    return ModelArtifacts(
        model=model,
        idx_to_class=idx_to_class,
        nutrition_db=nutrition_db,
        food_groups=food_groups,
        food_to_group=food_to_group,
        device=device,
    )


def load_inference_artifacts() -> InferenceArtifacts:
    idx_to_class = _load_class_map()
    model = _load_model_file()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return InferenceArtifacts(model=model, idx_to_class=idx_to_class, device=device)


def build_preprocess() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


@torch.no_grad()
def predict(image: Image.Image, artifacts: ModelArtifacts) -> Tuple[str, float, List[Dict[str, float]]]:
    preprocess = build_preprocess()
    tensor = preprocess(image).unsqueeze(0).to(artifacts.device)
    logits = artifacts.model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    n = probs.shape[0]
    top_probs, top_indices = torch.topk(probs, k=min(3, n))
    top_3 = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        top_3.append({"food": artifacts.idx_to_class.get(idx, str(idx)), "confidence": float(prob)})
    return (
        top_3[0]["food"],
        float(top_3[0]["confidence"]),
        top_3,
    )


@torch.no_grad()
def predict_topk(
    image: Image.Image, artifacts: InferenceArtifacts, k: int = 3
) -> List[Dict[str, float]]:
    # Locked pipeline: image -> model logits -> top-k indices -> idx_to_class (class_map) -> names
    preprocess = build_preprocess()
    tensor = preprocess(image).unsqueeze(0).to(artifacts.device)
    logits = artifacts.model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    n = probs.shape[0]
    top_probs, top_indices = torch.topk(probs, k=min(k, n))
    probs_list = top_probs.tolist()
    indices_list = top_indices.tolist()
    result = [
        {
            "food": artifacts.idx_to_class.get(idx, str(idx)),
            "confidence": float(prob),
        }
        for prob, idx in zip(probs_list, indices_list)
    ]
    # Log raw model output so you can verify index->name mapping matches your training
    logger.info(
        "model top_k: indices=%s -> names=%s probs=%s",
        indices_list,
        [artifacts.idx_to_class.get(i, "?") for i in indices_list],
        [round(p, 4) for p in probs_list],
    )
    return result


@torch.no_grad()
def predict_with_nutrition(image: Image.Image, artifacts: ModelArtifacts) -> dict:
    _, _, top_3 = predict(image, artifacts)
    nutrition_payload = compute_group_nutrition(
        top_3=top_3,
        food_groups=artifacts.food_groups,
        food_to_group=artifacts.food_to_group,
    )
    nutrition_payload["likely_foods"] = [
        {"name": item["food"], "confidence": float(item["confidence"])} for item in top_3
    ]
    return nutrition_payload
