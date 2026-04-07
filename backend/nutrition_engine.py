import json
from pathlib import Path
from typing import Dict, List, Optional


DATA_DIR = Path(__file__).parent / "data"
NUTRITION_DB_PATH = DATA_DIR / "nutrition_database.json"


def load_nutrition_db() -> dict:
    if not NUTRITION_DB_PATH.exists():
        raise FileNotFoundError(f"Missing nutrition database at {NUTRITION_DB_PATH}")
    with NUTRITION_DB_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "foods" not in payload:
        raise ValueError("nutrition_database.json must include a 'foods' object")
    return payload


# Map class_map names (normalized) to nutrition_database keys when they differ
CLASS_TO_NUTRITION_ALIAS: Dict[str, str] = {
    "chole_bhature": "chole_bature",
    "pani_puri": "paani_puri",
    "masala_dosa": "dosa",
    "paneer_butter_masala": "kadai_paneer",
}


def _food_to_nutrition_key(food: str) -> str:
    """Normalize predicted class name (e.g. 'aloo gobi') to nutrition_database key (e.g. 'aloo_gobi')."""
    if not food or not isinstance(food, str):
        return ""
    key = food.strip().lower().replace(" ", "_")
    return CLASS_TO_NUTRITION_ALIAS.get(key, key)


def estimate_weighted_nutrition(
    top_k: List[Dict[str, float]], nutrition_db: dict
) -> Dict[str, Optional[float]]:
    foods = nutrition_db.get("foods", {})
    totals = {"calories": 0.0, "carbs": 0.0, "protein": 0.0, "fat": 0.0, "fiber": 0.0}
    weights = {"calories": 0.0, "carbs": 0.0, "protein": 0.0, "fat": 0.0, "fiber": 0.0}

    for item in top_k:
        food = item.get("food")
        confidence = float(item.get("confidence", 0.0))
        if not food or confidence <= 0:
            continue
        key = _food_to_nutrition_key(food)
        if not key:
            continue
        entry = foods.get(key)
        if not entry:
            continue
        for key in totals.keys():
            value = entry.get(key)
            if value is None:
                continue
            totals[key] += value * confidence
            weights[key] += confidence

    estimated: Dict[str, Optional[float]] = {}
    for key, total in totals.items():
        if weights[key] == 0:
            estimated[key] = None
        else:
            estimated[key] = round(total / weights[key], 2)

    estimated["basis"] = nutrition_db.get("basis", "per_100g")
    return estimated
