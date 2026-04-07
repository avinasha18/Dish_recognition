import json
from pathlib import Path
from typing import Dict, List


DATA_DIR = Path(__file__).parent / "data"
HEALTH_RULES_PATH = DATA_DIR / "health_rules.json"


def load_health_rules() -> dict:
    if not HEALTH_RULES_PATH.exists():
        raise FileNotFoundError(f"Missing health rules at {HEALTH_RULES_PATH}")
    with HEALTH_RULES_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "rules" not in payload:
        raise ValueError("health_rules.json must include a 'rules' object")
    return payload


def evaluate_health_guidance(
    nutrition: Dict[str, float], health_rules: dict, user_profile: Dict[str, object]
) -> Dict[str, object]:
    rules = health_rules.get("rules", {})
    limit_for: List[str] = []
    avoid_for: List[str] = []
    advice: List[str] = []
    suggestions: List[str] = []

    def add_unique(target: List[str], values: List[str]) -> None:
        for value in values:
            if value not in target:
                target.append(value)

    for rule in rules.values():
        nutrient = rule.get("nutrient")
        if nutrient is None or nutrient not in nutrition:
            continue
        value = nutrition.get(nutrient)
        if value is None:
            continue
        threshold = rule.get("threshold")
        comparison = rule.get("comparison")
        if threshold is None or comparison is None:
            continue

        triggered = False
        if comparison == "gte" and value >= threshold:
            triggered = True
        if comparison == "lte" and value <= threshold:
            triggered = True

        if not triggered:
            continue

        add_unique(limit_for, rule.get("limit", []))
        add_unique(avoid_for, rule.get("avoid", []))
        if rule.get("advice"):
            advice.append(rule["advice"])

    calories = nutrition.get("calories")
    if calories is not None and calories >= 350:
        portion_guidance = "Small portion recommended."
        timing_advice = "Prefer lunch or early dinner."
        suggestions.append("Limit frequency and avoid extra sides.")
    elif calories is not None and calories <= 200:
        portion_guidance = "Standard portion is reasonable."
        timing_advice = "Suitable for breakfast or lunch."
    else:
        portion_guidance = "Moderate portion recommended."
        timing_advice = "Prefer lunch or early dinner."

    carbs = nutrition.get("carbs")
    if carbs is not None and carbs >= 40:
        suggestions.append("Pair with protein or fiber to balance glucose response.")

    fiber = nutrition.get("fiber")
    if fiber is not None and fiber <= 3:
        suggestions.append("Add fiber-rich sides like salad, sprouts, or legumes.")

    fat = nutrition.get("fat")
    if fat is not None and fat >= 10:
        suggestions.append("Choose grilled, baked, or steamed preparations when possible.")

    recommended_for = ["general"]

    diabetic = bool(user_profile.get("diabetic", False))
    if diabetic and "diabetes" in limit_for:
        advice.append("If diabetic, keep portions smaller and monitor post-meal glucose.")
    weight_goal = user_profile.get("weight_goal")
    if weight_goal == "loss":
        advice.append("For weight loss, keep this as an occasional or smaller portion meal.")
    elif weight_goal == "gain":
        advice.append("For weight gain, pair with protein-rich sides for balance.")

    return {
        "recommended_for": recommended_for,
        "limit_for": limit_for,
        "avoid_for": avoid_for,
        "portion_guidance": portion_guidance,
        "timing_advice": timing_advice,
        "advice": advice,
        "suggestions": suggestions,
    }
