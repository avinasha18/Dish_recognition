from typing import Dict, List, Optional


def compute_group_nutrition(
    top_3: List[Dict[str, float]],
    food_groups: Dict[str, dict],
    food_to_group: Dict[str, str],
) -> Dict[str, object]:
    group_scores: Dict[str, float] = {}
    for item in top_3:
        food = item.get("food")
        confidence = float(item.get("confidence", 0.0))
        if food is None:
            continue
        group = food_to_group.get(food)
        if group is None:
            continue
        group_scores[group] = group_scores.get(group, 0.0) + confidence

    dominant_group = max(group_scores, key=group_scores.get) if group_scores else "unknown"
    group_profile = _get_group_profile(food_groups, dominant_group)

    estimated_nutrition: Optional[Dict[str, object]] = None
    if isinstance(group_profile, dict):
        estimated_nutrition = {
            "calories": group_profile.get("calories_kcal"),
            "carbs": group_profile.get("carbohydrates_g"),
            "protein": group_profile.get("protein_g"),
            "fat": group_profile.get("fat_g"),
            "fiber": group_profile.get("fiber_g"),
            "basis": food_groups.get("basis", "per_100g"),
        }

    if dominant_group == "unknown":
        confidence_note = "Food group could not be determined from the top-3 predictions."
    else:
        confidence_note = (
            "Nutrition estimated based on the dominant food group derived from top-3 predictions."
        )

    return {
        "food_group": dominant_group,
        "estimated_nutrition": estimated_nutrition,
        "confidence_note": confidence_note,
    }


def _get_group_profile(food_groups: Dict[str, dict], group_name: str) -> Optional[dict]:
    groups = food_groups.get("groups", {})
    group = groups.get(group_name)
    if not isinstance(group, dict):
        return None
    return group.get("canonical_nutrition_per_100g")
