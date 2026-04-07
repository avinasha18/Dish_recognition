from typing import List, Literal, Optional

from pydantic import BaseModel


class UserProfile(BaseModel):
    diabetic: bool = False
    weight_goal: Literal["loss", "maintain", "gain"] = "maintain"


class NutritionEstimate(BaseModel):
    calories: Optional[float] = None
    carbs: Optional[float] = None
    protein: Optional[float] = None
    fat: Optional[float] = None
    fiber: Optional[float] = None
    basis: str = "per_100g"


class HealthGuidance(BaseModel):
    recommended_for: List[str]
    limit_for: List[str]
    avoid_for: List[str]
    portion_guidance: str
    timing_advice: str
    advice: List[str]
    suggestions: List[str]


class AnalyzeMealResponse(BaseModel):
    nutrition: NutritionEstimate
    health_guidance: HealthGuidance
    disclaimer: str
    predicted_foods: List[str] = []  # Top-3 food names from the model
