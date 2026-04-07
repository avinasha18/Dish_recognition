import logging
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from health_engine import evaluate_health_guidance, load_health_rules
from inference import load_inference_artifacts, predict_topk
from nutrition_engine import estimate_weighted_nutrition, load_nutrition_db
from schemas import AnalyzeMealResponse, UserProfile
from utils import read_image

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Dietary Advisory API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

artifacts = None
nutrition_db = None
health_rules = None


@app.on_event("startup")
def startup_event() -> None:
    global artifacts, nutrition_db, health_rules
    artifacts = load_inference_artifacts()
    nutrition_db = load_nutrition_db()
    health_rules = load_health_rules()


@app.post("/analyze-meal", response_model=AnalyzeMealResponse)
async def analyze_meal(
    file: UploadFile = File(...),
    diabetic: bool = Form(False),
    weight_goal: str = Form("maintain"),
) -> AnalyzeMealResponse:
    if artifacts is None or nutrition_db is None or health_rules is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    if weight_goal not in {"loss", "maintain", "gain"}:
        raise HTTPException(status_code=400, detail="Invalid weight goal")

    image = await read_image(file)
    top_k = predict_topk(image, artifacts, k=3)
    predicted_foods = [item.get("food", "") for item in top_k if item.get("food")]
    logger.info(
        "analyze-meal: top_k=%s",
        [(item.get("food"), round(item.get("confidence", 0), 4)) for item in top_k],
    )

    nutrition = estimate_weighted_nutrition(top_k, nutrition_db)
    profile = UserProfile(diabetic=diabetic, weight_goal=weight_goal)
    guidance = evaluate_health_guidance(nutrition, health_rules, profile.model_dump())

    return AnalyzeMealResponse(
        nutrition=nutrition,
        health_guidance=guidance,
        disclaimer="Estimated based on visual analysis and standard preparation. Values may vary.",
        predicted_foods=predicted_foods,
    )
