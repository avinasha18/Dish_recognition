from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from inference import load_artifacts, predict, predict_with_nutrition

app = FastAPI(title="Indian Food Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000","http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

artifacts = None


@app.on_event("startup")
def startup_event() -> None:
    global artifacts
    artifacts = load_artifacts()


async def _read_image(upload: UploadFile) -> Image.Image:
    if upload.content_type is None or not upload.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image")
    try:
        content = await upload.read()
        image = Image.open(BytesIO(content)).convert("RGB")
        return image
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Failed to process image") from exc


@app.post("/predict")
async def predict_food(file: UploadFile = File(...)) -> dict:
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    image = await _read_image(file)
    predicted, confidence, top_3 = predict(image, artifacts)
    return {
        "predicted_food": predicted,
        "confidence": confidence,
        "top_3": top_3,
    }


@app.post("/analyze-food")
async def analyze_food(file: UploadFile = File(...)) -> dict:
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    image = await _read_image(file)
    return predict_with_nutrition(image, artifacts)
