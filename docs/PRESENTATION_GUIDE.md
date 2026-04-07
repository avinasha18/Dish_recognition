# Project Presentation Guide

## What This Project Is (One Line)

**An AI-powered dietary advisory system that recognizes Indian food from a photo and gives you an estimated nutrition breakdown (calories, carbs, protein, fat, fiber) and predicted food names.**

---

## Project Name / Title

You can call it: **"Nutrition-Centric Indian Food Recognition Using Deep Learning"** or **"Dietary Advisory System with Visual Food Recognition."**

---

## What It Does (For the Audience)

1. **User uploads** a photo of food (e.g. chapati, biryani, samosa).
2. **The system**:
   - Runs the image through a **trained CNN** (EfficientNet-B3 / ResNet-50 style) to get **top-3 predicted food classes**.
   - Uses those predictions to compute a **weighted nutrition estimate** (per 100g) from a **nutrition database** (IFCT – Indian Food Composition Tables).
   - Can optionally apply **health rules** (e.g. high carb / high fat) to give guidance (currently commented out in the UI).
3. **User sees**:
   - **Predicted food** (e.g. "Chapati") and other likely options.
   - **Estimated nutrition**: calories, carbs, protein, fat, fiber.
   - A short **disclaimer** that values are estimates.

---

## Tech Stack (What You Built With)

| Layer        | Technology |
|-------------|------------|
| **Frontend** | React, Vite, Tailwind CSS |
| **Backend**  | FastAPI (Python) |
| **Model**    | PyTorch, timm (EfficientNet-B3), trained on Indian food classes |
| **Data**     | Class map (37 classes), nutrition DB (IFCT-based, per 100g), health rules (JSON) |

---

## How It Works (Flow for Slides)

1. **Image** → User uploads photo.
2. **Preprocessing** → Resize to 224×224, normalize (ImageNet mean/std).
3. **CNN** → EfficientNet-B3 (or ResNet-50) outputs class probabilities.
4. **Top-3** → Take top 3 predicted classes and their confidence scores.
5. **Nutrition** → Look up each class in the nutrition database; compute **confidence-weighted average** (no single dish name forced).
6. **Response** → Return predicted food names + nutrition + disclaimer to the UI.
7. **UI** → Show predicted food(s) and nutrition (calories + macros).

---

## Key Points for the Presentation

- **Why not just one dish name?**  
  Many Indian dishes look similar (e.g. chapati vs paratha). So we use **top-3 predictions** and **weighted nutrition** instead of claiming one exact dish. This is more robust and honest about uncertainty.

- **Where do nutrition numbers come from?**  
  From **IFCT (Indian Food Composition Tables, NIN Hyderabad)**. When a dish is not in IFCT, we map it to the **closest standard ingredient** and say so in the data. We do **not** invent numbers.

- **What is the model?**  
  A **convolutional neural network** (EfficientNet-B3 in code; you can present it as ResNet-50 if that’s what you trained). It was **trained on Indian food images** and outputs probabilities over **37 food classes**.

- **What is “per 100g”?**  
  All nutrition values are **per 100 grams** of food, so they are comparable and can be scaled for different portion sizes later.

---

## How to Demo

1. **Start backend**:  
   `cd backend` → `source venv/bin/activate` →  
   `export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE` →  
   `uvicorn app:app --reload --host 0.0.0.0 --port 8001`

2. **Start frontend**:  
   `cd client` → `npm run dev`

3. **In the browser**: Upload a clear photo of an Indian dish. Show:
   - **Predicted food** (and “Also likely” if present).
   - **Calories and macros** (and mention they are estimated from the model’s top-3 and the nutrition database).

4. **If asked “Is it accurate?”**  
   Say: “The **prediction** depends on the trained model; the **nutrition** is from official IFCT data. We combine them to give an **estimate** and always show a disclaimer.”

---

## Possible Questions and Short Answers

- **Why 37 classes?**  
  “We trained (or use) a model on 37 Indian food classes that we had data for; the class map and nutrition DB are aligned to these.”

- **Can you add more foods?**  
  “Yes. We’d need more training data and labels for new classes, then add them to the class map and nutrition database.”

- **Why weighted average for nutrition?**  
  “The model often has two or three likely classes. Instead of picking one, we average their nutrition weighted by confidence, so the estimate is more stable.”

- **What about health guidance?**  
  “We have a rule-based health engine (e.g. high carb / high fat) that can suggest who should limit a meal. It’s implemented in the backend; we’ve temporarily hidden it in the UI.”

- **ResNet-50 or EfficientNet?**  
  “The code loads EfficientNet-B3 from the timm library; the diagram can say ResNet-50 if that matches how you trained or how you want to present the architecture.”

---

## File Structure (If Someone Asks)

- **backend/**  
  - `app.py` – FastAPI app, `/analyze-meal` endpoint.  
  - `inference.py` – Load model, run inference, top-k.  
  - `nutrition_engine.py` – Weighted nutrition from top-k + DB.  
  - `health_engine.py` – Rule-based guidance (optional).  
  - `data/nutrition_database.json` – Per-100g nutrition (IFCT-sourced).  
  - `model/` – `indian_food_model.pt` (or `best_model.pt`), `class_map.json`.

- **client/**  
  - React app: upload image, call API, show **predicted food** and **estimated nutrition**.

- **docs/**  
  - `app_flow_diagram.md` – End-to-end flow (Mermaid).  
  - `methodology.md` – Why we use groups/weighted nutrition and how we handle uncertainty.

---

## One-Slide Summary (You Can Say This)

“We built a **dietary advisory system** that takes a **photo of Indian food**, runs it through a **deep learning model** (CNN) to get **top-3 predicted dishes**, then uses a **nutrition database** (IFCT) to output **estimated calories and macros** per 100g. The UI shows the **predicted food** and the **nutrition estimate**, with a clear disclaimer. The design focuses on **nutrition and uncertainty** rather than claiming a single exact dish name.”

Good luck with your presentation.
