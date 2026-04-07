# Indian Food Model Training (local)

Train the 37-class Indian food classifier in VS Code. Outputs `indian_food_model.pt` and `class_map.json` for the backend.

**Note:** The API server (uvicorn) runs from the **backend** folder, not from here. To run the API: `cd backend && source venv/bin/activate && uvicorn app:app --reload --host 0.0.0.0 --port 8001`

## Setup

1. **Create a virtualenv and install dependencies**

   ```bash
   cd app
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Kaggle API (for dataset download)**

   - A `kaggle.json` is in the `app/` folder (do not commit it; it’s in `.gitignore`).
   - For `kagglehub` to find it, either:
     - **Option A:** Copy it to the standard location:
       ```bash
       mkdir -p ~/.kaggle
       cp app/kaggle.json ~/.kaggle/
       chmod 600 ~/.kaggle/kaggle.json
       ```
     - **Option B:** Set env vars before running:
       ```bash
       export KAGGLE_USERNAME=tejassriavinasha
       export KAGGLE_KEY=KGAT_f87634a216c7f34c7add5ed9ea260f1a
       ```

## Run

From the `app` directory (with venv active):

```bash
python train_model.py
```

- Downloads dataset via kagglehub into cache.
- Creates `app/data/train` and `app/data/val` (80/20 split) for the 37 classes.
- Trains ResNet50 for 15 epochs.
- Saves:
  - `app/output/indian_food_model.pt` — full model (use this in backend).
  - `app/output/indian_food_model_state.pt` — state_dict backup.
  - `app/output/class_map.json` — class name → index (same order as backend).

## Use in backend

Copy the saved files into the backend model folder:

```bash
cp app/output/indian_food_model.pt backend/model/
cp app/output/class_map.json backend/model/
```

Restart the API; it will load the new model and class map.
