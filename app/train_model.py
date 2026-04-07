"""
Train Indian food classifier locally (VS Code). Saves model.pt and class_map.json
in app/output/ so you can copy them to backend/model/ without corruption.

Run from project root:  cd app && python train_model.py
Requires: KAGGLE_USERNAME and KAGGLE_KEY env vars for kagglehub download.
"""
import json
import os
import random
import shutil
from pathlib import Path

import kagglehub
import numpy as np
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet50_Weights

# -----------------------------------------------------------------------------
# Paths (all under app/)
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
OUTPUT_DIR = APP_DIR / "output"

# Canonical class order: must match backend inference.CLASS_NAMES_BY_INDEX
# Index i = this class name. Model output index i maps to this name.
TOP_CLASSES = [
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
NUM_CLASSES = len(TOP_CLASSES)

# Training
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# -----------------------------------------------------------------------------
# Dataset: remap ImageFolder labels to our order (0=idli, 1=masala dosa, ...)
# -----------------------------------------------------------------------------
class RemapLabelDataset(torch.utils.data.Dataset):
    """Wraps ImageFolder and maps alphabetical class index to our TOP_CLASSES order."""

    def __init__(self, image_folder_dataset, ordered_class_names):
        self.dataset = image_folder_dataset
        self.ordered_class_names = list(ordered_class_names)
        # ImageFolder uses sorted(class_names) -> index 0,1,2,...
        # Map: alphabetical index -> our index
        self.label_map = [
            self.ordered_class_names.index(c) for c in self.dataset.classes
        ]

    def __getitem__(self, idx):
        img, lab = self.dataset[idx]
        return img, self.label_map[lab]

    def __len__(self):
        return len(self.dataset)


# -----------------------------------------------------------------------------
# 1) Download dataset and create train/val split
# -----------------------------------------------------------------------------
def setup_data():
    print("Downloading dataset via kagglehub...")
    path = kagglehub.dataset_download("dipanshukalra/food-dataset-cleaned")
    base = Path(path)
    dataset_path = base / "Final Dataset - Cleaned"
    if not dataset_path.exists():
        # Some datasets have class folders at root
        dataset_path = base
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    for cls in TOP_CLASSES:
        src = dataset_path / cls
        if not src.exists():
            print(f"Skipping (not in dataset): {cls}")
            continue

        images = [f for f in os.listdir(src) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(images)
        split = int(0.8 * len(images))
        train_imgs = images[:split]
        val_imgs = images[split:]

        (TRAIN_DIR / cls).mkdir(parents=True, exist_ok=True)
        (VAL_DIR / cls).mkdir(parents=True, exist_ok=True)

        for img in train_imgs:
            shutil.copy(src / img, TRAIN_DIR / cls / img)
        for img in val_imgs:
            shutil.copy(src / img, VAL_DIR / cls / img)

    print(f"Train dir: {TRAIN_DIR}, Val dir: {VAL_DIR}")


# -----------------------------------------------------------------------------
# 2) Transforms (match backend inference: 224x224, ImageNet normalize)
# -----------------------------------------------------------------------------
def get_transforms():
    train_tf = transforms.Compose([
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf


# -----------------------------------------------------------------------------
# 3) Build model
# -----------------------------------------------------------------------------
def build_model():
    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)
    return model


# -----------------------------------------------------------------------------
# 4) Train and validate
# -----------------------------------------------------------------------------
def train_and_eval():
    train_tf, val_tf = get_transforms()
    train_data_raw = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_data_raw = datasets.ImageFolder(VAL_DIR, transform=val_tf)

    train_data = RemapLabelDataset(train_data_raw, TOP_CLASSES)
    val_data = RemapLabelDataset(val_data_raw, TOP_CLASSES)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=0)

    model = build_model()
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_loss_list = []
    train_acc_list = []
    test_acc_list = []

    for epoch in range(EPOCHS):
        # Training
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)

        # Validation
        model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        test_acc = correct / total
        test_acc_list.append(test_acc)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Acc: {test_acc:.4f}"
        )

    # Final classification report
    print("\nValidation classification report:")
    print(classification_report(
        np.array(all_labels),
        np.array(all_preds),
        target_names=TOP_CLASSES,
        zero_division=0,
    ))

    return model, train_data_raw.classes


# -----------------------------------------------------------------------------
# 5) Save model and class_map.json (correct format for backend)
# -----------------------------------------------------------------------------
def save_artifacts(model, _alphabetical_classes):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # class_map.json: name -> index in OUR order (0=idli, 1=masala dosa, ...)
    class_map = {name: idx for idx, name in enumerate(TOP_CLASSES)}
    class_map_path = OUTPUT_DIR / "class_map.json"
    with open(class_map_path, "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2)
    print(f"Saved {class_map_path}")

    # Model: save FULL model so backend can load with torch.load() and use as-is
    # (Backend expects nn.Module or checkpoint['model']; no need to build ResNet50 there.)
    model.eval()
    model.cpu()

    model_path = OUTPUT_DIR / "indian_food_model.pt"
    torch.save(model, model_path)
    print(f"Saved full model to {model_path}")

    # Backup: state_dict only (in case you want to load into a new ResNet50 later)
    state_path = OUTPUT_DIR / "indian_food_model_state.pt"
    torch.save({"state_dict": model.state_dict(), "num_classes": NUM_CLASSES}, state_path)
    print(f"Saved state_dict backup to {state_path}")

    print("\nCopy to backend:")
    print(f"  cp {model_path} ../backend/model/")
    print(f"  cp {OUTPUT_DIR / 'class_map.json'} ../backend/model/")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    print(f"Device: {DEVICE}")
    print(f"Num classes: {NUM_CLASSES}")

    setup_data()
    model, _ = train_and_eval()
    save_artifacts(model, None)


if __name__ == "__main__":
    main()
