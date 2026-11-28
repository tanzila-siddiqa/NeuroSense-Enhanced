
"""
Leakage-safe drawing architecture comparison for NeuroSense.

Image architectures:
- ResNet18
- VGG16
- VGG19
- ResNet50
- MobileNetV2
- InceptionResNetV2
- EfficientNetV2-S
- ConvNeXt-Tiny

Key properties:
- Participant-aware train/validation/test split.
- Identical deterministic participant splits across architectures.
- Augmentation is applied ONLY to training images.
- ImageNet normalization.
- Class-weighted loss.
- Early stopping based on validation loss.
- Architecture-specific input image sizes.
- Saves experiment results separately from production models.

Run from the project root:

python -m ml.train_drawing_experiment --task spiral --model resnet18 --epochs 30
"""

from pathlib import Path
import argparse
import json
import random
import re
import copy

import numpy as np
from PIL import Image

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)


# ============================================================
# SETTINGS
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

BASE_DIR = Path(__file__).resolve().parent

ORIGINAL_DIR = BASE_DIR / "datasets" / "drawing"

AUGMENTED_DIR = (
    BASE_DIR / "datasets" / "drawing" / "circle_augmented"
)

# Separate folder for architecture comparison experiments.
# This does NOT overwrite production models or circle regularization results.
MODEL_DIR = (
    BASE_DIR / "experiments" / "image_model_comparison"
)

CLASSES = ["healthy", "parkinson"]

CLASS_TO_ID = {
    "healthy": 0,
    "parkinson": 1,
}

BATCH_SIZE = 16

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

PATIENCE = 6


# ============================================================
# PARTICIPANT ID
# ============================================================

def get_participant_id(filename):
    """
    Extract participant ID from filenames.

    Examples:
        ...H1...  -> H1
        ...H12... -> H12
        ...P3...  -> P3

    Augmented files retain their original participant ID.
    """

    stem = Path(filename).stem

    matches = re.findall(
        r"([HP]\d+)",
        stem,
        flags=re.IGNORECASE
    )

    if matches:
        return matches[-1].upper()

    numbers = re.findall(r"\d+", stem)

    if numbers:
        return numbers[-1]

    return stem


# ============================================================
# GET ORIGINAL IMAGES
# ============================================================

def get_original_images(task):

    records = []

    for class_name in CLASSES:

        folder = ORIGINAL_DIR / task / class_name

        if not folder.exists():
            raise RuntimeError(
                f"Dataset folder not found: {folder}"
            )

        for path in folder.iterdir():

            if path.suffix.lower() not in [
                ".jpg",
                ".jpeg",
                ".png",
            ]:
                continue

            participant = get_participant_id(path.name)

            records.append({
                "path": path,
                "class_name": class_name,
                "label": CLASS_TO_ID[class_name],
                "participant": participant,
                "is_augmented": False,
            })

    if not records:
        raise RuntimeError(
            f"No images found for task: {task}"
        )

    for class_name in CLASSES:

        if not any(
            r["class_name"] == class_name
            for r in records
        ):
            raise RuntimeError(
                f"No images found for class '{class_name}' "
                f"in task '{task}'."
            )

    return records


# ============================================================
# PARTICIPANT-AWARE SPLIT
# ============================================================

def split_participants(records):

    participants_by_class = {}

    for record in records:

        class_name = record["class_name"]

        if class_name not in participants_by_class:
            participants_by_class[class_name] = set()

        participants_by_class[class_name].add(
            record["participant"]
        )

    train_participants = set()
    val_participants = set()
    test_participants = set()

    for class_name in CLASSES:

        participants = sorted(
            participants_by_class[class_name]
        )

        random.Random(SEED).shuffle(participants)

        n = len(participants)

        n_train = round(n * 0.70)
        n_val = round(n * 0.15)

        train_participants.update(
            (class_name, p)
            for p in participants[:n_train]
        )

        val_participants.update(
            (class_name, p)
            for p in participants[
                n_train:n_train + n_val
            ]
        )

        test_participants.update(
            (class_name, p)
            for p in participants[
                n_train + n_val:
            ]
        )

    return (
        train_participants,
        val_participants,
        test_participants,
    )


# ============================================================
# BUILD DATASETS
# ============================================================

def build_datasets(task):

    original_records = get_original_images(task)

    (
        train_participants,
        val_participants,
        test_participants,
    ) = split_participants(original_records)

    train_records = []
    val_records = []
    test_records = []

    # --------------------------------------------------------
    # ORIGINAL IMAGES
    # --------------------------------------------------------

    for record in original_records:

        key = (
            record["class_name"],
            record["participant"],
        )

        if key in train_participants:
            train_records.append(record)

        elif key in val_participants:
            val_records.append(record)

        elif key in test_participants:
            test_records.append(record)

    # --------------------------------------------------------
    # AUGMENTED IMAGES
    # ONLY FOR TRAINING PARTICIPANTS
    # --------------------------------------------------------

    if task == "circle" and AUGMENTED_DIR.exists():

        for class_name in CLASSES:

            folder = AUGMENTED_DIR / class_name

            if not folder.exists():
                continue

            for path in folder.iterdir():

                if path.suffix.lower() not in [
                    ".jpg",
                    ".jpeg",
                    ".png",
                ]:
                    continue

                participant = get_participant_id(
                    path.name
                )

                key = (
                    class_name,
                    participant,
                )

                if key not in train_participants:
                    continue

                # Original images are already included.
                if "_original" in path.stem.lower():
                    continue

                train_records.append({
                    "path": path,
                    "class_name": class_name,
                    "label": CLASS_TO_ID[class_name],
                    "participant": participant,
                    "is_augmented": True,
                })

    if not train_records or not val_records or not test_records:
        raise RuntimeError(
            "One of the dataset splits is empty. "
            "Check the participant IDs and dataset folders."
        )

    return (
        train_records,
        val_records,
        test_records,
        train_participants,
        val_participants,
        test_participants,
    )


# ============================================================
# DATASET CLASS
# ============================================================

class DrawingDataset(Dataset):

    def __init__(self, records, transform=None):

        self.records = records
        self.transform = transform

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        with Image.open(record["path"]) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = record["label"]

        return image, label


# ============================================================
# MODEL INPUT SIZE
# ============================================================

def get_image_size(model_name):
    return 224


# ============================================================
# TRANSFORMS
# ============================================================

def create_transforms(image_size):

    train_transform = transforms.Compose([

        transforms.Resize(
            (image_size, image_size)
        ),

        transforms.RandomRotation(5),

        transforms.RandomAffine(
            degrees=0,
            translate=(0.03, 0.03),
            scale=(0.97, 1.03),
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([

        transforms.Resize(
            (image_size, image_size)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, eval_transform


# ============================================================
# MODEL CREATION
# ============================================================

def create_model(model_name):

    model_name = model_name.lower()

    print(
        f"\nLoading pretrained architecture: {model_name}"
    )

    # --------------------------------------------------------
    # 1. RESNET18
    # --------------------------------------------------------

    if model_name == "resnet18":

        model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            2
        )

    # --------------------------------------------------------
    # 2. VGG16
    # --------------------------------------------------------

    elif model_name == "vgg16":

        model = models.vgg16(
            weights=models.VGG16_Weights.DEFAULT
        )

        model.classifier[6] = nn.Linear(
            model.classifier[6].in_features,
            2
        )

    # --------------------------------------------------------
    # 3. VGG19
    # --------------------------------------------------------

    elif model_name == "vgg19":

        model = models.vgg19(
            weights=models.VGG19_Weights.DEFAULT
        )

        model.classifier[6] = nn.Linear(
            model.classifier[6].in_features,
            2
        )

    # --------------------------------------------------------
    # 4. RESNET50
    # --------------------------------------------------------

    elif model_name == "resnet50":

        model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )

        model.fc = nn.Linear(
            model.fc.in_features,
            2
        )

    # --------------------------------------------------------
    # 5. MOBILENETV2
    # --------------------------------------------------------

    elif model_name == "mobilenet_v2":

        model = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            2
        )

    # --------------------------------------------------------
    # 6. INCEPTIONRESNETV2
    # --------------------------------------------------------

    elif model_name == "inception_resnet_v2":

        import timm

        model = timm.create_model(
            "inception_resnet_v2",
            pretrained=True,
            num_classes=2,
        )

    # --------------------------------------------------------
    # 7. EFFICIENTNETV2-S
    # --------------------------------------------------------

    elif model_name == "efficientnet_v2_s":

        model = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.DEFAULT
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            2
        )

    # --------------------------------------------------------
    # 8. CONVNEXT-TINY
    # --------------------------------------------------------

    elif model_name == "convnext_tiny":

        model = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.DEFAULT
        )

        model.classifier[2] = nn.Linear(
            model.classifier[2].in_features,
            2
        )

    else:

        raise ValueError(
            f"Unsupported architecture: {model_name}"
        )

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, loader, device):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    total_loss = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            total_loss += (
                loss.item() * images.size(0)
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            y_true.extend(
                labels.cpu().numpy()
            )

            y_pred.extend(
                predictions.cpu().numpy()
            )

            y_prob.extend(
                probabilities.cpu().numpy()
            )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    try:

        roc_auc = roc_auc_score(
            y_true,
            y_prob
        )

    except ValueError:

        roc_auc = None

    avg_loss = total_loss / len(y_true)

    return {
        "loss": float(avg_loss),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "roc_auc": (
            float(roc_auc)
            if roc_auc is not None
            else None
        ),
        "n_test": len(y_true),
    }


# ============================================================
# TRAIN
# ============================================================

def train(task, model_name, epochs):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print(f"DRAWING TASK: {task.upper()}")
    print(f"ARCHITECTURE: {model_name.upper()}")
    print("=" * 60)

    image_size = get_image_size(model_name)

    print(
        f"Input image size: {image_size} x {image_size}"
    )

    # --------------------------------------------------------
    # BUILD DATASETS
    # --------------------------------------------------------

    (
        train_records,
        val_records,
        test_records,
        train_participants,
        val_participants,
        test_participants,
    ) = build_datasets(task)

    print("\nPARTICIPANT SPLIT")

    print(
        f"Train participants: {len(train_participants)}"
    )

    print(
        f"Validation participants: {len(val_participants)}"
    )

    print(
        f"Test participants: {len(test_participants)}"
    )

    print("\nIMAGE COUNTS")

    print(
        f"Train images: {len(train_records)}"
    )

    print(
        f"Validation images: {len(val_records)}"
    )

    print(
        f"Test images: {len(test_records)}"
    )

    augmented_count = sum(
        1
        for record in train_records
        if record["is_augmented"]
    )

    print(
        f"Augmented training images: {augmented_count}"
    )

    # --------------------------------------------------------
    # TRANSFORMS
    # --------------------------------------------------------

    train_transform, eval_transform = create_transforms(
        image_size
    )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = DrawingDataset(
        train_records,
        train_transform
    )

    val_dataset = DrawingDataset(
        val_records,
        eval_transform
    )

    test_dataset = DrawingDataset(
        test_records,
        eval_transform
    )

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"\nDevice: {device}")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    try:

        model = create_model(model_name)

    except Exception as error:

        raise RuntimeError(
            f"Could not load {model_name} with pretrained weights. "
            "Check internet access and available memory, then retry. "
            "The experiment was stopped to avoid an unfair "
            "comparison using random initialization."
        ) from error

    model = model.to(device)

    # --------------------------------------------------------
    # CLASS WEIGHTS
    # --------------------------------------------------------

    class_counts = np.bincount(
        [
            record["label"]
            for record in train_records
        ],
        minlength=2
    )

    if np.any(class_counts == 0):

        raise RuntimeError(
            "A class has no training images. "
            "Cannot calculate class weights."
        )

    weights = len(train_records) / (
        2 * class_counts
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    best_val_loss = float("inf")

    best_state = None

    patience_counter = 0

    history = []

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    for epoch in range(1, epochs + 1):

        model.train()

        running_loss = 0

        correct = 0

        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        train_loss = running_loss / total

        train_accuracy = correct / total

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_metrics = evaluate(
            model,
            val_loader,
            device
        )

        val_loss = val_metrics["loss"]

        val_accuracy = val_metrics["accuracy"]

        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss {train_loss:.4f} | "
            f"val_loss {val_loss:.4f} | "
            f"train_acc {train_accuracy:.4f} | "
            f"val_acc {val_accuracy:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
        })

        # ----------------------------------------------------
        # SAVE BEST VALIDATION MODEL IN MEMORY
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    # --------------------------------------------------------
    # RESTORE BEST MODEL
    # --------------------------------------------------------

    if best_state is None:

        raise RuntimeError(
            "Training did not produce a valid best model."
        )

    model.load_state_dict(best_state)

    # --------------------------------------------------------
    # FINAL TEST
    # --------------------------------------------------------

    test_metrics = evaluate(
        model,
        test_loader,
        device
    )

    print("\n")
    print("=" * 60)
    print("FINAL TEST METRICS")
    print("=" * 60)

    print(
        json.dumps(
            test_metrics,
            indent=2
        )
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"drawing_{task}_{model_name}.pt"
    )

    checkpoint = {
        "state_dict": model.state_dict(),
        "architecture": model_name,
        "classes": CLASSES,
        "task": task,
        "image_size": image_size,
        "seed": SEED,
        "normalization": {
            "mean": [
                0.485,
                0.456,
                0.406
            ],
            "std": [
                0.229,
                0.224,
                0.225
            ],
        },
    }

    torch.save(
        checkpoint,
        model_path
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    metrics = {
        **test_metrics,
        "task": task,
        "architecture": model_name,
        "image_size": image_size,
        "seed": SEED,
        "epochs_completed": len(history),
        "train_images": len(train_records),
        "val_images": len(val_records),
        "test_images": len(test_records),
        "train_participants": len(train_participants),
        "val_participants": len(val_participants),
        "test_participants": len(test_participants),
        "augmented_train_images": augmented_count,
    }

    metrics_path = (
        MODEL_DIR
        / f"drawing_{task}_{model_name}_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # SAVE TRAINING CURVES
    # --------------------------------------------------------

    curves_path = (
        MODEL_DIR
        / f"drawing_{task}_{model_name}_curves.json"
    )

    with open(
        curves_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=2
        )

    print("\n" + "=" * 60)
    print("EXPERIMENT SAVED")
    print("=" * 60)

    print(f"Model: {model_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Curves: {curves_path}")

    print("\nExperiment completed successfully.")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="NeuroSense drawing architecture comparison"
    )

    parser.add_argument(
        "--task",
        choices=[
            "spiral",
            "circle",
            "meander"
        ],
        required=True
    )

    parser.add_argument(
        "--model",
        choices=[
            "resnet18",
            "vgg16",
            "vgg19",
            "resnet50",
            "mobilenet_v2",
            "inception_resnet_v2",
            "efficientnet_v2_s",
            "convnext_tiny"
        ],
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    args = parser.parse_args()

    train(
        args.task,
        args.model,
        args.epochs
    )
