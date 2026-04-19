"""
Clasificator de Fructe folosind PyTorch - VERSIUNE FINALĂ MODIFICATĂ
===================================================================
Acest script implementează un clasificator de imagini cu:
- Suport pentru dataset de fructe (5 sau 9 clase)
- Suport pentru dataset custom
- Random Pixel Removal pentru occludere artificială
- Vizualizări before/after transform
- Analiza predicțiilor
- Saliency Maps și SHAP pentru XAI
- Learning Rate Scheduler și Early Stopping
- Urmărire experimente prin MLflow
"""

# ============================================================================
# IMPORTURI
# ============================================================================
import os
import time
import random
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
import mlflow
import mlflow.pytorch
from tqdm import tqdm
import matplotlib.pyplot as plt


# ============================================================================
# UTILITARE
# ============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# CONFIG
# ============================================================================
class Config:
    # Moduri dataset: "fruits" sau "custom"
    DATASET_MODE = "fruits"

    # Directoare
    DATA_DIR = "fruit_images"
    CUSTOM_DATA_DIR = "custom_dataset"
    LOG_DIR = "runs/fruit_classifier"
    MLFLOW_EXPERIMENT_NAME = "Fruit_Classification"
    VIZ_DIR = "visualizations"

    # Alege una dintre variante:
    # 1) Toate cele 9 clase
    SELECTED_CLASSES = [
        "apple fruit",
        "banana fruit",
        "cherry fruit",
        "chickoo fruit",
        "grapes fruit",
        "kiwi fruit",
        "mango fruit",
        "orange fruit",
        "strawberry fruit"
    ]

    # 2) Dacă vrei automat toate clasele din folder, folosește:
    # SELECTED_CLASSES = None

    IMG_SIZE = 224
    BATCH_SIZE = 16

    EPOCHS = 10
    LEARNING_RATE = 0.001
    TRAIN_SPLIT = 0.8

    # Data augmentation / robustness
    USE_RANDOM_PIXEL_REMOVAL = True
    OCCLUSION_PROB = 0.1
    USE_EXTRA_AUGMENTATION = True

    # Training
    EARLY_STOPPING_PATIENCE = 5
    EARLY_STOPPING_MIN_DELTA = 0.001
    WEIGHT_DECAY = 1e-4
    DROPOUT_RATE = 0.5

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def print_config(cls):
        print("=" * 60)
        print("CONFIGURAȚIE")
        print("=" * 60)
        print(f"Dataset mode: {cls.DATASET_MODE}")
        print(f"Fruit data dir: {cls.DATA_DIR}")
        print(f"Custom data dir: {cls.CUSTOM_DATA_DIR}")
        print(f"Device: {cls.DEVICE}")
        print(f"Dimensiune imagine: {cls.IMG_SIZE}x{cls.IMG_SIZE}")
        print(f"Batch size: {cls.BATCH_SIZE}")
        print(f"Epoci: {cls.EPOCHS}")
        print(f"Learning rate: {cls.LEARNING_RATE}")
        print(f"Weight decay: {cls.WEIGHT_DECAY}")
        print(f"Dropout rate: {cls.DROPOUT_RATE}")
        print(f"Early Stopping Patience: {cls.EARLY_STOPPING_PATIENCE}")
        print(f"Split antrenare/validare: {cls.TRAIN_SPLIT}/{1 - cls.TRAIN_SPLIT}")
        print(f"Use RandomPixelRemoval: {cls.USE_RANDOM_PIXEL_REMOVAL}")
        print(f"Occlusion prob: {cls.OCCLUSION_PROB}")
        print(f"Use extra augmentation: {cls.USE_EXTRA_AUGMENTATION}")

        if cls.DATASET_MODE == "fruits":
            if cls.SELECTED_CLASSES:
                print(f"Clase selectate: {len(cls.SELECTED_CLASSES)}")
                print(f"  {cls.SELECTED_CLASSES}")
            else:
                print("Clase: TOATE clasele disponibile din fruit_images/")
        else:
            print("Clase: TOATE clasele din custom_dataset/")

        print("=" * 60)


# ============================================================================
# TRANSFORMĂRI
# ============================================================================
class RandomPixelRemoval:
    def __init__(self, probability=0.1):
        self.probability = probability

    def __call__(self, tensor):
        mask = torch.rand_like(tensor) > self.probability
        return tensor * mask

    def __repr__(self):
        return f"{self.__class__.__name__}(probability={self.probability})"


def get_transforms(phase="train"):
    if phase == "train":
        transform_list = [
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=30),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
        ]

        if Config.USE_EXTRA_AUGMENTATION:
            transform_list.extend([
                transforms.RandomGrayscale(p=0.1),
                transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            ])

        transform_list.append(transforms.ToTensor())

        if Config.USE_RANDOM_PIXEL_REMOVAL:
            transform_list.append(RandomPixelRemoval(probability=Config.OCCLUSION_PROB))

        transform_list.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        )

        return transforms.Compose(transform_list)

    return transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# ============================================================================
# DATASET FILTRAT
# ============================================================================
class FilteredDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, selected_classes, original_classes):
        self.base_dataset = base_dataset
        self.selected_classes = selected_classes
        self.original_classes = original_classes

        self.class_to_idx = {
            cls_name: idx for idx, cls_name in enumerate(selected_classes)
        }

        self.samples = []
        for path, original_label in base_dataset.samples:
            class_name = original_classes[original_label]
            if class_name in selected_classes:
                new_label = self.class_to_idx[class_name]
                self.samples.append((path, new_label))

        self.transform = base_dataset.transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        sample = Image.open(path).convert("RGB")
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target


def load_data():
    print("\n[DATA] Încărcare date...")

    data_dir = Config.DATA_DIR if Config.DATASET_MODE == "fruits" else Config.CUSTOM_DATA_DIR

    full_dataset = ImageFolder(
        root=data_dir,
        transform=get_transforms("train")
    )

    if Config.DATASET_MODE == "fruits" and Config.SELECTED_CLASSES:
        full_dataset = FilteredDataset(
            full_dataset,
            Config.SELECTED_CLASSES,
            full_dataset.classes
        )
        class_names = Config.SELECTED_CLASSES
        num_classes = len(class_names)
        print(f"[DATA] Folosind {num_classes} clase selectate")
    else:
        class_names = full_dataset.classes
        num_classes = len(class_names)
        print(f"[DATA] Folosind toate cele {num_classes} clase")

    print(f"[DATA] Director: {data_dir}")
    print(f"[DATA] Total imagini: {len(full_dataset)}")
    print(f"[DATA] Clase: {class_names}")

    train_size = int(Config.TRAIN_SPLIT * len(full_dataset))
    val_size = len(full_dataset) - train_size

    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=42)
    indices = list(range(len(full_dataset)))
    targets = [full_dataset.samples[i][1] for i in indices]
    train_indices, val_indices = next(sss.split(indices, targets))

    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)

    val_dataset_full = ImageFolder(
        root=data_dir,
        transform=get_transforms("val")
    )

    if Config.DATASET_MODE == "fruits" and Config.SELECTED_CLASSES:
        val_dataset_full = FilteredDataset(
            val_dataset_full,
            Config.SELECTED_CLASSES,
            val_dataset_full.classes
        )

    val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)

    print(f"[DATA] Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, num_classes, class_names


# ============================================================================
# VIZUALIZĂRI
# ============================================================================
def visualize_transforms(num_images=6, save_path=None):
    print("\n[VIZ] Generare vizualizare transformări...")
    os.makedirs(Config.VIZ_DIR, exist_ok=True)

    base_dir = Config.DATA_DIR if Config.DATASET_MODE == "fruits" else Config.CUSTOM_DATA_DIR

    if Config.DATASET_MODE == "fruits" and Config.SELECTED_CLASSES:
        class_folders = Config.SELECTED_CLASSES
    else:
        class_folders = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

    sample_images = []

    for class_name in class_folders[:3]:
        class_path = os.path.join(base_dir, class_name)
        if os.path.isdir(class_path):
            images = os.listdir(class_path)[:2]
            for img_name in images:
                sample_images.append(os.path.join(class_path, img_name))
        if len(sample_images) >= num_images:
            break

    sample_images = sample_images[:num_images]

    transform_train = get_transforms("train")
    transform_val = get_transforms("val")

    fig, axes = plt.subplots(num_images, 3, figsize=(12, 4 * num_images))
    if num_images == 1:
        axes = axes.reshape(1, -1)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    for idx, img_path in enumerate(sample_images):
        img_original = Image.open(img_path).convert("RGB")
        img_train = transform_train(img_original)
        img_val = transform_val(img_original)

        img_train_vis = torch.clamp(img_train * std + mean, 0, 1)
        img_val_vis = torch.clamp(img_val * std + mean, 0, 1)

        axes[idx, 0].imshow(img_original)
        axes[idx, 0].set_title("Original")
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(img_train_vis.permute(1, 2, 0).numpy())
        axes[idx, 1].set_title("Train Transform")
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(img_val_vis.permute(1, 2, 0).numpy())
        axes[idx, 2].set_title("Val Transform")
        axes[idx, 2].axis("off")

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(Config.VIZ_DIR, "transforms_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[VIZ] Salvat în: {save_path}")
    plt.close()


def visualize_random_pixel_removal(num_images=5):
    print("\n[VIZ] Vizualizare Random Pixel Removal...")
    os.makedirs(Config.VIZ_DIR, exist_ok=True)

    base_dir = Config.DATA_DIR if Config.DATASET_MODE == "fruits" else Config.CUSTOM_DATA_DIR

    if Config.DATASET_MODE == "fruits" and Config.SELECTED_CLASSES:
        class_folders = Config.SELECTED_CLASSES
    else:
        class_folders = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

    sample_paths = []

    for class_name in class_folders:
        class_path = os.path.join(base_dir, class_name)
        if os.path.isdir(class_path):
            for img_name in os.listdir(class_path)[:2]:
                sample_paths.append(os.path.join(class_path, img_name))
        if len(sample_paths) >= num_images:
            break

    sample_paths = sample_paths[:num_images]

    base_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor()
    ])

    occlusion_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        RandomPixelRemoval(probability=Config.OCCLUSION_PROB)
    ])

    fig, axes = plt.subplots(num_images, 2, figsize=(8, 4 * num_images))
    if num_images == 1:
        axes = axes.reshape(1, -1)

    for i, img_path in enumerate(sample_paths):
        img = Image.open(img_path).convert("RGB")

        original = base_transform(img)
        occluded = occlusion_transform(img)

        axes[i, 0].imshow(original.permute(1, 2, 0).numpy())
        axes[i, 0].set_title("Original")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(occluded.permute(1, 2, 0).numpy())
        axes[i, 1].set_title(f"RandomPixelRemoval p={Config.OCCLUSION_PROB}")
        axes[i, 1].axis("off")

    plt.tight_layout()
    save_path = os.path.join(Config.VIZ_DIR, "random_pixel_removal_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[VIZ] Salvat în: {save_path}")
    plt.close()


def analyze_predictions(model, val_loader, class_names, device, num_samples=5):
    print("\n[VIZ] Analiză predicții...")
    model.eval()
    predictions_data = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidences, predicted = torch.max(probabilities, 1)

            top2_probs, top2_indices = torch.topk(probabilities, 2, dim=1)
            prob_diff = top2_probs[:, 0] - top2_probs[:, 1]

            for i in range(len(images)):
                predictions_data.append({
                    "image": images[i].cpu(),
                    "true_label": labels[i].item(),
                    "pred_label": predicted[i].item(),
                    "confidence": confidences[i].item(),
                    "prob_diff": prob_diff[i].item(),
                    "correct": predicted[i] == labels[i],
                    "top2_probs": top2_probs[i].cpu().numpy(),
                    "top2_indices": top2_indices[i].cpu().numpy()
                })

    correct_preds = [p for p in predictions_data if p["correct"]]
    wrong_preds = [p for p in predictions_data if not p["correct"]]

    top_correct = sorted(correct_preds, key=lambda x: x["confidence"], reverse=True)[:num_samples]
    top_wrong = sorted(wrong_preds, key=lambda x: x["confidence"], reverse=True)[:num_samples]
    top_borderline = sorted(predictions_data, key=lambda x: x["prob_diff"])[:num_samples]

    fig, axes = plt.subplots(3, num_samples, figsize=(3 * num_samples, 9))
    categories = [
        ("Corecte (Top Încredere)", top_correct),
        ("Greșite (Top Încredere)", top_wrong),
        ("Borderline (Incerte)", top_borderline)
    ]

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    for row, (title, preds) in enumerate(categories):
        for col in range(num_samples):
            axes[row, col].axis("off")

        for col, pred in enumerate(preds):
            img = torch.clamp(pred["image"] * std + mean, 0, 1).permute(1, 2, 0).numpy()
            axes[row, col].imshow(img)

            true_name = class_names[pred["true_label"]]
            pred_name = class_names[pred["pred_label"]]
            conf = pred["confidence"] * 100

            if row == 2:
                second_class = class_names[pred["top2_indices"][1]]
                second_prob = pred["top2_probs"][1] * 100
                axes[row, col].set_title(
                    f"Adevărat: {true_name}\nPred: {pred_name} ({conf:.1f}%)\n#2: {second_class} ({second_prob:.1f}%)",
                    fontsize=9
                )
            else:
                color = "green" if pred["correct"] else "red"
                axes[row, col].set_title(
                    f"Adevărat: {true_name}\nPred: {pred_name}\nÎncredere: {conf:.1f}%",
                    fontsize=9,
                    color=color
                )
            axes[row, col].axis("off")

        axes[row, 0].set_ylabel(title, fontsize=11, fontweight="bold", rotation=90, labelpad=20)

    plt.suptitle("Analiza Predicțiilor", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(Config.VIZ_DIR, "predictions_analysis.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[VIZ] Salvat în: {save_path}")
    plt.close()
    return top_correct, top_wrong, top_borderline


def generate_saliency_map(model, image, target_class, device):
    model.eval()
    image = image.clone().unsqueeze(0).to(device)
    image.requires_grad = True

    output = model(image)
    score = output[0, target_class]

    model.zero_grad()
    score.backward()

    saliency = image.grad.data.abs().squeeze(0).max(0)[0]
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)

    return image.detach().squeeze(0), saliency


def visualize_saliency_maps(model, val_loader, class_names, device, num_samples=5):
    print("\n[XAI] Generare Saliency Maps...")
    model.eval()
    samples = []

    with torch.no_grad():
        for images, labels in val_loader:
            for i in range(min(len(images), num_samples - len(samples))):
                samples.append((images[i], labels[i]))
            if len(samples) >= num_samples:
                break

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    for idx, (image, label) in enumerate(samples):
        with torch.no_grad():
            output = model(image.unsqueeze(0).to(device))
            pred_label = output.argmax(1).item()

        _, saliency = generate_saliency_map(model, image, pred_label, device)
        img_vis = torch.clamp(image * std + mean, 0, 1).permute(1, 2, 0).numpy()

        axes[idx, 0].imshow(img_vis)
        axes[idx, 0].set_title(f"Original\n{class_names[label]}")
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(saliency.cpu().numpy(), cmap="hot")
        axes[idx, 1].set_title(f"Saliency\nPred: {class_names[pred_label]}")
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(img_vis)
        axes[idx, 2].imshow(saliency.cpu().numpy(), cmap="hot", alpha=0.5)
        axes[idx, 2].set_title("Overlay")
        axes[idx, 2].axis("off")

    plt.suptitle("Saliency Maps - Ce vede modelul", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(Config.VIZ_DIR, "saliency_maps.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[XAI] Salvat în: {save_path}")
    plt.close()


def explain_with_shap(model, val_loader, class_names, device, num_samples=5):
    try:
        import shap
    except ImportError:
        print("\n[XAI] SHAP nu este instalat. Instalează cu: pip install shap")
        return

    print("\n[XAI] Generare SHAP...")
    model.eval()

    background_batches = []
    test_images = []

    with torch.no_grad():
        for images, labels in val_loader:
            if sum(batch.size(0) for batch in background_batches) < 10:
                remaining_bg = 10 - sum(batch.size(0) for batch in background_batches)
                background_batches.append(images[:remaining_bg])

            if len(test_images) < num_samples:
                remaining_test = num_samples - len(test_images)
                test_images.extend([(img, lbl) for img, lbl in zip(images[:remaining_test], labels[:remaining_test])])

            if sum(batch.size(0) for batch in background_batches) >= 10 and len(test_images) >= num_samples:
                break

    background = torch.cat(background_batches, dim=0).to(device)
    test_imgs = torch.stack([img for img, _ in test_images]).to(device)
    test_labels = [lbl.item() for _, lbl in test_images]

    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(test_imgs)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    test_imgs_denorm = torch.clamp(test_imgs * std + mean, 0, 1)

    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 5 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx in range(num_samples):
        img = test_imgs_denorm[idx].permute(1, 2, 0).cpu().numpy()
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title(f"Original\n{class_names[test_labels[idx]]}")
        axes[idx, 0].axis("off")

        shap_img = np.abs(shap_values[test_labels[idx]][idx]).sum(axis=0)
        shap_img = (shap_img - shap_img.min()) / (shap_img.max() - shap_img.min() + 1e-8)

        axes[idx, 1].imshow(img)
        axes[idx, 1].imshow(shap_img, cmap="RdBu_r", alpha=0.6)
        axes[idx, 1].set_title("SHAP")
        axes[idx, 1].axis("off")

    plt.suptitle("SHAP Explanations - Contribuția pixelilor", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(Config.VIZ_DIR, "shap_explanations.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[XAI] Salvat în: {save_path}")
    plt.close()


# ============================================================================
# MODELE
# ============================================================================
class MLPClassifier(nn.Module):
    def __init__(self, num_classes, input_size=3 * 224 * 224, dropout_rate=0.5):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)


class CNNClassifier(nn.Module):
    def __init__(self, num_classes, dropout_rate=0.5):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 14 * 14, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class ResNeXtClassifier(nn.Module):
    def __init__(self, num_classes, pretrained=True, freeze_backbone=True):
        super().__init__()

        weights = models.ResNeXt50_32X4D_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnext50_32x4d(weights=weights)

        num_features = self.backbone.fc.in_features

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True


# ============================================================================
# TRAIN / VALIDATE
# ============================================================================
def train_epoch(model, train_loader, criterion, optimizer, device, epoch, writer=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f"Epoca {epoch+1} [Antrenare]", total=len(train_loader), ncols=100)

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{100.0 * correct / total:.2f}%"})

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100.0 * correct / total

    if writer:
        writer.add_scalars("Loss", {"train": epoch_loss}, epoch)
        writer.add_scalars("Accuracy", {"train": epoch_acc}, epoch)

    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device, epoch, writer=None):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(val_loader, desc=f"Epoca {epoch+1} [Validare]", total=len(val_loader), ncols=100)

    with torch.no_grad():
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{100.0 * correct / total:.2f}%"})

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100.0 * correct / total

    if writer:
        writer.add_scalars("Loss", {"val": epoch_loss}, epoch)
        writer.add_scalars("Accuracy", {"val": epoch_acc}, epoch)

    return epoch_loss, epoch_acc


def train_model(model, model_name, train_loader, val_loader, num_classes, device, run_timestamp, run_name=None):
    print(f"\n{'='*60}")
    print(f"ANTRENARE: {model_name}")
    if run_name:
        print(f"RUN NAME: {run_name}")
    print(f"{'='*60}")

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Total parametri: {total_params:,}")
    print(f"[INFO] Parametri antrenabili: {trainable_params:,}")

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_without_improvement = 0

    log_dir = os.path.join(Config.LOG_DIR, f"{model_name}_{run_timestamp}")
    writer = SummaryWriter(log_dir)

    dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE).to(device)
    try:
        writer.add_graph(model, dummy_input)
    except Exception as e:
        print(f"[WARN] Nu s-a putut adăuga graful în TensorBoard: {e}")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)
    print(f"[MLflow] Tracking URI: {mlflow.get_tracking_uri()}")

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    checkpoint_path = f"best_{model_name}_{run_timestamp}.pth"

    if run_name is None:
        run_name = model_name

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "model_name": model_name,
            "run_name": run_name,
            "dataset_mode": Config.DATASET_MODE,
            "num_classes": num_classes,
            "batch_size": Config.BATCH_SIZE,
            "learning_rate": Config.LEARNING_RATE,
            "weight_decay": Config.WEIGHT_DECAY,
            "dropout_rate": Config.DROPOUT_RATE,
            "epochs": Config.EPOCHS,
            "early_stopping_patience": Config.EARLY_STOPPING_PATIENCE,
            "early_stopping_min_delta": Config.EARLY_STOPPING_MIN_DELTA,
            "occlusion_prob": Config.OCCLUSION_PROB,
            "use_random_pixel_removal": Config.USE_RANDOM_PIXEL_REMOVAL,
            "use_extra_augmentation": Config.USE_EXTRA_AUGMENTATION,
            "image_size": Config.IMG_SIZE,
            "train_split_ratio": Config.TRAIN_SPLIT,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
            "lr_scheduler": "ReduceLROnPlateau",
            "lr_scheduler_factor": 0.5,
            "lr_scheduler_patience": 3,
            "run_timestamp": run_timestamp
        })

        print(f"[MLflow] Run ID: {run.info.run_id}")

        for epoch in range(Config.EPOCHS):
            print(f"\n[EPOCA {epoch+1}/{Config.EPOCHS}]")
            print("-" * 60)

            start_time = time.time()

            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device, epoch, writer
            )

            val_loss, val_acc = validate(
                model, val_loader, criterion, device, epoch, writer
            )

            epoch_time = time.time() - start_time

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(f"\n[REZULTATE EPOCA {epoch+1}]")
            print(f"  Timp: {epoch_time:.2f}s")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch_time": epoch_time,
                "learning_rate": optimizer.param_groups[0]["lr"]
            }, step=epoch)

            prev_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_loss)
            new_lr = optimizer.param_groups[0]["lr"]

            if new_lr != prev_lr:
                print(f"  >> LR schimbat: {prev_lr:.6f} -> {new_lr:.6f}")
                mlflow.log_metric("learning_rate_change", new_lr, step=epoch)

            if val_loss < best_val_loss - Config.EARLY_STOPPING_MIN_DELTA:
                best_val_loss = val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                print(f"  >> Early stopping: {epochs_without_improvement}/{Config.EARLY_STOPPING_PATIENCE}")

                if epochs_without_improvement >= Config.EARLY_STOPPING_PATIENCE:
                    print(f"\n{'='*60}")
                    print(f"[INFO] Early stopping activat la epoca {epoch+1}")
                    print(f"{'='*60}")
                    break

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "run_timestamp": run_timestamp,
                    "model_name": model_name,
                    "run_name": run_name
                }, checkpoint_path)
                print(f"  >> Model salvat! (Val Acc: {val_acc:.2f}%)")

            # Dezghețare backbone ResNeXt la jumătatea antrenării
            if model_name == "ResNeXt" and epoch == (Config.EPOCHS // 2):
                print("[INFO] Dezghețare backbone pentru fine-tuning...")
                if hasattr(model, "unfreeze_backbone"):
                    model.unfreeze_backbone()
                    new_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    print(f"[INFO] Parametri antrenabili acum: {new_trainable:,}")
                    mlflow.log_param("trainable_params_after_unfreeze", new_trainable)

                optimizer = optim.Adam(
                    model.parameters(),
                    lr=Config.LEARNING_RATE / 10,
                    weight_decay=Config.WEIGHT_DECAY
                )
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", factor=0.5, patience=3
                )

                print(f"[INFO] Learning rate nou: {Config.LEARNING_RATE / 10}")
                mlflow.log_metric("fine_tuning_lr", Config.LEARNING_RATE / 10, step=epoch)

        mlflow.log_metric("best_val_acc", best_val_acc)
        mlflow.log_metric("best_val_loss", best_val_loss)
        mlflow.log_metric("final_train_acc", history["train_acc"][-1])
        mlflow.log_metric("final_train_loss", history["train_loss"][-1])
        mlflow.log_metric("total_epochs_trained", len(history["train_acc"]))

        if os.path.exists(checkpoint_path):
            mlflow.log_artifact(checkpoint_path)

        mlflow.pytorch.log_model(model, "model")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history["train_loss"], label="Train Loss", marker="o")
        axes[0].plot(history["val_loss"], label="Val Loss", marker="s")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training & Validation Loss")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(history["train_acc"], label="Train Acc", marker="o")
        axes[1].plot(history["val_acc"], label="Val Acc", marker="s")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].set_title("Training & Validation Accuracy")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        os.makedirs(Config.VIZ_DIR, exist_ok=True)
        viz_path = os.path.join(Config.VIZ_DIR, f"training_curves_{model_name}_{run_timestamp}.png")
        plt.savefig(viz_path, dpi=150, bbox_inches="tight")
        mlflow.log_artifact(viz_path)
        plt.close()

        print(f"\n{'='*60}")
        print(f"ANTRENARE FINALIZATĂ: {model_name}")
        print(f"Cea mai bună acuratețe: {best_val_acc:.2f}%")
        print(f"Model salvat: {checkpoint_path}")
        print(f"MLflow Run ID: {run.info.run_id}")
        print(f"{'='*60}")

    writer.close()
    return history, model


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 70)
    print("CLASIFICATOR DE IMAGINI CU PYTORCH")
    print("=" * 70)
    print("\nCaracteristici:")
    print("  - Suport fruits/custom dataset")
    print("  - 5 sau 9 clase de fructe")
    print("  - Data Augmentation")
    print("  - Random Pixel Removal pentru ocluzie")
    print("  - Learning Rate Scheduler și Early Stopping")
    print("  - Urmărire experimente cu MLflow")
    print("  - Explainable AI: Saliency Maps și SHAP")
    print("=" * 70)

    set_seed(42)
    Config.print_config()

    os.makedirs(Config.LOG_DIR, exist_ok=True)
    os.makedirs(Config.VIZ_DIR, exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="debug_test_run"):
        mlflow.log_param("project", "Fruit_or_Custom_Classification")
        mlflow.log_metric("debug_metric", 1.0)

    print("[MLflow] Debug test run logged.")

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n[INFO] Timestamp rulare: {run_timestamp}")
    print("[INFO] Toate modelele vor fi salvate cu acest timestamp\n")

    train_loader, val_loader, num_classes, class_names = load_data()

    print("\n[VIZ] Generare vizualizări...")
    visualize_transforms(num_images=6)

    if Config.USE_RANDOM_PIXEL_REMOVAL:
        visualize_random_pixel_removal(num_images=5)

    models_dict = {
        "MLP": MLPClassifier(num_classes=num_classes, dropout_rate=Config.DROPOUT_RATE),
        "CNN": CNNClassifier(num_classes=num_classes, dropout_rate=Config.DROPOUT_RATE),
        "ResNeXt": ResNeXtClassifier(num_classes=num_classes, pretrained=True, freeze_backbone=True)
    }

    results = {}
    trained_models = {}

    for model_name, model in models_dict.items():
        print(f"\n{'#'*70}")
        print(f"# PROCESARE MODEL: {model_name}")
        print(f"{'#'*70}")

        run_name = f"{model_name}_{Config.DATASET_MODE}"

        history, trained_model = train_model(
            model=model,
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            device=Config.DEVICE,
            run_timestamp=run_timestamp,
            run_name=run_name
        )

        results[model_name] = {"history": history}
        trained_models[model_name] = trained_model

        print(f"\n[MLflow] Experiment '{model_name}' salvat cu run_name: '{run_name}'")

    print("\n" + "=" * 70)
    print("GENERARE VIZUALIZĂRI XAI")
    print("=" * 70)

    best_model_name = "ResNeXt" if "ResNeXt" in trained_models else list(trained_models.keys())[-1]
    best_model = trained_models[best_model_name]

    print(f"\n[INFO] Folosind modelul {best_model_name} pentru XAI")

    print("\n[1/3] Analiza predicțiilor...")
    analyze_predictions(best_model, val_loader, class_names, Config.DEVICE)

    print("\n[2/3] Generare Saliency Maps...")
    visualize_saliency_maps(best_model, val_loader, class_names, Config.DEVICE)

    print("\n[3/3] Generare SHAP...")
    explain_with_shap(best_model, val_loader, class_names, Config.DEVICE)

    print("\n" + "=" * 70)
    print("REZULTATE FINALE")
    print("=" * 70)

    for model_name, result in results.items():
        best_val_acc = max(result["history"]["val_acc"])
        checkpoint_file = f"best_{model_name}_{run_timestamp}.pth"
        print(f"{model_name:10s}: {best_val_acc:.2f}% | {checkpoint_file}")

    print("=" * 70)
    print(f"\n[INFO] Vizualizări salvate în: {Config.VIZ_DIR}/")
    print("[INFO] TensorBoard: tensorboard --logdir=runs/fruit_classifier")
    print("[INFO] MLflow: mlflow ui")
    print("[INFO] Compară experimente în MLflow UI: http://localhost:5000")


if __name__ == "__main__":
    main()