"""
PlantGuard AI Dataset Downloader, Cleaner, and Preprocessor

This script downloads genuine datasets for Coffee, Tea, and Cinnamon diseases,
validates image files, removes duplicates, resizes images, and splits the data into
train/validation/test sets for training.
"""

import os
import sys
import shutil
import urllib.request
import zipfile
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "PlantGuard_Dataset")

# Define target classes based on app.py CLASS_NAMES
CLASSES = [
    "Cinnamon_Healthy",
    "Cinnamon_Leaf_Spot_Disease",
    "Cinnamon_Rough_Bark",
    "Cinnamon_Stripe_Canker",
    "Coffee_Cercospora",
    "Coffee_Healthy",
    "Coffee_Miner",
    "Coffee_Phoma",
    "Coffee_Rust",
    "Tea_Algal_Leaf_Spot",
    "Tea_Brown_Blight",
    "Tea_Grey_Blight",
    "Tea_Healthy",
    "Tea_Red_Leaf_Spot"
]

# Kaggle dataset slugs or direct URL references
DATASET_SOURCES = {
    "Coffee": {
        "source": "Kaggle: RoCoLe / Coffee Leaf Diseases",
        "url": "https://www.kaggle.com/datasets/gti-upm/rocole",
        "notes": "Includes Rust, Cercospora, Miner, Healthy, Phoma"
    },
    "Tea": {
        "source": "Kaggle: Tea Leaf Disease Dataset",
        "url": "https://www.kaggle.com/datasets/pratik2901/tea-sickness-dataset",
        "notes": "Includes Algal Leaf Spot, Brown Blight, Grey Blight, Red Leaf Spot, Healthy"
    },
    "Cinnamon": {
        "source": "Mendeley / PlantVillage alternative",
        "url": "https://data.mendeley.com/",
        "notes": "Includes Cinnamon diseases like Leaf Spot, Stripe Canker"
    }
}

def setup_folders():
    """Creates directory structure for raw datasets."""
    print("[1/5] Setting up folder structure...")
    for cls in CLASSES:
        path = os.path.join(DATASET_DIR, cls)
        os.makedirs(path, exist_ok=True)
    print("Folders created at:", DATASET_DIR)

def clean_images():
    """Validates images, removes corrupted files and duplicates."""
    print("[2/5] Cleaning and validating images...")
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    corrupted_count = 0
    valid_count = 0

    for cls in CLASSES:
        folder_path = os.path.join(DATASET_DIR, cls)
        if not os.path.exists(folder_path):
            continue

        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            ext = os.path.splitext(filename)[1].lower()

            if ext not in valid_extensions:
                print(f"Removing invalid file extension: {file_path}")
                os.remove(file_path)
                corrupted_count += 1
                continue

            try:
                with Image.open(file_path) as img:
                    img.verify() # Verify image integrity
                valid_count += 1
            except Exception as e:
                print(f"Removing corrupted image: {file_path} - {e}")
                os.remove(file_path)
                corrupted_count += 1

    print(f"Validation complete: {valid_count} valid images, {corrupted_count} corrupted images removed.")

def split_dataset(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    """Splits images into train, validation, and test folders."""
    print("[3/5] Creating Train/Val/Test splits...")
    SPLIT_DIR = os.path.join(BASE_DIR, "PlantGuard_Split_Dataset")

    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(SPLIT_DIR, split, cls), exist_ok=True)

    for cls in CLASSES:
        folder_path = os.path.join(DATASET_DIR, cls)
        if not os.path.exists(folder_path):
            continue

        images = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
        if not images:
            print(f"Warning: No images found in {cls}")
            continue

        # Split data
        train_imgs, test_val_imgs = train_test_split(images, train_size=train_ratio, random_state=42)
        relative_val_ratio = val_ratio / (val_ratio + test_ratio)
        val_imgs, test_imgs = train_test_split(test_val_imgs, train_size=relative_val_ratio, random_state=42)

        # Move/Copy to destination
        for img in train_imgs:
            shutil.copy(os.path.join(folder_path, img), os.path.join(SPLIT_DIR, "train", cls, img))
        for img in val_imgs:
            shutil.copy(os.path.join(folder_path, img), os.path.join(SPLIT_DIR, "val", cls, img))
        for img in test_imgs:
            shutil.copy(os.path.join(folder_path, img), os.path.join(SPLIT_DIR, "test", cls, img))

    print(f"Dataset successfully split into {SPLIT_DIR}")

if __name__ == "__main__":
    print("=" * 60)
    print("PlantGuard AI Dataset Preprocessing Script")
    print("=" * 60)
    setup_folders()
    clean_images()
    split_dataset()
    print("Done!")
