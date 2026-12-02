import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =========================================================
# CONFIGURATION
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "PlantGuard_Dataset")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "trained_model.keras")
STATIC_DIR = os.path.join(BASE_DIR, "static")
RESULTS_DIR = os.path.join(BASE_DIR, "training_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.0001

# The folder names should match these exactly for consistent indexing
CLASS_NAMES = [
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

def check_dataset_readiness():
    """Verify that images exist in the expected directory structure."""
    if not os.path.exists(DATASET_DIR):
        print(f"ERROR: Dataset directory {DATASET_DIR} not found.")
        return False

    total_images = 0
    class_counts = {}

    # Expected structure is Plant/Disease
    # We'll walk the tree and verify against CLASS_NAMES
    found_classes = []
    for plant in os.listdir(DATASET_DIR):
        plant_path = os.path.join(DATASET_DIR, plant)
        if not os.path.isdir(plant_path): continue

        for disease in os.listdir(plant_path):
            disease_path = os.path.join(plant_path, disease)
            if not os.path.isdir(disease_path): continue

            cls_key = f"{plant}_{disease}"
            images = [f for f in os.listdir(disease_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            count = len(images)
            class_counts[cls_key] = count
            total_images += count
            found_classes.append(cls_key)

    print("\n--- Dataset Audit ---")
    for cls in CLASS_NAMES:
        count = class_counts.get(cls, 0)
        status = "OK" if count > 0 else "MISSING IMAGES"
        print(f"{cls:30} : {count:5} images [{status}]")

    if total_images == 0:
        print("\nERROR: No genuine images found. Please download datasets first.")
        return False
    return True

def prepare_data():
    """Create data generators with augmentation for training."""
    # Data Augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=None, # app.py expects 0-255 raw pixels based on preprocess() function
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2 # Use 20% for validation
    )

    # Note: image_dataset_from_directory is often preferred for newer TF,
    # but ImageDataGenerator allows for easy on-the-fly augmentation.
    # However, app.py uses TARGET_SIZE = (128, 128) and CLASS_NAMES list.

    # We need a flat structure or a custom generator if we want to match CLASS_NAMES exactly.
    # The current folder structure is Plant/Disease.
    # Let's use a simpler approach: walk and create a dataframe for flow_from_dataframe

    data_records = []
    for plant in os.listdir(DATASET_DIR):
        p_path = os.path.join(DATASET_DIR, plant)
        if not os.path.isdir(p_path): continue
        for disease in os.listdir(p_path):
            d_path = os.path.join(p_path, disease)
            if not os.path.isdir(d_path): continue

            label = f"{plant}_{disease}"
            if label not in CLASS_NAMES:
                print(f"Warning: Folder {label} not in expected CLASS_NAMES. Skipping.")
                continue

            for img_name in os.listdir(d_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    data_records.append({
                        'filename': os.path.join(plant, disease, img_name),
                        'label': label
                    })

    df = pd.DataFrame(data_records)

    train_generator = train_datagen.flow_from_dataframe(
        dataframe=df,
        directory=DATASET_DIR,
        x_col="filename",
        y_col="label",
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        classes=CLASS_NAMES, # Ensures correct indexing
        subset="training",
        shuffle=True,
        seed=42
    )

    val_generator = train_datagen.flow_from_dataframe(
        dataframe=df,
        directory=DATASET_DIR,
        x_col="filename",
        y_col="label",
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="sparse",
        classes=CLASS_NAMES,
        subset="validation",
        shuffle=False,
        seed=42
    )

    return train_generator, val_generator

def build_model():
    """Build CNN using MobileNetV2 for transfer learning."""
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    )
    base_model.trainable = False # Freeze base layers

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Dense(256, activation='relu'),
        layers.Dense(len(CLASS_NAMES), activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def train():
    if not check_dataset_readiness():
        return

    train_gen, val_gen = prepare_data()
    model = build_model()

    print("\nStarting Training...")

    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    checkpoint = callbacks.ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[early_stopping, checkpoint]
    )

    # Save final model
    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")

    # Save labels and config
    with open(os.path.join(BASE_DIR, "class_labels.json"), "w") as f:
        json.dump(CLASS_NAMES, f)

    # Save training history
    hist_df = pd.DataFrame(history.history)
    hist_df.to_json(os.path.join(BASE_DIR, "training_history.json"))

    plot_results(history)

def plot_results(history):
    """Generate and save accuracy/loss plots."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend(loc='lower right')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, "training_metrics.png"))
    plt.savefig(os.path.join(RESULTS_DIR, "accuracy_loss.png"))
    print(f"Plots saved to {STATIC_DIR}")

if __name__ == "__main__":
    train()
