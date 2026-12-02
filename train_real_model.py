"""
PlantGuard AI — Real Deep Learning Training Pipeline
Trains a CNN classification model using MobileNetV2 transfer learning on genuine plant disease images
for exactly the 12 PlantGuard AI classes. Evaluates on an independent test dataset and generates
genuine confusion matrices, accuracy/loss graphs, classification reports, and saves trained_model.keras.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SPLIT_DIR = os.path.join(BASE_DIR, "PlantGuard_Split_Dataset")
DATASET_DIR = os.path.join(BASE_DIR, "PlantGuard_Dataset")
RESULTS_DIR = os.path.join(BASE_DIR, "training_results")
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

MODEL_PATH = os.path.join(BASE_DIR, "trained_model.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
MODEL_CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")
HISTORY_CSV_PATH = os.path.join(BASE_DIR, "training_history.csv")

# Exact 12 classes in alphabetical order (matches app.py and PlantGuard_Metadata_Complete.xlsx)
CLASS_NAMES = [
    'Cinammon_RoughBark',
    'Cinammon_StripeCanker',
    'Cinammon__healthy_leaves',
    'Cinammon__leaf_spot_disease',
    'Coffee__Healthy',
    'Coffee__Leaf_rust',
    'Coffee__Miner',
    'Coffee__Phoma',
    'Tea_Healthy',
    'Tea_algal_spot',
    'Tea_gray_blight',
    'Tea_red_leaf_spot'
]

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
INITIAL_LR = 1e-4

class NativeKerasCheckpoint(callbacks.Callback):
    """Saves best model in native .keras format without incompatible options."""
    def __init__(self, filepath, monitor="val_accuracy", mode="max"):
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.best = -float("inf") if mode == "max" else float("inf")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val = logs.get(self.monitor)
        if val is not None:
            improved = (val > self.best) if self.mode == "max" else (val < self.best)
            if improved:
                print(f"\nEpoch {epoch+1}: {self.monitor} improved from {self.best:.4f} to {val:.4f}, saving to {self.filepath}")
                self.best = val
                self.model.save(self.filepath)

def load_datasets():
    print("\n--- Loading Train, Val, and Test Datasets ---")
    train_dir = os.path.join(SPLIT_DIR, "train")
    val_dir = os.path.join(SPLIT_DIR, "val")
    test_dir = os.path.join(SPLIT_DIR, "test")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=True,
        seed=42
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=False
    )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds

def calculate_class_weights():
    train_dir = os.path.join(SPLIT_DIR, "train")
    y_train = []
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(train_dir, cls)
        if os.path.exists(cls_dir):
            count = len(os.listdir(cls_dir))
            y_train.extend([idx] * count)

    unique_classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y_train
    )
    class_weights = dict(zip(unique_classes, weights))
    print("Class weights calculated:", class_weights)
    return class_weights

def build_model(num_classes=12):
    print("\n--- Building MobileNetV2 Architecture ---")
    inputs = layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="raw_image_input")

    # Data augmentation layers
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(0.15)(x)
    x = layers.RandomZoom(0.1)(x)

    # In-graph MobileNetV2 preprocessing (maps [0, 255] to [-1, 1])
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    base_model = MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="prediction_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="PlantGuard_MobileNetV2")
    optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR)

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()
    return model

def train_and_fine_tune(model, train_ds, val_ds, class_weights):
    print("\n--- Phase 1: Training Classification Head ---")
    cb_checkpoint = NativeKerasCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        mode="max"
    )
    cb_early_stopping = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        verbose=1
    )
    cb_reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
    cb_csv_logger = callbacks.CSVLogger(HISTORY_CSV_PATH)

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        class_weight=class_weights,
        callbacks=[cb_checkpoint, cb_early_stopping, cb_reduce_lr, cb_csv_logger]
    )

    print("\n--- Phase 2: Fine-Tuning Top Layers ---")
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is not None:
        base_model.trainable = True
        for layer in base_model.layers[:120]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=INITIAL_LR / 5),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=7,
            class_weight=class_weights,
            callbacks=[cb_checkpoint, cb_early_stopping, cb_reduce_lr, cb_csv_logger]
        )
    else:
        history2 = None

    return history1, history2

def evaluate_on_test_set(test_ds):
    print("\n--- Evaluating Best Model on Independent Test Set ---")
    best_model = tf.keras.models.load_model(MODEL_PATH)
    
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)
    print(f"\nFinal Test Loss:     {test_loss:.4f}")
    print(f"Final Test Accuracy: {test_acc * 100:.2f}%")

    # Generate predictions
    y_true_indices = []
    y_pred_indices = []

    for images, labels in test_ds:
        preds = best_model.predict(images, verbose=0)
        y_true_indices.extend(np.argmax(labels.numpy(), axis=1))
        y_pred_indices.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true_indices)
    y_pred = np.array(y_pred_indices)

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

    eval_results = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "classification_report": report
    }
    with open(os.path.join(RESULTS_DIR, "evaluation_metrics.json"), "w") as f:
        json.dump(eval_results, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title(f"PlantGuard AI Confusion Matrix (Test Accuracy: {test_acc*100:.1f}%)")
    plt.xlabel("Predicted Class")
    plt.ylabel("Ground Truth")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=200)
    plt.savefig(os.path.join(STATIC_DIR, "confusion_matrix.png"), dpi=200)
    plt.close()

    return eval_results

def plot_training_history():
    print("\n--- Generating Training History Graphs ---")
    if not os.path.exists(HISTORY_CSV_PATH):
        return
    df = pd.read_csv(HISTORY_CSV_PATH)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(df['epoch'] + 1, df['accuracy'], label='Train Accuracy', color='#16a34a', lw=2)
    ax1.plot(df['epoch'] + 1, df['val_accuracy'], label='Val Accuracy', color='#2563eb', lw=2, linestyle='--')
    ax1.set_title("Training and Validation Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(df['epoch'] + 1, df['loss'], label='Train Loss', color='#dc2626', lw=2)
    ax2.plot(df['epoch'] + 1, df['val_loss'], label='Val Loss', color='#9333ea', lw=2, linestyle='--')
    ax2.set_title("Training and Validation Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_metrics.png"), dpi=200)
    plt.savefig(os.path.join(STATIC_DIR, "training_metrics.png"), dpi=200)
    plt.close()

def save_metadata():
    print("\n--- Saving Metadata and Model Configuration ---")
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(CLASS_NAMES, f, indent=2)

    config = {
        "model_architecture": "MobileNetV2",
        "input_shape": [128, 128, 3],
        "num_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "normalization": "mobilenet_v2.preprocess_input layer embedded inside model",
        "dataset_splits": "PlantGuard_Split_Dataset (train, val, test)"
    }
    with open(MODEL_CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

    print("Saved class_names.json and model_config.json.")

if __name__ == "__main__":
    print("=" * 60)
    print("PLANTGUARD AI — DEEP LEARNING MODEL TRAINING")
    print("=" * 60)
    train_ds, val_ds, test_ds = load_datasets()
    class_weights = calculate_class_weights()
    model = build_model(num_classes=len(CLASS_NAMES))
    train_and_fine_tune(model, train_ds, val_ds, class_weights)
    eval_results = evaluate_on_test_set(test_ds)
    plot_training_history()
    save_metadata()
    print("\nModel training and evaluation successfully completed!")
