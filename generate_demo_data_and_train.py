import os
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow.keras import layers, models

# =========================================================
# CONFIGURATION
# =========================================================
BASE_DIR = r"D:\Plantguard-main"
DATASET_DIR = os.path.join(BASE_DIR, "PlantGuard_Dataset")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "trained_model.keras")

# Must match app.py exactly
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

def generate_demo_dataset():
    print("Generating demo dataset...")
    for cls in CLASS_NAMES:
        parts = cls.split("_", 1)
        plant, disease = parts[0], parts[1]
        folder = os.path.join(DATASET_DIR, plant, disease)
        os.makedirs(folder, exist_ok=True)

        # Generate 10 synthetic images per class
        for i in range(10):
            # Create a simple colored image with a geometric shape to represent the class
            img = Image.new('RGB', (128, 128), color=(hash(cls) % 255, (hash(cls+str(i)) % 255), 100))
            draw = ImageDraw.Draw(img)
            draw.rectangle([20, 20, 100, 100], outline="white", width=5)
            img.save(os.path.join(folder, f"demo_{i}.jpg"))
    print(f"Demo dataset created in {DATASET_DIR}")

def train_demo_model():
    print("Training demo model...")
    # Load dummy images
    images = []
    labels = []
    for idx, cls in enumerate(CLASS_NAMES):
        parts = cls.split("_", 1)
        plant, disease = parts[0], parts[1]
        folder = os.path.join(DATASET_DIR, plant, disease)
        for fname in os.listdir(folder):
            if fname.endswith('.jpg'):
                img = Image.open(os.path.join(folder, fname)).resize((128, 128))
                images.append(np.array(img))
                labels.append(idx)

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Rescaling(1./255),
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(len(CLASS_NAMES), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(X, y, epochs=5)

    model.save(MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    generate_demo_dataset()
    train_demo_model()
