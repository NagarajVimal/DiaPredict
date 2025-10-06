# indian_food_classifier_csv.py
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# --------- Image Enhancement ---------
def enhance_image(img):
    """Enhance food image using CLAHE to improve contrast and color"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(lab[:,:,0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced

# --------- Class Definitions ---------
CLASS_NAMES = [
    'Biryani', 'Idli', 'Dosa', 'Chapathi'
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# --------- CSV Data Loader ---------
class CSVDataLoader:
    def __init__(self, csv_path, images_base_dir):
        self.csv_path = csv_path
        self.images_base_dir = images_base_dir

    def load_data_from_csv(self):
        """Load images and labels from CSV file"""
        print("📁 Loading data from CSV...")

        if not os.path.exists(self.csv_path):
            print(f"❌ CSV not found: {self.csv_path}")
            return [], []

        df = pd.read_csv(self.csv_path)
        print(f"✅ Loaded {len(df)} entries")

        images, labels, failed = [], [], []

        for _, row in df.iterrows():
            try:
                img_path = os.path.join(self.images_base_dir, row['filename'])
                img = cv2.imread(img_path)
                if img is None:
                    failed.append(row['filename'])
                    continue

                enhanced = enhance_image(img)
                images.append(enhanced)
                labels.append(CLASS_TO_IDX[row['class']])

            except Exception as e:
                print(f"⚠ Error {row['filename']}: {e}")
                failed.append(row['filename'])

        print(f"✅ Loaded {len(images)} | ⚠ Failed {len(failed)}")
        return images, labels

    def analyze_distribution(self):
        """Show distribution of classes"""
        if not os.path.exists(self.csv_path):
            return None
        df = pd.read_csv(self.csv_path)
        dist = df['class'].value_counts()
        print("\n📊 CLASS DISTRIBUTION:")
        for cls in CLASS_NAMES:
            print(f"   {cls:10s}: {dist.get(cls,0)} images")
        return dist

# --------- Data Generator ---------
class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, images, labels, batch_size=16, input_size=(224,224), augment=False):
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.input_size = input_size
        self.augment = augment
        self.indices = np.arange(len(images))

    def __len__(self):
        return len(self.images) // self.batch_size

    def __getitem__(self, idx):
        batch_idx = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        X, y = [], []
        for i in batch_idx:
            img = cv2.resize(self.images[i], self.input_size)
            if self.augment:
                img = self.augment_image(img)
            img = img.astype(np.float32)/255.0
            X.append(img)
            y.append(tf.keras.utils.to_categorical(self.labels[i], num_classes=len(CLASS_NAMES)))
        return np.array(X), np.array(y)

    def augment_image(self, img):
        """Random augmentation"""
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)
        brightness = np.random.uniform(0.8, 1.2)
        img = cv2.convertScaleAbs(img, alpha=brightness, beta=0)
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-10,10)
            h,w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w//2,h//2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w,h), borderMode=cv2.BORDER_REFLECT)
        return img

    def on_epoch_end(self):
        np.random.shuffle(self.indices)

# --------- CNN Model ---------
def create_model(input_shape=(224,224,3), num_classes=len(CLASS_NAMES)):
    model = tf.keras.Sequential([
        layers.Conv2D(32,(3,3),activation='relu',padding='same',input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32,(3,3),activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        layers.Conv2D(64,(3,3),activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64,(3,3),activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        layers.Conv2D(128,(3,3),activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128,(3,3),activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        layers.Conv2D(256,(3,3),activation='relu',padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),

        layers.Dense(512,activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256,activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(num_classes,activation='softmax')
    ])
    return model

# --------- Training Function ---------
def train_model(csv_path, images_dir, model_save_path='indian_food_model.h5'):
    print("🚀 Starting Indian Food Model Training...")

    loader = CSVDataLoader(csv_path, images_dir)
    images, labels = loader.load_data_from_csv()

    if len(images) == 0:
        print("❌ No data found.")
        return None

    loader.analyze_distribution()

    train_X, val_X, train_y, val_y = train_test_split(images, labels, test_size=0.2, stratify=labels, random_state=42)
    print(f"📊 Split: Train={len(train_X)}, Val={len(val_X)}")

    train_gen = DataGenerator(train_X, train_y, batch_size=16, augment=True)
    val_gen = DataGenerator(val_X, val_y, batch_size=16, augment=False)

    model = create_model(num_classes=len(CLASS_NAMES))
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    print("✅ Model compiled successfully!")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5),
        tf.keras.callbacks.ModelCheckpoint('best_indian_food_model.h5', monitor='val_accuracy', save_best_only=True)
    ]

    history = model.fit(train_gen, validation_data=val_gen, epochs=50, callbacks=callbacks, verbose=1)
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"\n🎯 FINAL VALIDATION ACCURACY: {val_acc:.2%}")

    model.save(model_save_path)
    print(f"💾 Model saved as {model_save_path}")

    plot_history(history)
    return model, history

def plot_history(history):
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

# --------- Prediction ---------
class FoodPredictor:
    def __init__(self, model_path):
        try:
            self.model = tf.keras.models.load_model(model_path)
            self.class_names = CLASS_NAMES
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = None

    def predict(self, image_path):
        if self.model is None:
            return "Error: Model not loaded", 0.0, None
        if not os.path.exists(image_path):
            return "Error: Image not found", 0.0, None

        img = cv2.imread(image_path)
        enhanced = enhance_image(img)
        resized = cv2.resize(enhanced, (224,224)).astype(np.float32)/255.0
        preds = self.model.predict(np.expand_dims(resized, axis=0), verbose=0)[0]
        pred_idx = np.argmax(preds)
        return self.class_names[pred_idx], preds[pred_idx], preds

    def predict_with_visualization(self, image_path):
        pred, conf, preds = self.predict(image_path)
        if pred.startswith("Error"):
            print(pred)
            return
        img = cv2.imread(image_path)
        enhanced = enhance_image(img)
        plt.figure(figsize=(12,6))
        plt.subplot(1,2,1)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title('Original Image')
        plt.axis('off')

        plt.subplot(1,2,2)
        plt.bar(CLASS_NAMES, preds, color=['green' if c==pred else 'gray' for c in CLASS_NAMES])
        plt.xticks(rotation=45)
        plt.title(f'Prediction: {pred} ({conf:.2f})')
        plt.tight_layout()
        plt.show()

        print(f"\n🎯 Prediction: {pred} | Confidence: {conf:.3f}")

# --------- CSV Utility ---------
def create_csv_from_folders(images_base_dir, output_csv='indian_food_annotations.csv'):
    print("📝 Creating CSV from folders...")
    data = []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(images_base_dir, cls)
        if not os.path.exists(cls_dir):
            print(f"⚠ Missing folder: {cls_dir}")
            continue
        for img_file in os.listdir(cls_dir):
            if img_file.lower().endswith(('.jpg','.jpeg','.png')):
                path = os.path.join(cls, img_file)
                img_path = os.path.join(images_base_dir, path)
                img = cv2.imread(img_path)
                if img is not None:
                    h,w = img.shape[:2]
                    data.append({
                        'filename': path, 'width': w, 'height': h,
                        'class': cls, 'xmin':0, 'ymin':0, 'xmax':w, 'ymax':h
                    })
    if data:
        df = pd.DataFrame(data)
        df.to_csv(output_csv, index=False)
        print(f"✅ CSV created: {output_csv} ({len(df)} images)")
        return output_csv
    else:
        print("❌ No images found to create CSV")
        return None

# --------- Main Menu ---------
def main():
    print("🍛 INDIAN FOOD CLASSIFIER - CSV VERSION")
    print("="*50)

    CSV_PATH = "indian_food_annotations.csv"
    IMAGES_DIR = r"D:\Projects\Traditional DiaPredict\dataset\train"
    MODEL_PATH = "indian_food_model.h5"

    while True:
        print("\n📋 MENU:")
        print("1. Create CSV from folder structure")
        print("2. Train model from CSV")
        print("3. Predict single image")
        print("4. Batch predict")
        print("5. Analyze CSV distribution")
        print("6. Exit")

        choice = input("Choose option (1-6): ").strip()
        if choice == "1":
            create_csv_from_folders(IMAGES_DIR, CSV_PATH)
        elif choice == "2":
            if not os.path.exists(CSV_PATH):
                print("❌ CSV missing. Create it first.")
                continue
            train_model(CSV_PATH, IMAGES_DIR, MODEL_PATH)
        elif choice == "3":
            if not os.path.exists(MODEL_PATH):
                print("❌ Train the model first.")
                continue
            predictor = FoodPredictor(MODEL_PATH)
            img_path = input("Enter image path: ").strip()
            predictor.predict_with_visualization(img_path)
        elif choice == "4":
            if not os.path.exists(MODEL_PATH):
                print("❌ Train the model first.")
                continue
            predictor = FoodPredictor(MODEL_PATH)
            print("Enter image paths (blank to end):")
            paths = []
            while True:
                p = input().strip()
                if not p: break
                paths.append(p)
            for p in paths:
                if os.path.exists(p):
                    pred, conf, _ = predictor.predict(p)
                    print(f"{os.path.basename(p):30} → {pred:15} ({conf:.3f})")
                else:
                    print(f"❌ File not found: {p}")
        elif choice == "5":
            if os.path.exists(CSV_PATH):
                loader = CSVDataLoader(CSV_PATH, IMAGES_DIR)
                loader.analyze_distribution()
            else:
                print("❌ CSV not found.")
        elif choice == "6":
            print("👋 Exiting Indian Food Classifier.")
            break
        else:
            print("❌ Invalid choice. Enter 1-6.")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    main()