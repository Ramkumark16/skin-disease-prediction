import pandas as pd
import os
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# Load metadata
df = pd.read_csv("HAM10000_metadata.csv")

# Combine the two parts
image_path = "all_images"
df["path"] = df["image_id"].map(lambda x: os.path.join(image_path, f"{x}.jpg"))

# Filter out missing files
df = df[df["path"].map(os.path.exists)]

# Resize and preprocess images
def preprocess_image(img_path):
    img = Image.open(img_path).resize((64, 64)).convert("RGB")
    return np.array(img) / 255.0

images = np.array([preprocess_image(p) for p in df["path"]])
labels = df["dx"]

# Encode labels
le = LabelEncoder()
y = le.fit_transform(labels)
y_cat = to_categorical(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(images, y_cat, test_size=0.2, random_state=42)

print("Classes:", le.classes_)
print("Training samples:", len(X_train))
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Get number of output classes (e.g. 7 for HAM10000)
num_classes = len(le.classes_)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, validation_split=0.2)
model.save("skin_condition_model.h5")

import pickle
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("✅ Model and label encoder saved!")
