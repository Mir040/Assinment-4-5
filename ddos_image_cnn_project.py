import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models

# =========================================================
# 1. LOAD AND CLEAN DATASET
# =========================================================

CSV_PATH = "D:/MY NKU/SANGU/AI and Machine Learning for Cybersecurity/assinment-4-5/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

print("Loading dataset...")
df = pd.read_csv(CSV_PATH)

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

print("Dataset shape after cleaning:", df.shape)

# =========================================================
# 2. SPLIT FEATURES AND LABELS
# =========================================================

label_column = df.columns[-1]
X = df.drop(columns=[label_column])
y = df[label_column]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Label mapping:", dict(zip(encoder.classes_, encoder.transform(encoder.classes_))))

# =========================================================
# 3. NORMALIZE FEATURES TO PIXEL RANGE
# =========================================================

scaler = MinMaxScaler(feature_range=(0, 255))
X_scaled = scaler.fit_transform(X)
X_scaled = X_scaled.astype(np.uint8)

# =========================================================
# 4. CONVERT EACH ROW TO IMAGE
# =========================================================

IMG_SIZE = 32

def row_to_image(row, img_size=32):
    pixels = np.array(row, dtype=np.uint8)
    total_pixels = img_size * img_size

    if len(pixels) < total_pixels:
        pixels = np.pad(pixels, (0, total_pixels - len(pixels)), 'constant')
    else:
        pixels = pixels[:total_pixels]

    image = pixels.reshape((img_size, img_size))
    return image

print("Converting rows to images...")
images = np.array([row_to_image(row, IMG_SIZE) for row in X_scaled])
images = images / 255.0
images = np.expand_dims(images, axis=-1)

print("Image dataset shape:", images.shape)

# =========================================================
# 5. TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    images, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# =========================================================
# 6. BUILD CNN MODEL
# =========================================================

model = models.Sequential([
    # 1. Input Layer
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="base_input"),

    # 2. Convolutional Blocks
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),

    # 3. THE CRITICAL STEP: Flatten the 3D feature maps into a 1D vector
    layers.Flatten(),

    # 4. Classification Layers
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # Output should be (None, 1)
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# =========================================================
# 7. TRAIN MODEL
# =========================================================

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)


# =========================================================
# 8. EVALUATE MODEL
# =========================================================

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================================================
# 9. GRAD-CAM HEATMAP FUNCTION
# =========================================================

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    # Create a model that maps the input image to:
    # 1) the activations of the last conv layer
    # 2) the final prediction
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.layers[-1].output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    # Compute gradients
    grads = tape.gradient(loss, conv_outputs)

    # Average gradients over width & height
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight feature maps
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()

# =========================================================
# 10. SHOW HEATMAP FOR ONE SAMPLE
# =========================================================

sample_img = X_test[0]
img_array = np.expand_dims(sample_img, axis=0)

last_conv_layer_name = [layer.name for layer in model.layers if isinstance(layer, layers.Conv2D)][-1]

heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

plt.matshow(heatmap)
plt.title("Grad-CAM Heatmap (Important Regions)")
plt.colorbar()
plt.show()
