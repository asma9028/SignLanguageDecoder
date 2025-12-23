# train_sign_model.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# -------------------------
# Load dataset
# -------------------------
data = np.load("data.npy")
labels = np.load("labels.npy")

print("Dataset shape:", data.shape)
print("Labels shape:", labels.shape)
print("Unique classes:", np.unique(labels, return_counts=True))

# -------------------------
# Manual split (80% train, 20% val)
# -------------------------
num_samples = len(data)
indices = np.arange(num_samples)
np.random.shuffle(indices)

split = int(0.8 * num_samples)
train_idx, val_idx = indices[:split], indices[split:]

X_train, X_val = data[train_idx], data[val_idx]
y_train, y_val = labels[train_idx], labels[val_idx]

print("Train samples:", len(X_train), " Val samples:", len(X_val))

# -------------------------
# Data generators
# -------------------------
datagen = ImageDataGenerator(rescale=1./255)

train_gen = datagen.flow(X_train, y_train, batch_size=32, shuffle=True)
val_gen = datagen.flow(X_val, y_val, batch_size=32, shuffle=False)

# -------------------------
# Model definition
# -------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(data.shape[1], data.shape[2], data.shape[3])),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(np.unique(labels)), activation='softmax')  # output = num classes
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# -------------------------
# Train
# -------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# -------------------------
# Save model
# -------------------------
model.save("sign_model.h5")
print("✅ Model saved as sign_model.h5")