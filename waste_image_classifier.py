# Import required libraries
import numpy as np
import pandas as pd
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, applications
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Flatten

# Check for GPU availability
if not tf.config.list_physical_devices('GPU'):
    raise SystemError("GPU not found! Please enable GPU in Kaggle settings.")
print("GPU is available and the notebook will run on GPU.")

# Dataset path (update if needed)
dataset_path = r"/kaggle/input/recycle-dataset/TrashType_Image_Dataset"

# Hyperparameters
batch_size = 32
img_size = (224, 224)
epochs = 50
num_classes = 6  # Classes: cardboard, glass, metal, paper, plastic, trash

# Load dataset
dataset = image_dataset_from_directory(
    dataset_path,
    shuffle=True,
    batch_size=batch_size,
    image_size=img_size
)

# Class names
class_names = dataset.class_names
print("Class names:", class_names)

# Train-validation split (80-20)
train_size = int(0.8 * len(dataset))
train_dataset = dataset.take(train_size)
val_dataset = dataset.skip(train_size)

# Load VGG-19 base model (without top layers)
vgg19_base = tf.keras.applications.VGG19(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze base model
vgg19_base.trainable = False

# Build model
inputs = keras.Input(shape=(224, 224, 3))
x = layers.Rescaling(1./255)(inputs)          # Normalize input images
x = vgg19_base(x, training=False)             # VGG-19 feature extraction
x = layers.TimeDistributed(Flatten())(x)      # Flatten while preserving time steps
x = layers.LSTM(16, return_sequences=False)(x)  # LSTM for sequence learning
x = layers.Dense(64, activation="relu")(x)    # Fully connected layer
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = keras.Model(inputs=inputs, outputs=outputs)

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
history = model.fit(train_dataset, validation_data=val_dataset, epochs=epochs)

# Evaluate model
test_loss, test_accuracy = model.evaluate(val_dataset)
print(f"Test Accuracy (Raw): {test_accuracy}")
print(f"Test Accuracy (Formatted): {test_accuracy * 100:.2f}%")

# Save model
model.save("/kaggle/working/recycle.h5")

# Plot accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='o')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.title("Training and Validation Accuracy")
plt.show()

# Plot loss
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss', marker='o')
plt.plot(history.history['val_loss'], label='Validation Loss', marker='o')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.title("Training and Validation Loss")
plt.show()
