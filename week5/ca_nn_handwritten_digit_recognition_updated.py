# ============================================================
# CA-NN-INSPIRED HANDWRITTEN DIGIT RECOGNITION
# Cellular Automata + Neural Network
# Dataset: MNIST (digits 0 to 9)
# Google Colab compatible
#
# IMPORTANT:
# This is an educational CA-NN-inspired implementation.
# It is NOT the exact source code or architecture from the paper
# "CA-NN: A Cellular Automata Neural Network for Handwritten
# Pattern Recognition".
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import mnist
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Make results more reproducible
np.random.seed(42)
tf.random.set_seed(42)

# ------------------------------------------------------------
# 1. LOAD MNIST DATASET
# ------------------------------------------------------------
print("Loading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training images:", x_train.shape)
print("Testing images :", x_test.shape)

# Normalize pixel values from 0-255 to 0-1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# ------------------------------------------------------------
# 2. DISPLAY SAMPLE HANDWRITTEN DIGITS
# ------------------------------------------------------------
plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title("Digit: " + str(y_train[i]))
    plt.axis("off")

plt.suptitle("Sample MNIST Handwritten Digits")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 3. DEFINE CELLULAR AUTOMATA FUNCTION
# ------------------------------------------------------------
# Every pixel is treated as a cell.
# A cell becomes active (1) if at least 3 of its 8
# neighboring cells are active; otherwise it becomes 0.
#
# All cells are updated simultaneously in each generation.
# This is a simple illustrative CA rule.

def cellular_automata(image, iterations=2):

    # Convert grayscale pixels into binary cell states
    state = (image > 0.25).astype(np.float32)

    for step in range(iterations):

        # Add a zero border around the image
        padded = np.pad(
            state,
            pad_width=1,
            mode="constant",
            constant_values=0
        )

        # Count the 8 neighboring cells
        neighbors = (
            padded[:-2, :-2] +
            padded[:-2, 1:-1] +
            padded[:-2, 2:] +
            padded[1:-1, :-2] +
            padded[1:-1, 2:] +
            padded[2:, :-2] +
            padded[2:, 1:-1] +
            padded[2:, 2:]
        )

        # Apply the CA update rule
        new_state = (neighbors >= 3).astype(np.float32)

        # Update all cells together
        state = new_state

    return state

# ------------------------------------------------------------
# 4. DISPLAY CELLULAR AUTOMATA EVOLUTION
# ------------------------------------------------------------
# Define sample BEFORE using it in imshow().
sample = x_train[0]

# Apply CA to the selected image
sample_binary = (sample > 0.25).astype(np.float32)
ca_result = cellular_automata(sample, iterations=2)

plt.figure(figsize=(10, 3))

plt.subplot(1, 3, 1)
plt.imshow(sample, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(sample_binary, cmap="gray")
plt.title("Initial Binary Cells")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(ca_result, cmap="gray")
plt.title("After CA Updates")
plt.axis("off")

plt.suptitle("Cellular Automata Image Processing")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 5. APPLY CELLULAR AUTOMATA TO TRAINING AND TEST IMAGES
# ------------------------------------------------------------
print("\nApplying Cellular Automata to training images...")

x_train_ca = np.empty_like(x_train, dtype=np.float32)

for i in range(len(x_train)):
    x_train_ca[i] = cellular_automata(x_train[i], iterations=2)

print("Applying Cellular Automata to testing images...")

x_test_ca = np.empty_like(x_test, dtype=np.float32)

for i in range(len(x_test)):
    x_test_ca[i] = cellular_automata(x_test[i], iterations=2)

print("CA training data:", x_train_ca.shape)
print("CA testing data :", x_test_ca.shape)

# ------------------------------------------------------------
# 6. BUILD NEURAL NETWORK CLASSIFIER
# ------------------------------------------------------------
print("\nBuilding neural network...")

model = models.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------------------------------------------
# 7. TRAIN THE MODEL
# ------------------------------------------------------------
print("\nTraining CA-NN-inspired model...")

history = model.fit(
    x_train_ca,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.1,
    verbose=1
)

# ------------------------------------------------------------
# 8. EVALUATE THE MODEL
# ------------------------------------------------------------
test_loss, test_accuracy = model.evaluate(
    x_test_ca,
    y_test,
    verbose=0
)

print("\n========== FINAL RESULTS ==========")
print("Test Loss     :", round(float(test_loss), 4))
print("Test Accuracy :", round(float(test_accuracy) * 100, 2), "%")

# ------------------------------------------------------------
# 9. PLOT ACCURACY AND LOSS
# ------------------------------------------------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 10. SHOW ACTUAL AND PREDICTED DIGITS
# ------------------------------------------------------------
print("\nPredicting sample handwritten digits...")

sample_predictions = model.predict(x_test_ca[:10], verbose=0)
predicted_labels = np.argmax(sample_predictions, axis=1)

plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap="gray")

    actual = int(y_test[i])
    predicted = int(predicted_labels[i])

    title_color = "green" if actual == predicted else "red"

    plt.title(
        "Actual: " + str(actual) +
        "\nPredicted: " + str(predicted),
        color=title_color
    )
    plt.axis("off")

plt.suptitle("Handwritten Digit Recognition Results")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 11. CONFUSION MATRIX
# ------------------------------------------------------------
print("\nGenerating confusion matrix...")

all_predictions = model.predict(x_test_ca, verbose=0)
predicted_classes = np.argmax(all_predictions, axis=1)

cm = confusion_matrix(y_test, predicted_classes)

cm_display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(10))
)

cm_display.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - CA-NN-Inspired Model")
plt.show()

# ------------------------------------------------------------
# 12. FINAL SUMMARY
# ------------------------------------------------------------
print("\n======================================")
print("       PROGRAM COMPLETED")
print("======================================")
print("Dataset          : MNIST")
print("Number of classes: 10 (digits 0 to 9)")
print("CA iterations    : 2")
print("Neural network   : 128 -> 64 -> 10")
print("Test accuracy    :", round(float(test_accuracy) * 100, 2), "%")
print("======================================")
