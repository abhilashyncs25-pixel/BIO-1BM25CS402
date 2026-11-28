# ============================================================
# CA-NN INSPIRED HANDWRITTEN DIGIT RECOGNITION
# Cellular Automata + Neural Network
# Dataset: MNIST (digits 0-9)
# Google Colab compatible
#
# Note: Educational implementation inspired by the paper.
# It is NOT the exact original author implementation.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras import layers, models

# ------------------------------------------------------------
# 1. LOAD MNIST DATASET
# ------------------------------------------------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training images:", x_train.shape)
print("Testing images :", x_test.shape)

# Normalize pixel values to [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# ------------------------------------------------------------
# 2. DISPLAY SAMPLE IMAGES
# ------------------------------------------------------------
plt.figure(figsize=(8, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title("Label: " + str(y_train[i]))
    plt.axis("off")
plt.suptitle("Sample MNIST Handwritten Digits")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 3. CELLULAR AUTOMATA LAYER
# ------------------------------------------------------------
# Each pixel is treated as a cell.
# A simple binary CA rule is applied using the 8 neighbors.
#
# Rule:
# A cell becomes 1 if at least 3 neighboring cells are active.
# Otherwise, it becomes 0.
#
# This is a simple illustrative CA rule, not a rule claimed
# to be the exact rule used in the research paper.

def cellular_automata(image, iterations=2):
    # Convert grayscale image to binary states
    state = (image > 0.25).astype(np.float32)

    for _ in range(iterations):
        # Pad boundary with zeros
        padded = np.pad(state, ((1, 1), (1, 1)), mode="constant")

        # Count the 8 neighboring active cells
        neighbors = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
            padded[1:-1, :-2]                       + padded[1:-1, 2:] +
            padded[2:, :-2]  + padded[2:, 1:-1]  + padded[2:, 2:]
        )

        # Update every cell simultaneously
        state = (neighbors >= 3).astype(np.float32)

    return state

# ------------------------------------------------------------
# 4. APPLY CELLULAR AUTOMATA TO ALL IMAGES
# ------------------------------------------------------------
print("\nApplying Cellular Automata rules...")

x_train_ca = np.array([
    cellular_automata(img, iterations=2) for img in x_train
])

x_test_ca = np.array([
    cellular_automata(img, iterations=2) for img in x_test
])

print("CA training data:", x_train_ca.shape)
print("CA testing data :", x_test_ca.shape)

# ------------------------------------------------------------
# 5. DISPLAY CELLULAR AUTOMATA EVOLUTION
# ------------------------------------------------------------
sample = x_train[0]
ca_result = cellular_automata(sample, iterations=2)

plt.figure(figsize=(9, 3))

plt.subplot(1, 3, 1)
plt.imshow(sample, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(sample > 0.25, cmap="gray")
plt.title("Initial Binary Cells")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(ca_result, cmap="gray")
plt.title("After CA Updates")
plt.axis("off")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. BUILD NEURAL NETWORK CLASSIFIER
# ------------------------------------------------------------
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
# 8. TEST THE MODEL
# ------------------------------------------------------------
test_loss, test_accuracy = model.evaluate(
    x_test_ca, y_test, verbose=0
)

print("\n========== FINAL RESULTS ==========")
print("Test Loss     :", round(test_loss, 4))
print("Test Accuracy :", round(test_accuracy * 100, 2), "%")

# ------------------------------------------------------------
# 9. ACCURACY AND LOSS GRAPHS
# ------------------------------------------------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 10. PREDICT SAMPLE HANDWRITTEN DIGITS
# ------------------------------------------------------------
predictions = model.predict(x_test_ca[:10], verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap="gray")
    color = "green" if predicted_labels[i] == y_test[i] else "red"
    plt.title(
        f"Actual: {y_test[i]}\nPredicted: {predicted_labels[i]}",
        color=color
    )
    plt.axis("off")

plt.suptitle("CA-NN-Inspired Handwritten Digit Recognition")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 11. CONFUSION MATRIX
# ------------------------------------------------------------
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

all_predictions = np.argmax(
    model.predict(x_test_ca, verbose=0), axis=1
)

cm = confusion_matrix(y_test, all_predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)

display.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - CA-NN-Inspired Model")
plt.show()

print("\nProgram completed successfully!")
