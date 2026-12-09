# Emotion recognition from speech - CodeAlpha Task 2
# Uses MFCC features from the RAVDESS audio files and a 1D CNN.
#
# Run:  python emotion_recognition.py path/to/ravdess_folder
#
# RAVDESS file names look like 03-01-05-01-02-01-12.wav
# the 3rd number is the emotion and the last number is the actor.

import os
import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models

emotions = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

SAMPLE_RATE = 22050
DURATION = 3        # seconds, every clip is cut/padded to this
N_MFCC = 40

if len(sys.argv) < 2:
    sys.exit("Usage: python emotion_recognition.py path/to/ravdess_folder")
folder = sys.argv[1]

# ---------- 1. load audio and get MFCC features ----------
X = []
y = []
actors = []

for root, dirs, files in os.walk(folder):
    for f in sorted(files):
        if not f.endswith(".wav"):
            continue
        parts = f.replace(".wav", "").split("-")
        if len(parts) != 7:
            continue

        audio, sr = librosa.load(os.path.join(root, f), sr=SAMPLE_RATE)
        audio, _ = librosa.effects.trim(audio, top_db=30)   # remove silence
        audio = librosa.util.fix_length(audio, size=SAMPLE_RATE * DURATION)

        mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        X.append(mfcc.T)                  # shape (time, 40)
        y.append(int(parts[2]) - 1)       # emotion 1-8 -> 0-7
        actors.append(int(parts[6]))

X = np.array(X)
y = np.array(y)
actors = np.array(actors)
print("Loaded", len(X), "clips, feature shape:", X.shape[1:])

if len(X) == 0:
    sys.exit("No RAVDESS wav files found in that folder")

# ---------- 2. split by actor ----------
# so the test voices are never seen while training
train = actors <= 18
val = (actors >= 19) & (actors <= 20)
test = actors >= 21

X_train, y_train = X[train], y[train]
X_val, y_val = X[val], y[val]
X_test, y_test = X[test], y[test]
print("train:", len(X_train), " val:", len(X_val), " test:", len(X_test))

# normalise using training data only
mean = X_train.mean()
std = X_train.std()
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

# ---------- 3. model ----------
model = models.Sequential([
    layers.Input(shape=X_train.shape[1:]),
    layers.Conv1D(64, 5, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),
    layers.Dropout(0.3),

    layers.Conv1D(128, 5, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),
    layers.Dropout(0.3),

    layers.Conv1D(128, 5, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.GlobalAveragePooling1D(),
    layers.Dropout(0.3),

    layers.Dense(64, activation="relu"),
    layers.Dense(len(emotions), activation="softmax"),
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# ---------- 4. train ----------
early_stop = tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
history = model.fit(X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=60, batch_size=32,
                    callbacks=[early_stop])

# ---------- 5. evaluate ----------
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("\nTest accuracy:", round(acc, 3))

pred = np.argmax(model.predict(X_test), axis=1)
print(classification_report(y_test, pred, labels=range(8),
                            target_names=emotions, zero_division=0))
print(confusion_matrix(y_test, pred, labels=range(8)))

# plots
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="validation")
plt.title("Accuracy")
plt.xlabel("epoch")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="validation")
plt.title("Loss")
plt.xlabel("epoch")
plt.legend()
plt.savefig("training_curves.png")

model.save("emotion_model.keras")
print("Model saved as emotion_model.keras")
