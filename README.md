import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
import matplotlib.pyplot as plt

# 1. Hyperparameters
max_features = 10000   # Top 10,000 words
maxlen = 200           # Max review length
batch_size = 64

# 2. Load and Pad Data
print("Loading data...")
(input_train, y_train), (input_test, y_test) = imdb.load_data(
    num_words=max_features
)

input_train = sequence.pad_sequences(input_train, maxlen=maxlen)
input_test = sequence.pad_sequences(input_test, maxlen=maxlen)

# 3. Build Bidirectional LSTM Model
model = models.Sequential()

model.add(layers.Embedding(
    input_dim=max_features,
    output_dim=128,
    input_length=maxlen
))

# Bidirectional LSTM (64 units per direction)
model.add(layers.Bidirectional(layers.LSTM(64)))

model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation='sigmoid'))

# 4. Compile
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 5. Train
print("\nStarting Training (Bi-LSTM)...")
history = model.fit(
    input_train,
    y_train,
    epochs=3,
    batch_size=batch_size,
    validation_split=0.2
)

# 6. Evaluate
test_loss, test_acc = model.evaluate(input_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc * 100:.2f}%")

# 7. Visualization
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Bidirectional LSTM Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
