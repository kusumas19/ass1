import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

dataset_path =r"C:\Users\My Hp\Downloads\archive (6)\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone\kidneyk"
print(os.listdir(dataset_path))
image_size = 64

categories = ["Normal", "Cyst", "Stone", "Tumor"]

X = []
y = []

print("Loading dataset...")

for label, category in enumerate(categories):
    path = os.path.join(dataset_path, category)

    print("Reading:", category)

    for file in os.listdir(path):
        img_path = os.path.join(path, file)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (image_size, image_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = img / 255.0

        # Convert image → sequence (RNN format)
        img = img.reshape(image_size, image_size)

        X.append(img)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Loaded images:", X.shape)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# RNN MODEL
model = Sequential([
    SimpleRNN(64, input_shape=(image_size, image_size)),
    Dense(32, activation='relu'),
    Dense(len(categories), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Training started...")

model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

loss, acc = model.evaluate(X_test, y_test)
print("Accuracy:", acc)