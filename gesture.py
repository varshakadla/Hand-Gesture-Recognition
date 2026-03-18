import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# Paths to the dataset directories
train_dir = 'D:/MCA/4 SEM/Main_Project/RapidSign/splited_images/train'
test_dir = 'D:/MCA/4 SEM/Main_Project/RapidSign/splited_images/test'

# List of gesture names
gesture_names = ["Call me", "Fingerscrossed", "Hello", "Heart", "Love", "Namaskar", "Peace", "Power", "Rock", "Stop", "Super", "Swag", "Thumbsdown", "Thumbsup", "You"]

# Function to load and preprocess images
def load_images_from_directory(directory):
    data = []
    labels = []
    for gesture_name in gesture_names:
        gesture_dir = os.path.join(directory, gesture_name)
        if not os.path.exists(gesture_dir):
            print(f"Directory not found: {gesture_dir}")
            continue
        for image_name in os.listdir(gesture_dir):
            image_path = os.path.join(gesture_dir, image_name)
            image = cv2.imread(image_path)
            if image is not None:
                image = cv2.resize(image, (224, 224))  # Resize images to match the input shape of the model
                image = image / 255.0  # Normalize images
                data.append(image)
                labels.append(gesture_name)
            else:
                print(f"Failed to load image: {image_path}")
    return np.array(data), np.array(labels)

# Load and preprocess the training and testing data
train_data, train_labels = load_images_from_directory(train_dir)
test_data, test_labels = load_images_from_directory(test_dir)

# Check if data is loaded correctly
print(f"Train data shape: {train_data.shape}, Train labels shape: {train_labels.shape}")
print(f"Test data shape: {test_data.shape}, Test labels shape: {test_labels.shape}")

# Ensure data is loaded
if train_data.size == 0 or test_data.size == 0:
    raise ValueError("No data loaded. Please check the directory paths and structure.")


def one_hot_encode(labels, classes):
    one_hot_labels = np.zeros((len(labels), len(classes)))
    for i, label in enumerate(labels):
        one_hot_labels[i, classes.index(label)] = 1
    return one_hot_labels

train_labels = one_hot_encode(train_labels, gesture_names)
test_labels = one_hot_encode(test_labels, gesture_names)

# Define the CNN model
def create_cnn_model():
    model = Sequential()

    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(len(gesture_names), activation='softmax'))

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    return model

# Create the model
model = create_cnn_model()

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

# Train the model
epochs = 50
batch_size = 16

history = model.fit(
    datagen.flow(train_data, train_labels, batch_size=batch_size),
    steps_per_epoch=len(train_data) // batch_size,
    epochs=epochs,
    validation_data=(test_data, test_labels)
)

# Evaluate the model on the test data
loss, accuracy = model.evaluate(test_data, test_labels, verbose=0)
print(f'Test Accuracy: {accuracy * 100:.2f}%')

# Save the model
model.save('model/keras_model.h5')

# Plot training & validation accuracy values
plt.figure(figsize=(12, 6))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='upper left')
plt.show()

# Plot training & validation loss values
plt.figure(figsize=(12, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper left')
plt.show()
