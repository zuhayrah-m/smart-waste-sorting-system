import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# Image dimensions and settings
img_height, img_width = 180, 180
batch_size = 32
epochs = 40

# Paths
train_dir = "dataset/train"
val_dir = "dataset/validation"
test_dir = "dataset/test"

# Data Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

# Data generators
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

# Load existing model
old_model = load_model("recycle_classifier.keras")
print("Loaded existing model.")

# Recreate the same architecture with added Dropout
new_model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(img_height, img_width, 3)),
    MaxPooling2D(),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),  # Dropout added here
    Dense(5, activation='softmax')
])

# Compile new model
new_model.compile(optimizer=Adam(),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

# Transfer weights where compatible
for new_layer, old_layer in zip(new_model.layers, old_model.layers):
    try:
        new_layer.set_weights(old_layer.get_weights())
        print(f"Weights copied for layer: {new_layer.name}")
    except:
        print(f"Skipped weights for layer: {new_layer.name}")

# Retrain the new model
history = new_model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator
)

# Save updated model
new_model.save("recycle_classifier_final.keras")
print("New model retrained and saved successfully.")

# Evaluate on test data
test_loss, test_acc = new_model.evaluate(test_generator)
print(f"Test accuracy: {test_acc * 100:.2f}%")

# Plot Accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Plot Loss
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
