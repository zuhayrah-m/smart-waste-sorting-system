import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# Image dimensions
img_height, img_width = 180, 180
batch_size = 32

# Paths
train_dir = "dataset/train"
val_dir = "dataset/validation"
test_dir = "dataset/test"

# Data preprocessing
datagen = ImageDataGenerator(rescale=1./255)

train_generator = datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

val_generator = datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

test_generator = datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# Load trained model
model = load_model('recycle_classifier_final.keras')

# Evaluate and print accuracies and losses
train_loss, train_acc = model.evaluate(train_generator, verbose=1)
val_loss, val_acc = model.evaluate(val_generator, verbose=1)
test_loss, test_acc = model.evaluate(test_generator, verbose=1)

# Print metrics
print(f"\nMetrics Summary:")
print(f"----------------------------")
print(f"Train Accuracy:     {train_acc * 100:.2f}%")
print(f"Validation Accuracy:{val_acc * 100:.2f}%")
print(f"Test Accuracy:      {test_acc * 100:.2f}%\n")

print(f"Train Loss:         {train_loss:.4f}")
print(f"Validation Loss:    {val_loss:.4f}")
print(f"Test Loss:          {test_loss:.4f}")
print(f"----------------------------")

# Metrics for plotting
accuracies = [train_acc, val_acc, test_acc]
losses = [train_loss, val_loss, test_loss]
labels = ['Train', 'Validation', 'Test']

# Plot Accuracy
plt.figure(figsize=(8, 5))
plt.bar(labels, accuracies, color=['#4CAF50', '#2196F3', '#FF9800'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center', fontsize=10)
plt.show()

# Plot Loss
plt.figure(figsize=(8, 5))
plt.bar(labels, losses, color=['#F44336', '#3F51B5', '#FFC107'])
plt.title('Model Loss')
plt.ylabel('Loss')
for i, v in enumerate(losses):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center', fontsize=10)
plt.show()
