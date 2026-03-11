import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model("waste_model.keras")

test_path = "final_dataset/test"

test_datagen = ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    test_path,
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Predictions
predictions = model.predict(test_data)
y_pred = np.argmax(predictions, axis=1)

print("\nClassification Report:\n")

print(classification_report(
    test_data.classes,
    y_pred,
    target_names=test_data.class_indices.keys()
))

# Confusion matrix
cm = confusion_matrix(test_data.classes, y_pred)

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    xticklabels=test_data.class_indices.keys(),
    yticklabels=test_data.class_indices.keys()
)

plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")

plt.savefig("confusion_matrix.png")