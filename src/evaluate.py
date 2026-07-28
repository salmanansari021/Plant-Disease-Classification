import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# Load dataset
df = pd.read_csv("data/plant_disease_dataset.csv")


# Features
X = df[
    [
        "temperature",
        "humidity",
        "rainfall",
        "soil_pH",
    ]
]

# Target
y = df["disease_present"]


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Load trained model
model = joblib.load("models/knn_model.pkl")


# Prediction
y_pred = model.predict(X_test)


# Metrics
print("\nModel Evaluation")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("Precision:",
      precision_score(
          y_test,
          y_pred,
          average="weighted"
      ))

print("Recall:",
      recall_score(
          y_test,
          y_pred,
          average="weighted"
      ))

print("F1 Score:",
      f1_score(
          y_test,
          y_pred,
          average="weighted"
      ))


# Classification Report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred
    )
)


# Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("KNN Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig(
    "results/confusion_matrix.png"
)

plt.show()