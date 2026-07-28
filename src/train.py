import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/plant_disease_dataset.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

X = df[
    [
        "temperature",
        "humidity",
        "rainfall",
        "soil_pH",
    ]
]

y = df["disease_present"]


# ==========================================
# 3. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. CREATE KNN PIPELINE
# ==========================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=15))
])


# ==========================================
# 5. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("KNN model trained successfully!")


# ==========================================
# 6. TEST MODEL
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Test Accuracy:", accuracy)


# ==========================================
# 7. SAVE MODEL
# ==========================================

joblib.dump(model, "models/knn_model.pkl")

print("Model saved successfully!")