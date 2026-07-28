import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# ============================================
# 1. LOAD DATASET
# ============================================

data = pd.read_csv("data/plant_disease_dataset.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# ============================================
# 2. SELECT FEATURES AND TARGET
# ============================================

X = data[[
    "temperature",
    "humidity",
    "rainfall",
    "soil_pH"
]]

y = data["disease_present"]


# ============================================
# 3. TRAIN / TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================
# 4. FEATURE SCALING
# ============================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================================
# 5. TEST DIFFERENT K VALUES
# ============================================

k_values = [1, 3, 5, 7, 9, 11, 13, 15]

accuracies = []

print("\nK VALUE TEST RESULTS")
print("====================")

for k in k_values:

    # Create KNN model
    knn = KNeighborsClassifier(n_neighbors=k)

    # Train model
    knn.fit(X_train_scaled, y_train)

    # Make prediction
    y_pred = knn.predict(X_test_scaled)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    accuracies.append(accuracy)

    print(f"K = {k}  |  Accuracy = {accuracy:.4f}")


# ============================================
# 6. FIND BEST K
# ============================================

best_index = accuracies.index(max(accuracies))

best_k = k_values[best_index]

best_accuracy = accuracies[best_index]

print("\n====================")
print("FINAL RESULT")
print("====================")

print("Best K:", best_k)

print("Best Accuracy:", f"{best_accuracy:.4f}")

print("Best Accuracy (%):", f"{best_accuracy * 100:.2f}%")


# ============================================
# 7. CREATE GRAPH
# ============================================

plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    accuracies,
    marker="o"
)

plt.xlabel("K Value")

plt.ylabel("Classification Accuracy")

plt.title("K Value vs Classification Accuracy")

plt.xticks(k_values)

plt.grid(True)

plt.tight_layout()

# Save graph
plt.savefig(
    "results/k_value_vs_accuracy.png",
    dpi=300
)

plt.show()

print("\nGraph saved successfully!")

print("Location: results/k_value_vs_accuracy.png")