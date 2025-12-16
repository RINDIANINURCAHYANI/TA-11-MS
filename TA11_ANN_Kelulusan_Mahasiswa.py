# =========================================
# PERANCANGAN ANN (MLP) UNTUK KLASIFIKASI
# KELULUSAN MAHASISWA - TANPA TENSORFLOW
# =========================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.neural_network import MLPClassifier

np.random.seed(42)

# =========================================
# 1. LOAD DATASET
# =========================================
data = pd.read_csv("student_data.csv")
print(data.head())
print(data.info())

# =========================================
# 2. MEMBUAT TARGET KELULUSAN
# Lulus jika nilai akhir (G3) >= 10
# =========================================
if "G3" not in data.columns:
    raise ValueError("Kolom 'G3' tidak ditemukan di dataset. Cek nama kolom di student_data.csv")

data["Graduated"] = (data["G3"] >= 10).astype(int)
data = data.drop(columns=["G3"])

# =========================================
# 3. HANDLE MISSING VALUE
# =========================================
for col in data.columns:
    if data[col].dtype == "object":
        data[col] = data[col].fillna(data[col].mode()[0])
    else:
        data[col] = data[col].fillna(data[col].median())

# =========================================
# 4. ENCODING DATA KATEGORIK
# =========================================
X = data.drop(columns=["Graduated"])
y = data["Graduated"]

X = pd.get_dummies(X, drop_first=True)

# =========================================
# 5. TRAIN TEST SPLIT
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================================
# 6. FEATURE SCALING
# =========================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================
# 7. MODEL ANN (MLPClassifier)
# =========================================
mlp = MLPClassifier(
    hidden_layer_sizes=(32, 16, 8),
    activation="relu",
    solver="adam",
    batch_size=32,
    learning_rate_init=0.001,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=15,
    random_state=42
)

mlp.fit(X_train_scaled, y_train)

# =========================================
# 8. EVALUASI MODEL
# =========================================
y_pred = mlp.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=["Tidak Lulus", "Lulus"]))

# =========================================
# 9. CONFUSION MATRIX
# =========================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Tidak Lulus", "Lulus"],
    yticklabels=["Tidak Lulus", "Lulus"]
)
plt.title("Confusion Matrix - Kelulusan Mahasiswa")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()
plt.show()

# =========================================
# 10. (OPSIONAL) KURVA LOSS PER ITERASI (SKLEARN)
# =========================================
if hasattr(mlp, "loss_curve_"):
    plt.figure(figsize=(7, 4))
    plt.plot(mlp.loss_curve_)
    plt.title("Loss Curve (Training)")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
