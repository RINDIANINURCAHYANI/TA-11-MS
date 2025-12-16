import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # aman untuk server tanpa display
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, url_for

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

app = Flask(__name__)

DATA_PATH = "student_data.csv"

# =========================
# 1) LOAD DATASET
# =========================
df = pd.read_csv(DATA_PATH)

# Target: Lulus jika G3 >= 10
if "G3" not in df.columns:
    raise ValueError("Kolom 'G3' tidak ditemukan di dataset.")

df["Graduated"] = (df["G3"] >= 10).astype(int)

# Fitur yang akan diinput dari web
FEATURES = ["studytime", "absences", "G1", "G2", "failures"]

missing_cols = [c for c in FEATURES + ["G3", "Graduated"] if c not in df.columns]
if missing_cols:
    raise ValueError(f"Kolom tidak ditemukan di dataset: {missing_cols}")

data = df[FEATURES + ["Graduated"]].copy()

# Handle missing
for col in FEATURES:
    data[col] = data[col].fillna(data[col].median())

X = data[FEATURES].astype(float)
y = data["Graduated"].astype(int)

# Split untuk evaluasi singkat (akurasi header)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# 2) BUILD + TRAIN ANN (sklearn MLP)
# =========================
model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=20,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# Evaluasi
y_pred_test = model.predict(X_test_scaled)
test_acc = float(accuracy_score(y_test, y_pred_test))

# Folder output gambar
GEN_DIR = os.path.join("static", "generated")
os.makedirs(GEN_DIR, exist_ok=True)

def make_prob_plot(prob_percent: float) -> str:
    fig = plt.figure(figsize=(7, 3.5))
    ax = fig.add_subplot(111)

    ax.barh(["Probabilitas Lulus"], [prob_percent])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Persentase (%)")
    ax.set_title("Visualisasi Probabilitas Kelulusan")

    ax.text(min(prob_percent + 1, 98), 0, f"{prob_percent:.2f}%", va="center")

    fig.tight_layout()
    fname = f"prob_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
    fpath = os.path.join(GEN_DIR, fname)
    fig.savefig(fpath, dpi=150)
    plt.close(fig)
    return fname

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    badge = None
    img_url = None
    form_values = {k: "" for k in FEATURES}

    if request.method == "POST":
        try:
            for k in FEATURES:
                form_values[k] = request.form.get(k, "").strip()

            input_data = np.array([[
                float(form_values["studytime"]),
                float(form_values["absences"]),
                float(form_values["G1"]),
                float(form_values["G2"]),
                float(form_values["failures"])
            ]], dtype=float)

            input_scaled = scaler.transform(input_data)

            # sklearn: probabilitas dari predict_proba
            prob = float(model.predict_proba(input_scaled)[0][1])
            probability = round(prob * 100, 2)

            if prob >= 0.5:
                prediction = "LULUS"
                badge = "good"
            else:
                prediction = "TIDAK LULUS"
                badge = "bad"

            fname = make_prob_plot(probability)
            img_url = url_for("static", filename=f"generated/{fname}")

        except Exception:
            prediction = "INPUT TIDAK VALID"
            badge = "warn"
            probability = None
            img_url = None

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        badge=badge,
        img_url=img_url,
        acc=round(test_acc * 100, 2),
        form_values=form_values
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
