"""
train_model.py
--------------
Trains an XGBoost binary classifier on the breast cancer dataset,
evaluates it, saves it as JSON for Timber, and benchmarks Python
inference latency so you can compare against Timber's native speed.

Usage:
    python train_model.py

Requirements:
    pip install xgboost scikit-learn timber-compiler
"""

import time
import numpy as np
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ─────────────────────────────────────────────
# 1. Load dataset
# ─────────────────────────────────────────────
print("=" * 55)
print("  Timber XGBoost Quickstart")
print("=" * 55)

print("\n[1/5] Loading breast cancer dataset...")
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"      Train samples : {len(X_train)}")
print(f"      Test samples  : {len(X_test)}")
print(f"      Features      : {X.shape[1]}")

# ─────────────────────────────────────────────
# 2. Train model
# ─────────────────────────────────────────────
print("\n[2/5] Training XGBoost model...")
model = xgb.XGBClassifier(
    n_estimators=50,
    max_depth=4,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42,
    verbosity=0,
)
model.fit(X_train, y_train)
print("      Training complete.")

# ─────────────────────────────────────────────
# 3. Evaluate
# ─────────────────────────────────────────────
print("\n[3/5] Evaluating on test set...")
preds = model.predict(X_test)
accuracy = accuracy_score(y_test, preds)
print(f"      Accuracy: {accuracy:.4f}")
print()
print(classification_report(y_test, preds, target_names=["Malignant", "Benign"]))

# ─────────────────────────────────────────────
# 4. Save as JSON (required by Timber)
# ─────────────────────────────────────────────
MODEL_PATH = "cancer_model.json"
print(f"[4/5] Saving model to {MODEL_PATH}...")
model.get_booster().save_model(MODEL_PATH)
print(f"      Saved. Ready to load into Timber.")

# ─────────────────────────────────────────────
# 5. Python inference benchmark (baseline)
# ─────────────────────────────────────────────
print("\n[5/5] Benchmarking Python XGBoost inference latency...")
booster = xgb.Booster()
booster.load_model(MODEL_PATH)

# Use the first test sample as our benchmark input
sample_np = X_test[:1]
sample_dmatrix = xgb.DMatrix(sample_np)

WARMUP = 1_000
TIMED  = 10_000

# Warmup
for _ in range(WARMUP):
    booster.predict(sample_dmatrix)

# Timed run
start = time.perf_counter()
for _ in range(TIMED):
    booster.predict(sample_dmatrix)
elapsed = time.perf_counter() - start

avg_us = (elapsed / TIMED) * 1_000_000
print(f"      Warmup   : {WARMUP:,} iterations")
print(f"      Timed    : {TIMED:,} iterations")
print(f"      Avg latency (Python XGBoost): {avg_us:.2f} µs")

# ─────────────────────────────────────────────
# Done — print next steps
# ─────────────────────────────────────────────
print()
print("=" * 55)
print("  Next Steps — Load & Serve with Timber")
print("=" * 55)
print()
print("  1. Load the model into Timber:")
print(f"     timber load {MODEL_PATH} --name cancer-detector")
print()
print("  2. Serve it:")
print("     timber serve cancer-detector")
print()
print("  3. Run a prediction (new terminal):")
print("     curl -s http://localhost:11434/api/predict \\")
print("       -H 'Content-Type: application/json' \\")
print("       -d '{\"model\": \"cancer-detector\", \"inputs\": " + str(sample_np.tolist()) + "}'")
print()
print("  Compare Timber's latency (~2 µs) against the")
print(f"  Python baseline above ({avg_us:.1f} µs) for a real-world speedup figure.")
print()
