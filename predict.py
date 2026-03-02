"""
predict.py
----------
Sends a single prediction request to a running Timber server.

Usage:
    python predict.py --features 17.99 10.38 122.8 ...  (30 values)
    python predict.py --random   (uses a random sample from the test set)
"""

import argparse
import json
import urllib.request
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

TIMBER_URL = "http://localhost:11434/api/predict"
MODEL_NAME = "cancer-detector"
LABELS = {0: "Malignant", 1: "Benign"}


def predict(features: list[float]) -> dict:
    payload = json.dumps({
        "model": MODEL_NAME,
        "inputs": [features]
    }).encode()

    req = urllib.request.Request(
        TIMBER_URL,
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--features", nargs=30, type=float, metavar="F",
                       help="30 feature values")
    group.add_argument("--random", action="store_true",
                       help="Use a random sample from the test set")
    args = parser.parse_args()

    if args.random:
        X, y = load_breast_cancer(return_X_y=True)
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        idx = np.random.randint(len(X_test))
        features = X_test[idx].tolist()
        true_label = LABELS[y_test[idx]]
        print(f"True label: {true_label}")
    else:
        features = args.features

    result = predict(features)
    print(f"Timber prediction: {result}")


if __name__ == "__main__":
    main()