# Timber XGBoost Demo

Compiling a trained XGBoost classifier to native C99 using [Timber](https://github.com/kossisoroyce/timber)
and serving it over a local HTTP API — with a measured latency comparison against standard Python inference.

## What This Does

1. Trains an XGBoost binary classifier on the breast cancer dataset available in sklearn
2. Saves the model as JSON
3. Compiles it to native C99 via `timber load`
4. Serves it at `localhost:11434` via `timber serve`
5. Benchmarks Python XGBoost vs Timber latency

## Results

| Runtime         | Avg Latency (single sample) |
|-----------------|-----------------------------|
| Python XGBoost  | ~650 µs                     |
| Timber (native) | ~2 µs                       |
| **Speedup**     | **~325×**                   |

> Measured on Apple M2 Pro, macOS. See `results/benchmark.md` for full methodology.

## Quick Start
```bash
# Recommended: conda
conda env create -f environment.yml
conda activate timber-xgboost

# Alternative: pip only
pip install -r requirements.txt

# Train the model and run Python benchmark
python train_model.py

# Load and serve with Timber
timber load models/cancer_model.json --name cancer-detector
timber serve cancer-detector

# Run a prediction (new terminal)
curl -s http://localhost:11434/api/predict \
  -H "Content-Type: application/json" \
  -d '{"model": "cancer-detector", "inputs": [[17.99, 10.38, ...]]}'
```

## Key Takeaway

Timber's AOT compilation approach removes the Python runtime entirely from the
inference hot path. For latency-sensitive applications (fraud detection, edge
devices, real-time scoring), this is a meaningful architectural option.

## Requirements

- Python 3.11
- macOS / Linux
- GCC or Clang (for Timber's C compilation step)
- Conda (recommended) or pip

[![Lint](https://github.com/yourusername/timber-xgboost-demo/actions/workflows/lint.yml/badge.svg)](https://github.com/yourusername/timber-xgboost-demo/actions/workflows/lint.yml)