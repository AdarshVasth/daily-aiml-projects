# Epistemic Active RAG Router

A high-end, innovative AI/ML engineering project that implements epistemic uncertainty-aware routing for Retrieval-Augmented Generation (RAG). By quantifying model confidence through internal token entropy and latent state dispersion, this system dynamically decides whether a query can be answered parametrically or requires external retrieval augmentation.

## Architecture Overview

1. **Epistemic Uncertainty Estimator (`src/main.py`)**: Computes predictive entropy and variance over generated token distributions to isolate epistemic (model ignorance) from aleatoric uncertainty.
2. **Active Router (`src/main.py`)**: Thresholds epistemic uncertainty scores to dynamically route queries between direct generation (parametric mode) and retrieval-augmented execution (non-parametric mode).
3. **Evaluation Suite (`tests/test_main.py`)**: Validates uncertainty calibration, router precision, and end-to-end integration via pytest.

## Setup Instructions

```bash
pip install -r requirements.txt
```

## Usage Instructions

Run the main simulation pipeline:

```bash
python src/main.py
```

Run tests:

```bash
pytest
```
