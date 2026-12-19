# Diffusion-Assisted Active Synthetic Data Pipeline

An innovative, high-end MLOps pipeline that combines iterative active learning uncertainty sampling with lightweight conditional latent diffusion modeling to dynamically generate, filter, and validate synthetic training data for edge-case machine learning tasks.

## Architecture Overview

1. **Uncertainty Estimator**: Evaluates incoming data batches or candidate points using entropy and variance across ensemble predictions.
2. **Active Sampler**: Selects high-entropy regions where the current model is uncertain.
3. **Latent Diffusion Generator**: Conditioned on prompt embeddings representing rare states, synthesizes novel high-fidelity feature instances.
4. **Quality & Safety Validator**: Runs structural checks and out-of-distribution (OOD) distance verification against known manifold bounds.
5. **Main Orchestrator**: Coordinates generation loops and updates training pools.

## Setup Instructions

```bash
pip install -r requirements.txt
```

## Usage Instructions

Run the pipeline simulation and evaluation:

```bash
python src/main.py
```

Run tests via pytest:

```bash
pytest tests/test_main.py
```