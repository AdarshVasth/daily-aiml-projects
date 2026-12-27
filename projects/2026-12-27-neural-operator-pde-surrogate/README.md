# Neural Operator PDE Surrogate Pipeline

A high-end, production-grade implementation of a Fourier Neural Operator (FNO) surrogate pipeline for solving partial differential equations (PDEs) in continuous function spaces. This repository provides a complete workflow including random field data generation, a custom 1D/2D Fourier Neural Operator implementation using PyTorch, training loops, evaluation metrics, and comprehensive unit tests.

## Architecture Overview

1. **Data Generation**: Generates random continuous functions using Gaussian Random Fields (GRF) to simulate initial conditions or source terms for parametric PDEs (e.g., 1D Burgers or Transport equations).
2. **Fourier Neural Operator (FNO)**: Maps input function spaces to output function spaces independent of discretization resolution by parameterizing the integral kernel in the Fourier frequency domain.
3. **Training & Evaluation**: Optimizes network weights using $L_2$ relative error loss with AdamW and cosine annealing schedulers.

## Setup Instructions

```bash
pip install -r requirements.txt
```

## Usage Instructions

Run the main pipeline to generate synthetic data, train the FNO surrogate, and evaluate predictions:

```bash
python src/main.py
```

Run unit tests:
```bash
pytest tests/test_main.py
```
