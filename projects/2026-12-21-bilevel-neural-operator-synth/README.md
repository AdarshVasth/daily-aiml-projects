# Bilevel Neural Operator Synthetic Data Pipeline

A high-end, innovative Python project featuring a Bilevel Neural Operator framework for learning parameter-to-solution mappings on function spaces, integrated with active synthetic data generation and manifold validation.

## Architecture Overview
- **Neural Operator Core**: Implements Fourier Neural Operator (FNO) blocks and Deep Operator Networks (DeepONet) approximations for infinite-dimensional operator learning.
- **Bilevel Optimization**: Outer loop optimizes synthetic data distribution parameters to maximize downstream generalization, while inner loop fits operator parameters.
- **Synthetic Data Synthesizer**: Generates parameterized PDE/integral equation fields with adaptive uncertainty sampling.
- **Manifold Validation**: Computes Wasserstein distance and spectral norm bounds to verify synthetic data fidelity.

## Setup Instructions
```bash
pip install -r requirements.txt
```

## Usage
```bash
python src/main.py
```

## Running Tests
```bash
pytest
```