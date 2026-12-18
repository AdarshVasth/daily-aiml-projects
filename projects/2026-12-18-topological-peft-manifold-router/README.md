# Topological PEFT Manifold Router

An innovative, high-end AI/ML system that dynamically routes incoming inference queries across a bank of specialized Parameter-Efficient Fine-Tuning (PEFT) LoRA adapters based on persistent homology and topological manifold geometry of latent representations.

## Architecture Overview

1. **Task Space Embedding**: Incoming prompts are embedded using a lightweight sentence transformer.
2. **Persistent Homology Computation**: Vietoris-Rips filtration is approximated on local neighborhood manifolds to extract topological features (Betti numbers, persistence entropy).
3. **Manifold Routing Engine**: A dual-head router predicts both the optimal LoRA adapter subspace and uncertainty scores.
4. **Dynamic Adapter Dispatch**: Executes inference against the selected LoRA expert module with zero-copy state switching.

## Setup and Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the main pipeline simulation:
```bash
python src/main.py
```

Run unit tests:
```bash
pytest tests/test_main.py
```