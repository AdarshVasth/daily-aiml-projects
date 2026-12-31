# Epistemic Uncertainty LoRA Router

An advanced, high-end AI/ML engineering project that dynamically routes incoming queries across an ensemble of specialized PEFT/LoRA adapters based on real-time Bayesian epistemic uncertainty estimation. By quantifying aleatoric and epistemic uncertainty via Monte Carlo dropout and activation variance, the router dispatches requests to domain-optimized experts or fallback mechanisms, ensuring robust production LLM inference.

## Architecture

- **Uncertainty Estimator**: Measures token-level predictive entropy and mutual information over adapter forward passes.
- **LoRA Router**: Multi-head routing network mapping input embeddings and uncertainty scores to expert weights.
- **Expert Pool**: Simulated PEFT adapter modules fine-tuned on distinct high-stakes domains (e.g., medical, legal, code).

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the main execution pipeline:

```bash
python src/main.py
```

Run tests:

```bash
pytest tests/test_main.py
```
