# Neural Spline Flow Synthetic PEFT Pipeline

An innovative, high-end MLOps architecture combining Normalizing Flows (Neural Spline Flows) with Parameter-Efficient Fine-Tuning (PEFT/LoRA) adapters to dynamically generate, validate, and optimize synthetic latent trajectories for domain-specific language tasks.

## Architecture Overview
1. **Latent Representation**: Extract embedding representations from input text using lightweight encoders.
2. **Normalizing Flow (Neural Spline)**: Transform base distributions into complex target densities using monotonic rational-quadratic splines.
3. **Synthetic Generator**: Sample high-fidelity synthetic representations in the latent space and invert through the flow.
4. **PEFT Optimizer**: Fine-tune downstream LoRA adapter weights on the augmented synthetic dataset.

## Setup Instructions
```bash
pip install -r requirements.txt
```

## Usage
Run the end-to-end synthetic pipeline:
```bash
python src/main.py
```

Run unit tests:
```bash
pytest tests/test_main.py
```