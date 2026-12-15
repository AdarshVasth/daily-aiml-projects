# Mechanistic Interpretability LoRA Probe

A high-end, innovative Python engineering project that analyzes internal representations of Low-Rank Adaptation (LoRA) modules in Transformer models using probing classifiers.

## Architecture Overview
- **Model Loader**: Initializes a lightweight base Transformer and attaches a target LoRA layer.
- **Activation Extractor**: Hooks into internal layers to capture hidden states during forward passes.
- **Probe Trainer**: Trains logistic regression probes on extracted activations to measure factual or semantic encoding.
- **Evaluation Suite**: Calculates probing accuracy and latent space shift across fine-tuning steps.

## Setup Instructions
```bash
pip install -r requirements.txt
```

## Usage Instructions
Run the main pipeline:
```bash
python src/main.py
```

Run unit tests:
```bash
pytest tests/test_main.py
```