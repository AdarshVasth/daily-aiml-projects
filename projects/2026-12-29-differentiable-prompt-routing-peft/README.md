# Differentiable Prompt Routing PEFT

An innovative, high-end AI/ML engineering project that implements a differentiable routing mechanism for Low-Rank Adaptation (LoRA) modules. This system dynamically computes routing weights across multiple expert PEFT modules using a lightweight gating network, allowing token-level or prompt-level mixture-of-experts fine-tuning without discrete routing bottlenecks.

## Architecture

- **Gating Network**: A lightweight neural router that maps input embeddings to probability distributions over expert LoRA adapters.
- **Expert Modules**: Mock LoRA linear layers that simulate parameter-efficient adaptation.
- **Differentiable Router**: Combines expert outputs using soft routing probabilities, ensuring end-to-end backpropagation compatibility.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python src/main.py
```

## Testing

```bash
pytest tests/test_main.py
```