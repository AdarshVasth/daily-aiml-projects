# Sparse Autoencoder Circuit Breaker

An innovative mechanistic interpretability project that trains Sparse Autoencoders (SAEs) on latent states of transformer models to detect, intercept, and mitigate harmful concept activations in real time during inference.

## Architecture
- **Latent Extractor**: Hooks into transformer intermediate layers to intercept residual stream states.
- **Sparse Autoencoder**: Maps dense representations to highly sparse, interpretable dictionaries of features.
- **Circuit Breaker Engine**: Identifies forbidden feature activations and projects them out or suppresses them before subsequent layers process the tokens.

## Setup & Usage
```bash
pip install -r requirements.txt
pytest
python src/main.py
```