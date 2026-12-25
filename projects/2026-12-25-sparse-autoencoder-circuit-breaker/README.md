# Sparse Autoencoder Circuit Breaker

An innovative mechanistic interpretability and safety system leveraging Sparse Autoencoders (SAEs) to monitor internal activations of transformer models, detect emergent deceptive reasoning or hazardous semantic shifts, and trigger real-time mitigation circuits.

## Architecture Overview
- **Activation Hooking**: Hooks into model transformer layers to capture hidden states.
- **Sparse Autoencoder (SAE)**: Projects dense activations into an overcomplete, highly sparse latent dictionary to isolate interpretable feature directions.
- **Circuit Breaker Engine**: Scores latent activations against safety thresholds, identifying anomalous or malicious concept activations.
- **Mitigation Hook**: Dynamically steers or suppresses hidden states in real-time before token generation occurs.

## Setup Instructions
```bash
pip install -r requirements.txt
```

## Usage
Run the main orchestration script:
```bash
python src/main.py
```

Run unit tests:
```bash
pytest tests/test_main.py
```