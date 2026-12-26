# Hyperbolic Manifold LoRA Router

A cutting-edge AI engineering project implementing a hyperbolic embedding space (Poincare ball model) to route requests dynamically across specialized Low-Rank Adaptation (LoRA) modules. Hierarchical taxonomy and power-law relationship distributions inherent in modern domain tasks are efficiently modeled in hyperbolic space.

## Architecture
- **Hyperbolic Geometry Engine**: Computes distance, Mobius addition, and exponential/logarithmic maps on the Poincare ball.
- **Router Network**: Maps incoming prompt embeddings into hyperbolic space and computes proximity scores against registered LoRA expert centroids.
- **Inference Engine**: Dynamically dispatches execution to selected LoRA modules based on confidence thresholds.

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