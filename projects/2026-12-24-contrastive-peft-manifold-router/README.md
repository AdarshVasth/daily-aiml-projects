# Contrastive PEFT Manifold Router

A high-end, innovative system for dynamically routing incoming queries to specialized Parameter-Efficient Fine-Tuning (PEFT) adapters on a base language model using contrastive latent manifold embeddings. This approach maps both adapter capabilities and input queries into a shared contrastive metric space to achieve low-latency, zero-shot expert routing without requiring a secondary heavy classification model.

## Architecture Overview
- **Manifold Projector**: Projects base hidden states and query tokens into a shared low-dimensional hyperspherical manifold.
- **Contrastive Adapter Registry**: Maintains parameterized anchor embeddings for each registered PEFT adapter.
- **Dynamic Router**: Computes cosine similarities in the contrastive space to route execution paths to the optimal LoRA/PEFT module.

## Setup Instructions
```bash
pip install -r requirements.txt
```

## Usage
Run the main pipeline to demonstrate contrastive routing and adapter inference simulation:
```bash
python src/main.py
```

## Running Tests
```bash
pytest tests/
```