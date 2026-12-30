# Bilevel Preference LoRA Router

A cutting-edge PEFT (Parameter-Efficient Fine-Tuning) and Mixture-of-Adapters architecture featuring bilevel optimization for adaptive LoRA module routing based on preference-aligned reward shaping.

## Architecture Overview
- **LoRA Adapter Bank**: Multiple lightweight rank-decomposition matrices specializing in distinct task distributions.
- **Bilevel Routing Gate**: Upper-level optimization routes queries to adapters while lower-level optimization fine-tunes adapter parameters based on online feedback rewards.
- **Inference Pipeline**: Zero-overhead routing simulation with confidence scoring and fallback routing.

## Setup Instructions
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