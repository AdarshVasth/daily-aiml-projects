# Agentic Eval & Synthetic Guardrail Pipeline

An innovative, high-end MLOps pipeline for continuously generating complex red-teaming user scenarios using autonomous agentic loops, executing them against target LLMs, and automatically distilling hardened synthetic instruction-response pairs for alignment fine-tuning.

## Architecture Overview
1. **Agentic Red-Teamer (`src/main.py`)**: Uses a multi-turn adversarial prompt generation strategy to stress-test target models across safety and capability axes.
2. **Evaluator & Sanitizer**: Critiques target responses, assigning safety and utility scores.
3. **Dataset Synthesizer**: Compiles successful adversarial interactions into hardened preference datasets.

## Setup Instructions
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage
```bash
python src/main.py
```

## Running Tests
```bash
pytest tests/
```