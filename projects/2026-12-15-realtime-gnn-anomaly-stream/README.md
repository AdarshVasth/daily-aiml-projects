# Real-Time Graph Neural Network Anomaly Detection Stream

An innovative, high-end production-grade Python framework for streaming anomaly detection on dynamic graph-structured data (e.g., financial transactions, API call dependencies, or user session graphs). It combines temporal graph neural networks with online sliding-window sampling and memory-efficient message passing to score streaming edge/node anomalies in milliseconds.

## Architecture Overview
- **Graph Stream Generator**: Simulates incoming dynamic entity relationships and transactional graphs.
- **Dynamic GNN Backbone**: Lightweight Graph Convolutional layers optimized for incremental streaming updates without full-graph retraining.
- **Anomaly Scoring Engine**: Computes reconstruction error and neighborhood deviation metrics to flag out-of-distribution graph patterns.
- **Test Suite**: Comprehensive unit tests using `pytest`.

## Setup Instructions
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage Instructions
Run the real-time anomaly detection simulation pipeline:
```bash
python src/main.py
```

Run the test suite:
```bash
pytest tests/
```