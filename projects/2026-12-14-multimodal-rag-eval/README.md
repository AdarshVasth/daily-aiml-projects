# Multimodal RAG Evaluator

A high-end, innovative Python engineering project implementing an agentic evaluation pipeline for Multimodal Retrieval-Augmented Generation (RAG) systems. It assesses text-image cross-modal alignment, retrieval faithfulness, and answer relevance using structured telemetry and scoring heuristics.

## Architecture Overview
- **Retriever Simulator**: Simulates joint text-image document retrieval.
- **Generator Simulator**: Simulates vision-language model generation given retrieved context.
- **Agentic Evaluator**: Runs multi-faceted evaluation metrics (faithfulness, relevance, cross-modal alignment).

## Setup Instructions
```bash
pip install -r requirements.txt
```

## Usage Instructions
```bash
python src/main.py
```

## Running Tests
```bash
pytest tests/test_main.py
```