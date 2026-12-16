import pytest
from src.main import NeuroSymbolicPipeline, LogicRule, SyntheticSample

def test_pipeline_initialization():
    pipeline = NeuroSymbolicPipeline(rank=4)
    assert pipeline.rank == 4
    assert len(pipeline.samples) == 0

def test_synthetic_generation_and_filtering():
    pipeline = NeuroSymbolicPipeline(rank=8)
    raw_data = [
        {"premise": "X is true", "conclusion": "Y is true", "is_valid": True},
        {"premise": "Sky is green", "conclusion": "Grass is red", "is_valid": False}
    ]
    accepted = pipeline.generate_synthetic_data(raw_data)
    assert len(accepted) == 1
    assert accepted[0].rule.is_valid is True

def test_lora_simulation():
    pipeline = NeuroSymbolicPipeline(rank=8)
    pipeline.generate_synthetic_data([{"premise": "A", "conclusion": "B", "is_valid": True}])
    metrics = pipeline.simulate_lora_update()
    assert "adjusted_rank" in metrics
    assert "loss_delta" in metrics
    assert metrics["adjusted_rank"] == 8.0