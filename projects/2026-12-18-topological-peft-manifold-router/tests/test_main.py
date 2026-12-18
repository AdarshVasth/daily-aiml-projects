import pytest
import numpy as np
import torch
from src.main import TopologicalManifoldExtractor, LoRAManifoldRouter, TopologicalPEFTEngine

def test_manifold_extractor():
    extractor = TopologicalManifoldExtractor(embedding_dim=32, n_neighbors=4)
    features = extractor.extract_features("Test query string")
    assert isinstance(features, np.ndarray)
    assert features.shape == (34,)

def test_router_model():
    model = LoRAManifoldRouter(input_dim=34, num_experts=3)
    dummy_input = torch.randn(1, 34)
    output = model(dummy_input)
    assert output.shape == (1, 3)
    assert pytest.approx(output.sum().item(), 1e-5) == 1.0

def test_peft_engine():
    engine = TopologicalPEFTEngine(num_experts=4)
    result = engine.route_query("Optimize database queries")
    assert "selected_expert" in result
    assert "confidence" in result
    assert "routing_distribution" in result
    assert len(result["routing_distribution"]) == 4
