import pytest
from src.main import EpistemicRAGRouter

def test_uncertainty_estimation():
    router = EpistemicRAGRouter()
    uncertainty = router.estimate_uncertainty([2.0, 2.0, 2.0])
    assert 0.0 <= uncertainty <= 1.0

def test_routing_logic():
    router = EpistemicRAGRouter(uncertainty_threshold=0.6)
    res = router.route("Test query", ["Doc 1"], [5.0, 0.1])
    assert res["selected_strategy"] in ["direct_generation", "standard_rag", "agentic_multi_step_retrieval"]
