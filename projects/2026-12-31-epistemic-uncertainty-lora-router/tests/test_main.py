import numpy as np
from src.main import EpistemicUncertaintyRouter

def test_router_initialization():
    router = EpistemicUncertaintyRouter(num_experts=3, embedding_dim=16)
    assert router.num_experts == 3
    assert router.embedding_dim == 16
    assert router.router_weights.shape == (17, 3)

def test_route_query_output_structure():
    router = EpistemicUncertaintyRouter(num_experts=2, embedding_dim=8)
    query = np.random.randn(8)
    result = router.route_query(query)
    
    assert "selected_expert" in result
    assert "routing_weights" in result
    assert "epistemic_uncertainty" in result
    assert "fallback_triggered" in result
    assert len(result["routing_weights"]) == 2
    assert isinstance(result["fallback_triggered"], bool)
