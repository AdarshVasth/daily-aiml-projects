import numpy as np
import pytest
from src.main import PoincareBall, HyperbolicLoRARouter

def test_poincare_distance_self():
    ball = PoincareBall(c=1.0)
    x = np.array([0.1, -0.2, 0.0])
    dist = ball.distance(x, x)
    assert np.isclose(dist[0], 0.0, atol=1e-4)

def test_router_registration_and_routing():
    dim = 8
    router = HyperbolicLoRARouter(dim=dim)
    router.register_expert("expert_a", np.zeros(dim))
    router.register_expert("expert_b", np.ones(dim) * 0.5)
    
    query = np.zeros(dim)
    routes = router.route(query)
    
    assert len(routes) == 2
    assert routes[0][0] == "expert_a"
    assert routes[0][1] > routes[1][1]
    assert np.isclose(sum(score for _, score in routes), 1.0)
