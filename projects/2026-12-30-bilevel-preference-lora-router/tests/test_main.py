import numpy as np
from src.main import BilevelLoRARouter

def test_router_initialization():
    router = BilevelLoRARouter(input_dim=8, num_adapters=2, rank=2)
    assert router.router_weights.shape == (2, 8)
    assert len(router.adapters) == 2

def test_routing_probabilities():
    router = BilevelLoRARouter(input_dim=8, num_adapters=3, rank=2)
    x = np.ones(8)
    probs = router.route(x)
    assert np.isclose(np.sum(probs), 1.0)
    assert len(probs) == 3

def test_forward_pass():
    router = BilevelLoRARouter(input_dim=8, num_adapters=2, rank=2)
    x = np.random.randn(8)
    out, probs = router.forward(x)
    assert out.shape == (8,)
    assert probs.shape == (2,)

def test_bilevel_update():
    router = BilevelLoRARouter(input_dim=8, num_adapters=2, rank=2)
    x = np.random.randn(8)
    target = np.random.randn(8)
    initial_weights = router.router_weights.copy()
    router.bilevel_update(x, target, reward=0.5, lr=0.1)
    assert not np.array_equal(router.router_weights, initial_weights)
