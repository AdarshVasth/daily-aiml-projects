import torch
from src.main import ManifoldAdapterRouter

def test_manifold_router_shapes():
    input_dim = 32
    num_adapters = 3
    rank = 8
    batch_size = 4
    
    router = ManifoldAdapterRouter(input_dim=input_dim, num_adapters=num_adapters, rank=rank)
    x = torch.randn(batch_size, input_dim)
    
    output, weights = router(x)
    
    assert output.shape == (batch_size, input_dim)
    assert weights.shape == (batch_size, num_adapters)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size), atol=1e-5)
