import torch
from src.main import ContrastiveManifoldRouter

def test_router_initialization():
    adapters = ["adapter_a", "adapter_b"]
    router = ContrastiveManifoldRouter(input_dim=64, latent_dim=32, adapter_names=adapters)
    assert router.input_dim == 64
    assert router.latent_dim == 32
    assert len(router.adapter_names) == 2

def test_router_forward_pass():
    adapters = ["adapter_a", "adapter_b", "adapter_c"]
    router = ContrastiveManifoldRouter(input_dim=64, latent_dim=32, adapter_names=adapters)
    
    x = torch.randn(1, 64)
    result = router(x)
    
    assert "selected_adapter" in result
    assert "confidence" in result
    assert "probabilities" in result
    assert result["selected_adapter"] in adapters
    assert 0.0 <= result["confidence"] <= 1.0
    assert sum(result["probabilities"].values()) ≈ 1.0
