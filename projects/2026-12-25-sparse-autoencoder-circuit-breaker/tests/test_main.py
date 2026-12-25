import torch
import pytest
from src.main import SAEConfig, SparseAutoencoder, CircuitBreakerEngine

def test_sae_shapes():
    config = SAEConfig(d_in=32, d_sae=128)
    sae = SparseAutoencoder(config)
    x = torch.randn(4, 32)
    recon, latent = sae(x)
    assert recon.shape == (4, 32)
    assert latent.shape == (4, 128)

def test_circuit_breaker_trigger():
    config = SAEConfig(d_in=32, d_sae=128)
    sae = SparseAutoencoder(config)
    engine = CircuitBreakerEngine(sae, hazardous_features=[10], threshold=0.5)
    
    # Force high activation on feature 10
    x = torch.zeros(1, 32)
    with torch.no_grad():
        sae.b_enc[10] += 10.0
        
    _, triggered, violations = engine.inspect_and_mitigate(x)
    assert triggered is True
    assert 10 in violations

def test_circuit_breaker_no_trigger():
    config = SAEConfig(d_in=32, d_sae=128)
    sae = SparseAutoencoder(config)
    engine = CircuitBreakerEngine(sae, hazardous_features=[10], threshold=50.0)
    
    x = torch.zeros(1, 32)
    _, triggered, violations = engine.inspect_and_mitigate(x)
    assert triggered is False
    assert len(violations) == 0