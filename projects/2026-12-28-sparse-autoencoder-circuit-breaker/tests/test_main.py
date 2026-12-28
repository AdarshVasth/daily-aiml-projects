import torch
from src.main import SparseAutoencoder, CircuitBreakerEngine

def test_sparse_autoencoder_forward():
    d_in = 32
    d_sae = 128
    batch_size = 4
    sae = SparseAutoencoder(d_in, d_sae)
    x = torch.randn(batch_size, d_in)
    recon, latent = sae(x)
    assert recon.shape == (batch_size, d_in)
    assert latent.shape == (batch_size, d_sae)
    assert (latent >= 0).all() # ReLU constraint check

def test_circuit_breaker_intervention():
    d_in = 32
    d_sae = 128
    batch_size = 4
    sae = SparseAutoencoder(d_in, d_sae)
    breaker = CircuitBreakerEngine(sae, forbidden_feature_indices=[0, 1, 2])
    x = torch.randn(batch_size, d_in)
    safe_x = breaker.intercept(x)
    assert safe_x.shape == (batch_size, d_in)
