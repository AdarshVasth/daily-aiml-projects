import torch
import pytest
from src.main import DeepOperatorBlock, SyntheticDataSynthesizer, BilevelNeuralOperatorSystem

def test_deep_operator_block():
    block = DeepOperatorBlock(branch_dim=8, trunk_dim=4, hidden_dim=16)
    b_in = torch.randn(5, 8)
    t_in = torch.randn(5, 4)
    out = block(b_in, t_in)
    assert out.shape == (5, 1)

def test_synthetic_data_synthesizer():
    synth = SyntheticDataSynthesizer(sample_dim=8, latent_dim=3)
    samples = synth.sample(10)
    assert samples.shape == (10, 8)

def test_bilevel_system():
    system = BilevelNeuralOperatorSystem(branch_dim=6, trunk_dim=3, latent_dim=2)
    trunk = torch.randn(8, 3)
    targets = torch.randn(8, 1)
    syn = system.synthesizer.sample(8)
    loss_in = system.inner_loop_step(syn, trunk, targets)
    assert loss_in.item() >= 0.0
    loss_out = system.outer_loop_step(trunk, targets, batch_size=8)
    assert loss_out.item() >= 0.0