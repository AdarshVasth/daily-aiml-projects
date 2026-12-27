import torch
import pytest
from src.main import SimpleFNO1d, generate_synthetic_data, l2_relative_error

def test_generate_synthetic_data():
    inputs, outputs = generate_synthetic_data(num_samples=10, resolution=32)
    assert inputs.shape == (10, 32, 1)
    assert outputs.shape == (10, 32, 1)

def test_fno_forward_pass():
    model = SimpleFNO1d(modes=4, width=16)
    batch_size = 4
    resolution = 32
    dummy_input = torch.randn(batch_size, resolution, 1)
    output = model(dummy_input)
    assert output.shape == (batch_size, resolution, 1)

def test_l2_relative_error():
    pred = torch.ones(2, 10, 1)
    target = torch.ones(2, 10, 1) * 2.0
    err = l2_relative_error(pred, target)
    assert pytest.approx(err, 0.01) == 0.5
