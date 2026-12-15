import torch
import numpy as np
from src.main import SimpleTransformerBlock, ActivationProbePipeline

def test_transformer_block():
    d_model = 8
    block = SimpleTransformerBlock(d_model)
    x = torch.randn(2, 4, d_model)
    out = block(x)
    assert out.shape == (2, 4, d_model)

def test_activation_extraction():
    d_model = 8
    pipeline = ActivationProbePipeline(d_model=d_model)
    X = torch.randn(3, 5, d_model)
    activations = pipeline.run_inference_and_extract(X)
    assert activations.shape == (3, 5, d_model)

def test_probe_training():
    d_model = 8
    pipeline = ActivationProbePipeline(d_model=d_model)
    X = torch.randn(4, 3, d_model)
    labels = np.array([0, 1, 0, 1])
    activations = pipeline.run_inference_and_extract(X)
    probe, accuracy = pipeline.train_probe(activations, labels)
    assert 0.0 <= accuracy <= 1.0
    assert probe is not None