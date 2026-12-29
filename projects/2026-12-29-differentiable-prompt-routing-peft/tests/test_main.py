import torch
import pytest
from src.main import DifferentiablePromptRouter, MockLoRAExpert

def test_mock_lora_expert():
    expert = MockLoRAExpert(10, 10, rank=2)
    x = torch.randn(3, 10)
    out = expert(x)
    assert out.shape == (3, 10)

def test_differentiable_prompt_router():
    router = DifferentiablePromptRouter(in_features=8, num_experts=3, rank=2)
    x = torch.randn(2, 4, 8)
    output, weights = router(x)
    assert output.shape == (2, 4, 8)
    assert weights.shape == (2, 1, 1, 3)
    
    # Test gradient flow
    loss = output.sum()
    loss.backward()
    assert router.gate.weight.grad is not None
