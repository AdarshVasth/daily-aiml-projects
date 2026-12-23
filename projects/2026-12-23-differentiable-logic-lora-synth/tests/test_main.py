import numpy as np
from src.main import LoRAModule, DifferentiableLogicConstraint, LoRASynthesizer

def test_lora_shape():
    lora = LoRAModule(in_dim=8, out_dim=4, rank=2)
    x = np.random.randn(5, 8)
    out = lora.forward(x)
    assert out.shape == (5, 4)

def test_constraint_penalty():
    constraint = DifferentiableLogicConstraint(target_index=0, forbidden_indices=[1])
    # logits where target is much smaller than forbidden -> high penalty
    logits = np.array([[0.0, 5.0, 1.0]])
    penalty = constraint.compute_penalty(logits)
    assert penalty > 0.0

def test_synthesizer_step():
    np.random.seed(0)
    synthesizer = LoRASynthesizer(in_dim=8, out_dim=5, rank=2)
    constraint = DifferentiableLogicConstraint(target_index=0, forbidden_indices=[1, 2])
    x = np.random.randn(4, 8)
    initial_penalty = constraint.compute_penalty(x @ synthesizer.base_weights.T + synthesizer.lora.forward(x))
    penalty = synthesizer.step(x, constraint, lr=0.01)
    assert isinstance(penalty, float)
