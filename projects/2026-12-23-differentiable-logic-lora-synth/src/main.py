import numpy as np
from typing import List, Dict, Tuple

class LoRAModule:
    def __init__(self, in_dim: int, out_dim: int, rank: int, scale: float = 1.0):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.scale = scale
        
        # Initialize LoRA weights: A is Gaussian, B is zero
        self.A = np.random.randn(rank, in_dim) * np.sqrt(2.0 / in_dim)
        self.B = np.zeros((out_dim, rank))
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        # x shape: (batch_size, in_dim)
        # delta = x @ A^T @ B^T * scale
        return (x @ self.A.T @ self.B.T) * self.scale
        
    def get_delta_weights(self) -> np.ndarray:
        return (self.B @ self.A) * self.scale

class DifferentiableLogicConstraint:
    def __init__(self, target_index: int, forbidden_indices: List[int]):
        self.target_index = target_index
        self.forbidden_indices = forbidden_indices
        
    def compute_penalty(self, outputs: np.ndarray) -> float:
        # Soft logical constraint: target activation should exceed forbidden activations
        probs = self._softmax(outputs)
        penalty = 0.0
        for f_idx in self.forbidden_indices:
            diff = probs[:, f_idx] - probs[:, self.target_index]
            penalty += np.mean(np.maximum(0.0, diff))
        return float(penalty)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

class LoRASynthesizer:
    def __init__(self, in_dim: int, out_dim: int, rank: int):
        self.lora = LoRAModule(in_dim, out_dim, rank)
        self.base_weights = np.random.randn(out_dim, in_dim) * 0.1
        
    def step(self, x: np.ndarray, constraint: DifferentiableLogicConstraint, lr: float = 0.01):
        # Forward pass
        base_out = x @ self.base_weights.T
        delta_out = self.lora.forward(x)
        outputs = base_out + delta_out
        
        # Compute symbolic penalty
        penalty = constraint.compute_penalty(outputs)
        
        # Numerical gradient approximation for demonstration
        eps = 1e-5
        grad_B = np.zeros_like(self.lora.B)
        for i in range(self.lora.B.shape[0]):
            for j in range(self.lora.B.shape[1]):
                self.lora.B[i, j] += eps
                p_plus = constraint.compute_penalty(x @ self.base_weights.T + self.lora.forward(x))
                self.lora.B[i, j] -= 2 * eps
                p_minus = constraint.compute_penalty(x @ self.base_weights.T + self.lora.forward(x))
                self.lora.B[i, j] += eps
                grad_B[i, j] = (p_plus - p_minus) / (2 * eps)
                
        # Gradient descent step on B matrix
        self.lora.B -= lr * grad_B
        return penalty

if __name__ == "__main__":
    np.random.seed(42)
    in_dim, out_dim, rank = 16, 10, 4
    synthesizer = LoRASynthesizer(in_dim, out_dim, rank)
    constraint = DifferentiableLogicConstraint(target_index=2, forbidden_indices=[5, 7])
    
    x_dummy = np.random.randn(8, in_dim)
    for epoch in range(5):
        penalty = synthesizer.step(x_dummy, constraint, lr=0.1)
        print(f"Epoch {epoch+1} - Logic Violation Penalty: {penalty:.4f}")
