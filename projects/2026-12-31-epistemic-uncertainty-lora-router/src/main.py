import numpy as np
from typing import List, Dict, Tuple

class EpistemicUncertaintyRouter:
    def __init__(self, num_experts: int = 3, embedding_dim: int = 16):
        self.num_experts = num_experts
        self.embedding_dim = embedding_dim
        np.random.seed(42)
        # Initialize router weights and expert projection matrices
        self.router_weights = np.random.randn(embedding_dim + 1, num_experts) * 0.1
        self.expert_biases = np.zeros(num_experts)

    def _compute_epistemic_uncertainty(self, hidden_states: np.ndarray) -> float:
        # Simulate Monte Carlo forward passes to calculate predictive variance
        mc_samples = 10
        perturbations = np.random.normal(0, 0.05, size=(mc_samples, *hidden_states.shape))
        simulated_outputs = []
        for p in perturbations:
            sample_out = np.tanh(hidden_states + p) @ np.random.randn(hidden_states.shape[-1], 1)
            simulated_outputs.append(sample_out)
        
        simulated_outputs = np.array(simulated_outputs)
        variance = np.var(simulated_outputs, axis=0).mean()
        return float(variance)

    def route_query(self, query_embedding: np.ndarray) -> Dict[str, any]:
        uncertainty = self._compute_epistemic_uncertainty(query_embedding)
        
        # Concatenate query embedding with uncertainty score for routing
        router_input = np.append(query_embedding, uncertainty)
        logits = router_input @ self.router_weights + self.expert_biases
        
        # Softmax over expert scores
        exp_logits = np.exp(logits - np.max(logits))
        routing_weights = exp_logits / np.sum(exp_logits)
        
        selected_expert = int(np.argmax(routing_weights))
        
        # Trigger fallback if epistemic uncertainty exceeds critical threshold
        fallback_triggered = uncertainty > 0.025
        
        return {
            "selected_expert": selected_expert,
            "routing_weights": routing_weights.tolist(),
            "epistemic_uncertainty": uncertainty,
            "fallback_triggered": fallback_triggered
        }

def main():
    router = EpistemicUncertaintyRouter(num_experts=3, embedding_dim=16)
    sample_queries = [
        np.random.randn(16),
        np.random.randn(16) + 1.5,
        np.random.randn(16) - 1.0
    ]
    
    for idx, q in enumerate(sample_queries):
        result = router.route_query(q)
        print(f"Query {idx+1} Routing Result: {result}")

if __name__ == "__main__":
    main()
