import numpy as np

class BilevelLoRARouter:
    def __init__(self, input_dim: int, num_adapters: int, rank: int):
        self.input_dim = input_dim
        self.num_adapters = num_adapters
        self.rank = rank
        
        # Initialize router gate weights
        self.router_weights = np.random.randn(num_adapters, input_dim) * 0.1
        
        # Initialize adapter bank (A and B matrices for each adapter)
        self.adapters = [
            {
                'A': np.random.randn(rank, input_dim) * np.sqrt(2.0 / input_dim),
                'B': np.zeros((input_dim, rank))
            }
            for _ in range(num_adapters)
        ]

    def route(self, x: np.ndarray) -> np.ndarray:
        logits = np.dot(self.router_weights, x)
        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / np.sum(exp_logits)

    def forward(self, x: np.ndarray) -> tuple:
        router_probs = self.route(x)
        
        # Compute adapter contributions
        adapter_outputs = np.zeros_like(x)
        for i, adapter in enumerate(
            self[
                'adapters'
            ] if isinstance(self, dict) else self.adapters
        ):
            # Low-rank transformation: B * (A * x)
            lora_transform = np.dot(adapter['B'], np.dot(adapter['A'], x))
            adapter_outputs += router_probs[i] * lora_transform
            
        return adapter_outputs, router_probs

    def bilevel_update(self, x: np.ndarray, target: np.ndarray, reward: float, lr: float = 0.01):
        output, probs = self.forward(x)
        error = output - target
        
        # Upper-level router update guided by reward and task error
        grad_router = np.outer(probs * (1.0 - reward), x)
        self.router_weights -= lr * grad_router
        
        # Lower-level adapter update (PEFT weights)
        selected_adapter_idx = np.argmax(probs)
        adapter = self.adapters[selected_adapter_idx]
        
        grad_B = np.outer(error, np.dot(adapter['A'], x))
        grad_A = np.dot(adapter['B'].T, np.outer(error, x))
        
        adapter['B'] -= lr * grad_B
        adapter['A'] -= lr * grad_A

if __name__ == "__main__":
    np.random.seed(42)
    dim = 16
    router = BilevelLoRARouter(input_dim=dim, num_adapters=3, rank=4)
    
    sample_input = np.random.randn(dim)
    target_output = np.random.randn(dim)
    
    print("Initial Forward Pass:")
    out, probs = router.forward(sample_input)
    print(f"Router Probabilities: {probs}")
    print(f"Output Norm: {np.linalg.norm(out)}")
    
    router.bilevel_update(sample_input, target_output, reward=0.8, lr=0.01)
    print("Bilevel update executed successfully.")
