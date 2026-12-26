import numpy as np
from typing import List, Dict, Tuple

class PoincareBall:
    def __init__(self, c: float = 1.0, eps: float = 1e-5):
        self.c = c
        self.eps = eps
        self.sqrt_c = np.sqrt(c)

    def clip(self, x: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        max_norm = (1.0 - self.eps) / self.sqrt_c
        cond = norm >= max_norm
        return np.where(cond, x * max_norm / (norm + self.eps), x)

    def mobius_addition(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x2 = np.sum(x**2, axis=-1, keepdims=True)
        y2 = np.sum(y**2, axis=-1, keepdims=True)
        xy = np.sum(x * y, axis=-1, keepdims=True)
        num = (1 + 2 * self.c * xy + self.c * y2) * x + (1 - self.c * x2) * y
        denom = 1 + 2 * self.c * xy + (self.c**2) * x2 * y2
        return self.clip(num / (denom + self.eps))

    def distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        sqrt_c = self.sqrt_c
        diff = self.mobius_addition(-x, y)
        diff_norm = np.linalg.norm(diff, axis=-1)
        return (2.0 / sqrt_c) * np.arctanh(sqrt_c * diff_norm)

class HyperbolicLoRARouter:
    def __init__(self, dim: int, c: float = 1.0):
        self.dim = dim
        self.manifold = PoincareBall(c=c)
        self.experts: Dict[str, np.ndarray] = {}

    def register_expert(self, name: str, centroid: np.ndarray):
        self.experts[name] = self.manifold.clip(centroid)

    def route(self, query_embedding: np.ndarray) -> List[Tuple[str, float]]:
        query = self.manifold.clip(query_embedding)
        distances = {}
        for name, centroid in self.experts.items():
            dist = self.manifold.distance(query, centroid)
            distances[name] = float(dist)
        
        # Convert distance to similarity scores using softmax over negative distances
        names = list(distances.keys())
        dists = np.array([distances[n] for n in names])
        exp_scores = np.exp(-dists)
        probs = exp_scores / np.sum(exp_scores)
        
        ranked = sorted(zip(names, probs), key=lambda x: x[1], reverse=True)
        return [(n, float(p)) for n, p in ranked]

if __name__ == "__main__":
    np.random.seed(42)
    dim = 16
    router = HyperbolicLoRARouter(dim=dim)
    
    router.register_expert("medical_lora", np.random.randn(dim) * 0.1)
    router.register_expert("code_lora", np.random.randn(dim) * 0.1 + 0.2)
    router.register_expert("legal_lora", np.random.randn(dim) * 0.1 - 0.2)
    
    sample_query = np.random.randn(dim) * 0.1 + 0.05
    routes = router.route(sample_query)
    
    print("Hyperbolic LoRA Routing Results:")
    for expert, score in routes:
        print(f"Expert: {expert} | Confidence: {score:.4f}")
