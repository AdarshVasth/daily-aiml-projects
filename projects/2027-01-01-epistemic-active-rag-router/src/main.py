import numpy as np
from typing import List, Dict, Any

class EpistemicRAGRouter:
    def __init__(self, uncertainty_threshold: float = 0.5):
        self.uncertainty_threshold = uncertainty_threshold

    def estimate_uncertainty(self, logits: List[float]) -> float:
        probs = np.exp(logits) / np.sum(np.exp(logits))
        entropy = -np.sum(probs * np.log(probs + 1e-9))
        normalized_entropy = entropy / np.log(len(logits) + 1e-9)
        return float(normalized_entropy)

    def route(self, query: str, context_docs: List[str], logits: List[float]) -> Dict[str, Any]:
        uncertainty = self.estimate_uncertainty(logits)
        if uncertainty < 0.2:
            strategy = "direct_generation"
        elif uncertainty < self.uncertainty_threshold:
            strategy = "standard_rag"
        else:
            strategy = "agentic_multi_step_retrieval"
            
        return {
            "query": query,
            "epistemic_uncertainty": uncertainty,
            "selected_strategy": strategy,
            "retrieved_docs_count": len(context_docs)
        }

if __name__ == "__main__":
    router = EpistemicRAGRouter()
    res = router.route("Explain quantum gravity", ["Doc A", "Doc B"], [1.2, 0.5, 0.1])
    print(res)