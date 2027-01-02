import numpy as np
from pydantic import BaseModel
from typing import List, Dict, Any, Tuple

class QueryRequest(BaseModel):
    query: str
    context_candidates: List[str]

class RouterDecision(BaseModel):
    query: str
    epistemic_uncertainty: float体が: float
    routed_mode: str
    response: str

class EpistemicUncertaintyEstimator:
    def __init__(self, base_uncertainty: float = 0.2):
        self.base_uncertainty = base_uncertainty

    def estimate(self, query: str, logits: np.ndarray) -> float:
        # Compute softmax probabilities
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        
        # Compute predictive entropy: - sum(p * log(p))
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0)), axis=-1)
        mean_entropy = float(np.mean(entropy))
        
        # Inject query-length / semantic complexity penalty
        length_penalty = min(len(query.split()) * 0.01, 0.3)
        score = mean_entropy + length_penalty + self.base_uncertainty
        return float(np.clip(score, 0.0, 1.0))

class ActiveRAGRouter:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.estimator = EpistemicUncertaintyEstimator()

    def route_and_respond(self, req: QueryRequest, dummy_logits: np.ndarray) -> RouterDecision:
        uncertainty = self.estimator.estimate(req.query, dummy_logits)
        
        if uncertainty > self.threshold:
            mode = "RETRIEVAL_AUGMENTED"
            best_context = req.context_candidates[0] if req.context_candidates else "No context"
            response = f"[RAG Generated using context: '{best_context}'] Answer to: {req.query}"
        else:
            mode = "PARAMETRIC"
            response = f"[Parametric Generated] Answer to: {req.query}"
            
        return RouterDecision(
            query=req.query,
            epistemic_uncertainty=uncertainty,
            routed_mode=mode,
            response=response
        )

if __name__ == "__main__":
    router = ActiveRAGRouter(threshold=0.5)
    
    # Simulate high uncertainty query (complex / out-of-domain)
    logits_complex = np.array([[1.0, 1.1, 0.9, 1.05]])
    req1 = QueryRequest(
        query="What are the microeconomic impacts of quantum annealing algorithms on decentralized finance?",
        context_candidates=[
            "Quantum annealing optimizes portfolio allocations in decentralized liquidity pools.",
            "Standard macroeconomic models fail to capture quantum market dynamics."
        ]
    )
    res1 = router.route_and_respond(req1, logits_complex)
    print(f"Query 1 Decision: {res1.model_dump_json(indent=2)}")

    # Simulate low uncertainty query (simple / in-domain)
    logits_simple = np.array([[5.0, 0.1, 0.05, 0.01]])
    req2 = QueryRequest(
        query="What is the capital of France?",
        context_candidates=[
            "Paris is the capital and most populous city of France."
        ]
    )
    res2 = router.route_and_respond(req2, logits_simple)
    print(f"Query 2 Decision: {res2.model_dump_json(indent=2)}")
