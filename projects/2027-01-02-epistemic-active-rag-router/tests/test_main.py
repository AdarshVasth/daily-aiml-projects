import pytest
import numpy as np
from src.main import ActiveRAGRouter, QueryRequest, EpistemicUncertaintyEstimator

def test_uncertainty_estimator():
    estimator = EpistemicUncertaintyEstimator(base_uncertainty=0.1)
    logits = np.array([[2.0, 2.0, 2.0, 2.0]]) # High entropy / uncertainty
    score = estimator.estimate("test query", logits)
    assert 0.0 <= score <= 1.0
    
    low_entropy_logits = np.array([[10.0, 0.0, 0.0, 0.0]])
    score_low = estimator.estimate("test", low_entropy_logits)
    assert score_low < score

def test_router_parametric_mode():
    router = ActiveRAGRouter(threshold=0.8)
    # Sharp logits -> low uncertainty -> parametric mode
    logits = np.array([[10.0, 0.1, 0.0, 0.0]])
    req = QueryRequest(
        query="Simple math 2+2",
        context_candidates=["2+2=4"]
    )
    decision = router.route_and_respond(req, logits)
    assert decision.routed_mode == "PARAMETRIC"
    assert "Parametric Generated" in decision.response

def test_router_retrieval_mode():
    router = ActiveRAGRouter(threshold=0.1)
    # Flat logits -> high uncertainty -> retrieval mode
    logits = np.array([[1.0, 1.0, 1.0, 1.0]])
    req = QueryRequest(
        query="Complex niche technical query",
        context_candidates=["Niche documentation snippet"]
    )
    decision = router.route_and_respond(req, logits)
    assert decision.routed_mode == "RETRIEVAL_AUGMENTED"
    assert "RAG Generated" in decision.response
