import pytest
from src.main import MultimodalSample, MultimodalRAGEvaluatorAgent, EvaluationResult

def test_evaluator_agent():
    sample = MultimodalSample(
        query="Describe the vehicle engine.",
        retrieved_texts=["The engine is a V8 turbocharged diesel system."],
        retrieved_image_tags=["engine", "v8", "turbo"],
        generated_answer="It has a V8 turbocharged diesel engine.",
        ground_truth_facts=["v8 turbocharged diesel"]
    )
    agent = MultimodalRAGEvaluatorAgent()
    result = agent.evaluate_sample(sample)
    assert isinstance(result, EvaluationResult)
    assert 0.0 <= result.overall_score <= 1.0
    assert result.faithfulness_score > 0.0
    assert result.relevance_score > 0.0
    assert result.cross_modal_alignment > 0.0
