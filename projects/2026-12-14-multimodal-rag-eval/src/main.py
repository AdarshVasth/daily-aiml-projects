import json
from typing import List, Dict, Any
from pydantic import BaseModel, Field

class MultimodalSample(BaseModel):
    query: str
    retrieved_texts: List[str]
    retrieved_image_tags: List[str]
    generated_answer: str
    ground_truth_facts: List[str]

class EvaluationResult(BaseModel):
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    cross_modal_alignment: float = Field(..., ge=0.0, le=1.0)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    reasoning: str

class MultimodalRAGEvaluatorAgent:
    def __init__(self, weights: Dict[str, float] = None):
        self.weights = weights or {"faithfulness": 0.4, "relevance": 0.3, "alignment": 0.3}

    def evaluate_sample(self, sample: MultimodalSample) -> EvaluationResult:
        # Faithfulness: check if generated answer terms overlap with retrieved context
        context_corpus = " ".join(sample.retrieved_texts).lower()
        answer_tokens = set(sample.generated_answer.lower().split())
        overlap = sum(1 for token in answer_tokens if token in context_corpus)
        faithfulness = min(1.0, overlap / max(1, len(answer_tokens)) * 1.5)

        # Relevance: check overlap with ground truth facts
        fact_corpus = " ".join(sample.ground_truth_facts).lower()
        fact_overlap = sum(1 for token in answer_tokens if token in fact_corpus)
        relevance = min(1.0, fact_overlap / max(1, len(answer_tokens)) * 1.5)

        # Cross-Modal Alignment: check if image tags match query/answer context
        image_corpus = " ".join(sample.retrieved_image_tags).lower()
        query_tokens = set(sample.query.lower().split())
        img_overlap = sum(1 for token in query_tokens if token in image_corpus)
        alignment = min(1.0, img_overlap / max(1, len(query_tokens)) * 2.0)

        overall = (
            self.weights["faithfulness"] * faithfulness +
            self.weights["relevance"] * relevance +
            self.weights["alignment"] * alignment
        )

        reasoning = ( 
            f"Evaluated successfully. Faithfulness={faithfulness:.2f}, "
            f"Relevance={relevance:.2f}, Alignment={alignment:.2f}"
        )

        return EvaluationResult(
            faithfulness_score=faithfulness,
            relevance_score=relevance,
            cross_modal_alignment=alignment,
            overall_score=overall,
            reasoning=reasoning
        )

if __name__ == "__main__":
    sample = MultimodalSample(
        query="What is the architectural style of the building in the diagram?",
        retrieved_texts=["The structure exhibits brutalist concrete architecture with exposed pillars."],
        retrieved_image_tags=["brutalist", "concrete", "pillar", "blueprint"],
        generated_answer="The building features brutalist concrete architecture with visible pillars.",
        ground_truth_facts=["brutalist concrete architecture", "exposed pillars"]
    )
    agent = MultimodalRAGEvaluatorAgent()
    result = agent.evaluate_sample(sample)
    print(json.dumps(result.model_dump(), indent=2))