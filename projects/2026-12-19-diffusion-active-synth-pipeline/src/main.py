import numpy as np
from typing import List, Dict, Any
from pydantic import BaseModel

class DataPoint(BaseModel):
    id: str
    features: List[float]
    label: int
    confidence: float

class UncertaintySampler:
    def __init__(self, threshold: float = 0.4):
        self.threshold = threshold

    def evaluate_uncertainty(self, data: List[DataPoint]) -> List[DataPoint]:
        uncertain_points = []
        for point in data:
            entropy = -sum(p * np.log(p + 1e-9) for p in [point.confidence, 1.0 - point.confidence])
            if entropy > self.threshold:
                uncertain_points.append(point)
        return uncertain_points

class MockLatentDiffusionGenerator:
    def __init__(self, latent_dim: int = 4):
        self.latent_dim = latent_dim

    def generate_synthetic_samples(self, count: int, seed_features: List[float]) -> List[DataPoint]:
        synthetic_data = []
        rng = np.random.default_rng(42)
        for i in range(count):
            noise = rng.normal(0, 0.1, size=self.latent_dim)
            new_feats = [f + n for f, n in zip(seed_features, noise)]
            conf = float(rng.uniform(0.5, 0.9))
            label = int(rng.choice([0, 1]))
            synthetic_data.append(DataPoint(
                id=f"synth_{i}_{rng.integers(1000, 9999)}",
                features=[float(x) for x in new_feats],
                label=label,
                confidence=conf
            ))
        return synthetic_data

class QualityValidator:
    def __init__(self, max_norm: float = 10.0):
        self.max_norm = max_norm

    def validate(self, points: List[DataPoint]) -> List[DataPoint]:
        valid_points = []
        for p in points:
            norm = np.linalg.norm(p.features)
            if norm <= self.max_norm and 0.0 <= p.confidence <= 1.0:
                valid_points.append(p)
        return valid_points

class ActiveSynthPipeline:
    def __init__(self):
        self.sampler = UncertaintySampler()
        self.generator = MockLatentDiffusionGenerator()
        self.validator = QualityValidator()

    def run_cycle(self, initial_pool: List[DataPoint], target_generations: int = 5) -> Dict[str, Any]:
        uncertain = self.sampler.evaluate_uncertainty(initial_pool)
        seed = uncertain[0].features if uncertain else [0.1, 0.2, 0.3, 0.4]
        raw_synthetic = self.generator.generate_synthetic_samples(target_generations, seed)
        validated_synthetic = self.validator.validate(raw_synthetic)

        return {
            "initial_pool_size": len(initial_pool),
            "uncertain_count": len(uncertain),
            "generated_count": len(raw_synthetic),
            "validated_synthetic_count": len(validated_synthetic),
            "accepted_samples": [p.model_dump() for p in validated_synthetic]
        }

if __name__ == "__main__":
    initial_data = [
        DataPoint(id="p1", features=[1.0, 0.2, -0.5, 0.1], label=0, confidence=0.85),
        DataPoint(id="p2", features=[0.1, 0.1, 0.2, 0.0], label=1, confidence=0.51),
        DataPoint(id="p3", features=[-0.8, 0.5, 1.2, -0.4], label=0, confidence=0.48)
    ]
    pipeline = ActiveSynthPipeline()
    results = pipeline.run_cycle(initial_data, target_generations=4)
    print("Pipeline Execution Results:", results)
