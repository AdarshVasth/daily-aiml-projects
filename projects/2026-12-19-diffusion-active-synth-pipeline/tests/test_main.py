import pytest
from src.main import DataPoint, UncertaintySampler, MockLatentDiffusionGenerator, QualityValidator, ActiveSynthPipeline

def test_uncertainty_sampler():
    sampler = UncertaintySampler(threshold=0.3)
    points = [
        DataPoint(id="1", features=[0.1], label=1, confidence=0.99),
        DataPoint(id="2", features=[0.2], label=0, confidence=0.51)
    ]
    uncertain = sampler.evaluate_uncertainty(points)
    assert len(uncertain) == 1
    assert uncertain[0].id == "2"

def test_generator():
    generator = MockLatentDiffusionGenerator(latent_dim=2)
    samples = generator.generate_synthetic_samples(3, [1.0, 2.0])
    assert len(samples) == 3
    assert len(samples[0].features) == 2

def test_validator():
    validator = QualityValidator(max_norm=5.0)
    points = [
        DataPoint(id="1", features=[1.0, 1.0], label=0, confidence=0.9),
        DataPoint(id="2", features=[10.0, 10.0], label=1, confidence=0.5)
    ]
    valid = validator.validate(points)
    assert len(valid) == 1
    assert valid[0].id == "1"

def test_pipeline():
    pipeline = ActiveSynthPipeline()
    initial = [DataPoint(id="init1", features=[0.5, 0.5, 0.5, 0.5], label=0, confidence=0.5)]
    res = pipeline.run_cycle(initial, target_generations=2)
    assert res["initial_pool_size"] == 1
    assert "accepted_samples" in res
