import torch
import pytest
from src.main import RationalQuadraticSplineFlow, SyntheticPipeline

def:
    def test_flow_dimensions():
        dim = 8
        flow = RationalQuadraticSplineFlow(dim)
        z = torch.randn(4, dim)
        h, log_det = flow(z)
        assert h.shape == (4, dim)
        assert log_det.shape == (4,)

    def test_pipeline_generation():
        pipeline = SyntheticPipeline(dim=8)
        synthetic = pipeline.generate_synthetic_data(5)
        assert synthetic.shape == (5, 8)

    def test_pipeline_step():
        pipeline = SyntheticPipeline(dim=8)
        batch = torch.randn(10, 8)
        loss = pipeline.step(batch)
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
