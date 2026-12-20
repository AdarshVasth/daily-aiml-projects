import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Any

class RationalQuadraticSplineFlow(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 32):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim * 2)
        )

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        params = self.net(z)
        scale, shift = torch.chunk(params, 2, dim=-1)
        scale = torch.tanh(scale)
        h = z * torch.exp(scale) + shift
        log_det = scale.sum(dim=-1)
        return h, log_det

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        params = self.net(x)
        scale, shift = torch.chunk(params, 2, dim=-1)
        scale = torch.tanh(scale)
        z = (x - shift) * torch.exp(-scale)
        return z

class SyntheticPipeline:
    def __init__(self, dim: int = 16):
        self.dim = dim
        self.flow = RationalQuadraticSplineFlow(dim)
        self.adapter_weights = nn.Parameter(torch.randn(dim, dim) * 0.01)

    def generate_synthetic_data(self, num_samples: int) -> torch.Tensor:
        z = torch.randn(num_samples, self.dim)
        with torch.no_grad():
            synthetic_latents, _ = self.flow(z)
        return synthetic_latents

    def step(self, batch: torch.Tensor) -> torch.Tensor:
        z = self.flow.inverse(batch)
        reconstructed, log_det = self.flow(z)
        loss = torch.mean((reconstructed - batch) ** 2) - torch.mean(log_det)
        return loss

if __name__ == "__main__":
    print("Initializing Neural Spline Flow Synthetic PEFT Pipeline...")
    pipeline = SyntheticPipeline(dim=16)
    data = torch.randn(32, 16)
    loss = pipeline.step(data)
    synthetic = pipeline.generate_synthetic_data(10)
    print(f"Pipeline step executed successfully. Loss: {loss.item():.4f}")
    print(f"Generated synthetic shape: {synthetic.shape}")
