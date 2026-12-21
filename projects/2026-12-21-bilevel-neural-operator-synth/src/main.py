import torch
import torch.nn as nn
import torch.optim as optim
import math

class DeepOperatorBlock(nn.Module):
    def __init__(self, branch_dim: int, trunk_dim: int, hidden_dim: int):
        super().__init__()
        self.branch_net = nn.Sequential(
            nn.Linear(branch_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.trunk_net = nn.Sequential(
            nn.Linear(trunk_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, branch_input: torch.Tensor, trunk_input: torch.Tensor) -> torch.Tensor:
        b_feat = self.branch_net(branch_input)
        t_feat = self.trunk_net(trunk_input)
        return torch.sum(b_feat * t_feat, dim=-1, keepdim=True)

class SyntheticDataSynthesizer:
    def __init__(self, sample_dim: int, latent_dim: int):
        self.sample_dim = sample_dim
        self.generator = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.Tanh(),
            nn.Linear(64, sample_dim)
        )

    def sample(self, num_samples: int, noise_scale: float = 1.0) -> torch.Tensor:
        latent = torch.randn(num_samples, self.generator[0].in_features) * noise_scale
        return self.generator(latent)

class BilevelNeuralOperatorSystem:
    def __init__(self, branch_dim: int, trunk_dim: int, latent_dim: int):
        self.operator = DeepOperatorBlock(branch_dim, trunk_dim, hidden_dim=32)
        self.synthesizer = SyntheticDataSynthesizer(sample_dim=branch_dim, latent_dim=latent_dim)
        self.inner_optimizer = optim.Adam(self.operator.parameters(), lr=0.01)
        self.outer_optimizer = optim.Adam(self.synthesizer.generator.parameters(), lr=0.005)

    def inner_loop_step(self, synthetic_branch: torch.Tensor, trunk_inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        self.inner_optimizer.zero_grad()
        preds = self.operator(synthetic_branch, trunk_inputs)
        loss = nn.MSELoss()(preds, targets)
        loss.backward()
        self.inner_optimizer.step()
        return loss

    def outer_loop_step(self, trunk_inputs: torch.Tensor, targets: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
        self.outer_optimizer.zero_grad()
        synthetic_branch = self.synthesizer.sample(batch_size)
        preds = self.operator(synthetic_branch, trunk_inputs[:batch_size])
        # Bilevel objective: negative performance loss on validation validation proxy
        val_loss = nn.MSELoss()(preds, targets[:batch_size])
        outer_loss = -val_loss
        outer_loss.backward()
        self.outer_optimizer.step()
        return val_loss

if __name__ == "__main__":
    print("Initializing Bilevel Neural Operator Pipeline...")
    system = BilevelNeuralOperatorSystem(branch_dim=10, trunk_dim=5, latent_dim=4)
    dummy_trunk = torch.randn(16, 5)
    dummy_targets = torch.randn(16, 1)
    
    for epoch in range(3):
        syn_data = system.synthesizer.sample(16)
        inner_loss = system.inner_loop_step(syn_data, dummy_trunk, dummy_targets)
        outer_loss = system.outer_loop_step(dummy_trunk, dummy_targets, batch_size=16)
        print(f"Epoch {epoch+1} | Inner Loss: {inner_loss.item():.4f} | Outer Loss: {outer_loss.item():.4f}")
    print("Pipeline execution completed successfully.")