import torch
import torch.nn as nn
import numpy as np

class ODEFunc(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.Tanh(),
            nn.Linear(32, latent_dim)
        )

    def forward(self, t, z):
        return self.net(z)

class ODESolver(nn.Module):
    def __init__(self, ode_func: nn.Module, steps: int = 5):
        super().__init__()
        self.ode_func = ode_func
        self.steps = steps

    def forward(self, z0: torch.Tensor, t_span: torch.Tensor) -> torch.Tensor:
        device = z0.device
        batch_size = z0.shape[0]
        latent_dim = z0.shape[1]
        
        # Simple Euler-based integration over time span for demonstration and stability
        trajectory = [z0]
        z = z0
        dt = (t_span[-1] - t_span[0]) / float(len(t_span) - 1)
        
        for i in range(len(t_span) - 1):
            dz = self.ode_func(t_span[i], z)
            z = z + dz * dt
            trajectory.append(z)
            
        return torch.stack(trajectory, dim=1)

class NeuralODETimeSeries(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.ode_func = ODEFunc(latent_dim)
        self.solver = ODESolver(self.ode_func)
        self.decoder = nn.Linear(latent_dim, input_dim)

    def forward(self, x: torch.Tensor, t_span: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, time_steps, input_dim]
        z0 = self.encoder(x[:, 0, :])
        latent_traj = self.solver(z0, t_span)
        decoded = self.decoder(latent_traj)
        return decoded

def generate_synthetic_data(batch_size=16, time_steps=10, input_dim=3):
    t = torch.linspace(0.0, 5.0, time_steps)
    data = []
    for _ in range(batch_size):
        freq = torch.rand(input_dim) + 0.5
        phase = torch.rand(input_dim) * 3.14
        sample = torch.stack([torch.sin(t * f + p) for f, p in zip(freq, phase)], dim=-1)
        data.append(sample)
    return torch.stack(data), t

if __name__ == "__main__":
    torch.manual_seed(42)
    input_dim = 3
    latent_dim = 8
    batch_size = 16
    time_steps = 10

    x, t_span = generate_synthetic_data(batch_size, time_steps, input_dim)
    model = NeuralODETimeSeries(input_dim, latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(50):
        optimizer.zero_grad()
        pred = model(x, t_span)
        loss = criterion(pred, x)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/50], Loss: {loss.item():.4f}")

    print("Training completed successfully.")
