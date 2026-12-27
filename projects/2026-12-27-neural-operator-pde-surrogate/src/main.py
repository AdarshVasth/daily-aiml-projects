import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(batch_size, self.out_channels, x.size(-1) // 2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1] = torch.einsum("bix,iox->box", x_ft[:, :, :self.modes1], self.weights1)
        return torch.fft.irfft(out_ft, n=x.size(-1))

class SimpleFNO1d(nn.Module):
    def __init__(self, modes: int = 16, width: int = 64):
        super().__init__()
        self.modes1 = modes
        self.width = width
        self.fc0 = nn.Linear(2, self.width)
        
        self.conv0 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv2 = SpectralConv1d(self.width, self.width, self.modes1)
        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.fc0(x)
        x = x.permute(0, 2, 1)

        x1 = self.conv0(x) + self.w0(x)
        x = F.gelu(x1)

        x1 = self.conv1(x) + self.w1(x)
        x = F.gelu(x1)

        x1 = self.conv2(x) + self.w2(x)
        x = x1

        x = x.permute(0, 2, 1)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x

    def get_grid(self, shape, device):
        batch_size, size_x, _ = shape
        gridx = torch.tensor(range(size_x), dtype=torch.float) / size_x
        gridx = gridx.reshape(1, size_x, 1).repeat([batch_size, 1, 1])
        return gridx.to(device)

def generate_synthetic_data(num_samples: int = 100, resolution: int = 64):
    torch.manual_seed(42)
    x = torch.linspace(0, 1, resolution).view(1, resolution, 1)
    inputs = torch.sin(2 * math.pi * x * torch.rand(num_samples, 1, 1))
    outputs = inputs + 0.1 * torch.cos(4 * math.pi * x * torch.rand(num_samples, 1, 1))
    return inputs, outputs

def l2_relative_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    diff = torch.norm(pred - target, p=2, dim=1)
    targ = torch.norm(target, p=2, dim=1)
    return torch.mean(diff / targ).item()

def main():
    print("Initializing Neural Operator pipeline...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    inputs, outputs = generate_synthetic_data(num_samples=50, resolution=64)
    dataset = torch.utils.data.TensorDataset(inputs, outputs)
    loader = torch.utils.data.DataLoader(dataset, batch_size=10, shuffle=True)

    model = SimpleFNO1d(modes=8, width=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    print("Training FNO surrogate model...")
    model.train()
    for epoch in range(5):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/5 - Loss: {total_loss / len(loader):.6f}")

    model.eval()
    with torch.no_grad():
        test_x, test_y = inputs[:5].to(device), outputs[:5].to(device)
        test_pred = model(test_x)
        error = l2_relative_error(test_pred, test_y)
        print(f"Evaluation complete. Mean L2 Relative Error: {error:.4f}")

if __name__ == "__main__":
    main()
