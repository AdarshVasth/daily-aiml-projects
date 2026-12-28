import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int, d_sae: int, l1_coeff: float = 1e-3):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_sae)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)
        # Initialize decoder weights to have unit norm
        with torch.no_grad():
            self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)
        self.l1_coeff = l1_coeff

    def forward(self, x: torch.Tensor):
        # Encode with ReLU activation for sparsity
        latent = F.relu(self.encoder(x))
        reconstructed = self.decoder(latent)
        return reconstructed, latent

    def compute_loss(self, x: torch.Tensor):
        recon, latent = self.forward(x)
        recon_loss = F.mse_loss(recon, x)
        sparsity_loss = self.l1_coeff * latent.sum(dim=-1).mean()
        return recon_loss + sparsity_loss, recon, latent

class CircuitBreakerEngine:
    def __init__(self, sae: SparseAutoencoder, forbidden_feature_indices: list):
        self.sae = sae
        self.forbidden_indices = set(forbidden_feature_indices)

    def intercept(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            recon, latent = self.sae(x)
            # Zero out forbidden latents
            modified_latent = latent.clone()
            for idx in self.forbidden_indices:
                if idx < modified_latent.shape[-1]:
                    modified_latent[..., idx] = 0.0
            # Reconstruct from modified latents
            safe_x = self.sae.decoder(modified_latent)
            return safe_x

if __name__ == "__main__":
    torch.manual_seed(42)
    d_in = 64
    d_sae = 256
    batch_size = 16

    # Generate dummy residual stream states
    x = torch.randn(batch_size, d_in)
    sae = SparseAutoencoder(d_in, d_sae)
    optimizer = torch.optim.Adam(sae.parameters(), lr=1e-3)

    # Train SAE briefly
    for epoch in range(50):
        optimizer.zero_grad()
        loss, _, _ = sae.compute_loss(x)
        loss.backward()
        optimizer.step()

    print(f"Final Training Loss: {loss.item():.4f}")

    # Initialize Circuit Breaker suppressing feature index 5
    breaker = CircuitBreakerEngine(sae, forbidden_feature_indices=[5])
    safe_x = breaker.intercept(x)
    print(f"Interception successful. Output shape: {safe_x.shape}")