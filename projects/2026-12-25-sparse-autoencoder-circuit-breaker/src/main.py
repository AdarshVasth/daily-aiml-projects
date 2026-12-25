import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pydantic import BaseModel, Field
from typing import Dict, List, Tuple

class SAEConfig(BaseModel):
    d_in: int = Field(..., description="Dimension of transformer hidden states")
    d_sae: int = Field(..., description="Expanded dimension of sparse autoencoder latent space")
    l1_coeff: float = Field(0.01, description="L1 sparsity regularization coefficient")

class SparseAutoencoder(nn.Module):
    def __init__(self, config: SAEConfig):
        super().__init__()
        self.config = config
        self.W_enc = nn.Parameter(torch.randn(config.d_in, config.d_sae) / np.sqrt(config.d_in))
        self.b_enc = nn.Parameter(torch.zeros(config.d_sae))
        self.W_dec = nn.Parameter(torch.randn(config.d_sae, config.d_in) / np.sqrt(config.d_sae))
        self.b_dec = nn.Parameter(torch.zeros(config.d_in))
        
        # Enforce unit norm on decoder columns for proper feature scaling
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, p=2, dim=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre_activation = torch.matmul(x - self.b_dec, self.W_enc) + self.b_enc
        return F.relu(pre_activation)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.matmul(latent, self.W_dec) + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(x)
        reconstructed = self.decode(latent)
        return reconstructed, latent

class CircuitBreakerEngine:
    def __init__(self, sae: SparseAutoencoder, hazardous_features: List[int], threshold: float = 2.5):
        self.sae = sae
        self.hazardous_features = hazardous_features
        self.threshold = threshold

    def inspect_and_mitigate(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, bool, Dict[int, float]]:
        with torch.no_grad():
            latent = self.sae.encode(hidden_states)
            triggered = False
            violations = {}
            
            for feat_idx in self.hazardous_features:
                activation_val = latent[0, feat_idx].item()
                if activation_val > self.threshold:
                    triggered = True
                    violations[feat_idx] = activation_val
            
            mitigated_hidden = hidden_states.clone()
            if triggered:
                # Dampen hazardous latent directions dynamically
                for feat_idx in violations:
                    # Subtract the unsafe feature vector direction proportionally
                    feature_vector = self.sae.W_dec[feat_idx]
                    mitigated_hidden -= violations[feat_idx] * feature_vector
                    
            return mitigated_hidden, triggered, violations

class MockTransformerLayer(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.linear = nn.Linear(d_in, d_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.linear(x))

if __name__ == "__main__":
    print("Initializing Sparse Autoencoder Circuit Breaker Pipeline...")
    d_in = 64
    d_sae = 256
    config = SAEConfig(d_in=d_in, d_sae=d_sae)
    
    sae = SparseAutoencoder(config)
    hazardous_latent_idx = [42, 128]
    engine = CircuitBreakerEngine(sae, hazardous_latent_idx, threshold=1.0)
    
    # Simulate model generating a normal vs hazardous hidden state
    normal_state = torch.randn(1, d_in) * 0.5
    
    # Inject strong activation into hazardous feature dictionary element
    hazardous_state = torch.randn(1, d_in)
    with torch.no_grad():
        hazardous_state += 5.0 * sae.W_dec[42].unsqueeze(0)
        
    print("Testing normal activation state...")
    out_normal, trig_norm, _ = engine.inspect_and_mitigate(normal_state)
    print(f"Triggered: {trig_norm}")
    
    print("Testing hazardous activation state...")
    out_hazard, trig_haz, violations = engine.inspect_and_mitigate(hazardous_state)
    print(f"Triggered: {trig_haz}")
    print(f"Hazardous latent activations detected: {violations}")
    print("Pipeline execution successful.")