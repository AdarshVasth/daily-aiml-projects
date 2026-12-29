import torch
import torch.nn as nn
import torch.nn.functional as F

class MockLoRAExpert(nn.Module):
    def __init__(self, in_features, out_features, rank=4):
        super().__init__()
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.base_linear = nn.Linear(in_features, out_features)
        # Freeze base linear
        for p in self.base_linear.parameters():
            p.requires_grad = False

    def forward(self, x):
        base_out = self.base_linear(x)
        lora_out = (x @ self.lora_A.T) @ self.lora_B.T
        return base_out + lora_out

class DifferentiablePromptRouter(nn.Module):
    def __init__(self, in_features, num_experts, rank=4):
        super().__init__()
        self.gate = nn.Linear(in_features, num_experts)
        self.experts = nn.ModuleList([
            MockLoRAExpert(in_features, in_features, rank=rank)
            for _ in range(num_experts)
        ])

    def forward(self, x):
        # x shape: [batch_size, seq_len, in_features] or [batch_size, in_features]
        if x.dim() == 3:
            # Pool for routing decision
            pooled = x.mean(dim=1)
        else:
            pooled = x
            
        logits = self.gate(pooled)
        weights = F.softmax(logits, dim=-1) # [batch_size, num_experts]
        
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)
        # expert_outputs shape: [batch_size, seq_len, in_features, num_experts]
        
        if x.dim() == 3:
            weights = weights.unsqueeze(1).unsqueeze(2) # [batch_size, 1, 1, num_experts]
        else:
            weights = weights.unsqueeze(1) # [batch_size, 1, num_experts]
            
        output = (expert_outputs * weights).sum(dim=-1)
        return output, weights

if __name__ == "__main__":
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 5
    in_dim = 16
    num_experts = 3
    
    model = DifferentiablePromptRouter(in_features=in_dim, num_experts=num_experts)
    x = torch.randn(batch_size, seq_len, in_dim)
    
    output, weights = model(x)
    print("Output shape:", output.shape)
    print("Routing weights shape:", weights.shape)
    print("Routing weights sum check:", weights.sum(dim=-1))
