import torch
import torch.nn as nn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

class SimpleTransformerBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)
        self.lora_A = nn.Parameter(torch.randn(d_model, 4) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(4, d_model))
        self.activation = nn.ReLU()

    def forward(self, x):
        base_out = self.linear(x)
        lora_out = (x @ self.lora_A) @ self.lora_B
        return self.activation(base_out + lora_out)

class ActivationProbePipeline:
    def __init__(self, d_model: int = 16):
        self.model = SimpleTransformerBlock(d_model)
        self.captured_activations = []

    def hook_fn(self, module, input, output):
        self.captured_activations.append(output.detach().cpu().numpy())

    def run_inference_and_extract(self, X: torch.Tensor):
        self.captured_activations.clear()
        handle = self.model.register_forward_hook(self.hook_fn)
        with torch.no_grad():
            _ = self.model(X)
        handle.remove()
        return np.concatenate(self.captured_activations, axis=0)

    def train_probe(self, activations: np.ndarray, labels: np.ndarray):
        nsamples, seq_len, d_model = activations.shape
        X_flat = activations.reshape(-1, d_model)
        y_flat = np.repeat(labels, seq_len)
        
        probe = LogisticRegression()
        probe.fit(X_flat, y_flat)
        preds = probe.predict(X_flat)
        acc = accuracy_score(y_flat, preds)
        return probe, acc

if __name__ == "__main__":
    print("Initializing Mechanistic Interpretability LoRA Probe Pipeline...")
    d_model = 16
    pipeline = ActivationProbePipeline(d_model=d_model)
    
    # Generate dummy dataset
    X = torch.randn(10, 5, d_model)
    labels = np.random.randint(0, 2, size=(10,))
    
    activations = pipeline.run_inference_and_extract(X)
    print(f"Extracted activations shape: {activations.shape}")
    
    probe, accuracy = pipeline.train_probe(activations, labels)
    print(f"Probe successfully trained! Accuracy: {accuracy:.4f}")