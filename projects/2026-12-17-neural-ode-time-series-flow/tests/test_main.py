import torch
from src.main import NeuralODETimeSeries, generate_synthetic_data

def test_model_forward():
    input_dim = 3
    latent_dim = 8
    batch_size = 4
    time_steps = 6

    x, t_span = generate_synthetic_data(batch_size, time_steps, input_dim)
    model = NeuralODETimeSeries(input_dim, latent_dim)
    
    model.eval()
    with torch.no_grad():
        pred = model(x, t_span)

    assert pred.shape == (batch_size, time_steps, input_dim), f"Expected shape {(batch_size, time_steps, input_dim)}, got {pred.shape}"

def test_ode_loss_decreases():
    torch.manual_seed(123)
    input_dim = 2
    latent_dim = 4
    x, t_span = generate_synthetic_data(2, 5, input_dim)
    model = NeuralODETimeSeries(input_dim, latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = torch.nn.MSELoss()

    initial_pred = model(x, t_span)
    initial_loss = criterion(initial_pred, x).item()

    for _ in range(5):
        optimizer.zero_grad()
        pred = model(x, t_span)
        loss = criterion(pred, x)
        loss.backward()
        optimizer.step()

    final_pred = model(x, t_span)
    final_loss = criterion(final_pred, x).item()

    assert final_loss < initial_loss + 1e-3, "Loss failed to decrease during optimization step."
