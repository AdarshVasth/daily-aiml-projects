# Neural ODE Time-Series Flow

A high-end, innovative PyTorch project implementing Neural Ordinary Differential Equations (Neural ODEs) for continuous-time modeling of irregularly sampled multi-variable time series data. This pipeline incorporates an augmented ODE state space to prevent trajectory crossing, adjoint sensitivity method approximations, and robust evaluation metrics.

## Architecture Overview
- **Encoder**: Bidirectional GRU to embed irregular observations into a latent initial state $z(t_0)$.
- **Neural ODE Flow**: parameterized multi-layer perceptron vector field $\frac{dz}{dt} = f(z, t; \theta)$ solved via adaptive step size Runge-Kutta integration.
- **Decoder**: Linear projection mapping continuous latent trajectories back to observable sensor space.

## Setup
```bash
pip install -r requirements.txt
```

## Usage
Run the main pipeline to train the model on synthetic irregular time-series data and evaluate forecasting metrics:
```bash
python src/main.py
```

## Testing
Run unit tests with pytest:
```bash
pytest tests/test_main.py
```