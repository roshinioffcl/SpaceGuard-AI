
import torch

from lstm_model import TelemetryLSTM


# Create the model
model = TelemetryLSTM(
    input_size=25,
    hidden_size=64,
    output_size=25
)

# Create dummy telemetry input
dummy_input = torch.randn(32, 30, 25)

# Pass input through the model
prediction = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Prediction shape:", prediction.shape)

print("\nModel architecture:")
print(model)
