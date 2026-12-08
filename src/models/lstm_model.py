
import torch
import torch.nn as nn


class TelemetryLSTM(nn.Module):

    def __init__(self, input_size=25, hidden_size=64, output_size=25):

        super().__init__()

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        # Fully connected output layer
        self.fc = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):

        # Process the input sequence
        lstm_out, (hidden, cell) = self.lstm(x)

        # Take the output from the final timestep
        last_output = lstm_out[:, -1, :]

        # Predict the next telemetry values
        prediction = self.fc(last_output)

        return prediction
