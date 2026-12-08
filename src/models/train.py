
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from lstm_model import TelemetryLSTM


# --------------------------------
# 1. Load and split telemetry data
# --------------------------------

data = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\train\P-1.npy"
)

split_index = int(len(data) * 0.8)

train_data = data[:split_index]
val_data = data[split_index:]


# --------------------------------
# 2. Create sliding-window sequences
# --------------------------------

def create_sequences(data, window_size=30):

    X = []
    y = []

    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    return X, y


X_train, y_train = create_sequences(train_data)
X_val, y_val = create_sequences(val_data)


# --------------------------------
# 3. Convert to PyTorch tensors
# --------------------------------

X_train = torch.tensor(X_train)
y_train = torch.tensor(y_train)

X_val = torch.tensor(X_val)
y_val = torch.tensor(y_val)


# --------------------------------
# 4. Create DataLoaders
# --------------------------------

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# --------------------------------
# 5. Initialize model
# --------------------------------

model = TelemetryLSTM(
    input_size=25,
    hidden_size=64,
    output_size=25
)


# --------------------------------
# 6. Define loss and optimizer
# --------------------------------

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------
# 7. Training loop
# --------------------------------

epochs = 20

for epoch in range(epochs):

    model.train()

    train_loss = 0.0

    for inputs, targets in train_loader:

        # Reset previous gradients
        optimizer.zero_grad()

        # Generate predictions
        predictions = model(inputs)

        # Calculate prediction error
        loss = criterion(predictions, targets)

        # Calculate gradients
        loss.backward()

        # Update model weights
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # --------------------------------
    # 8. Validation
    # --------------------------------

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for inputs, targets in val_loader:

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            val_loss += loss.item()

    val_loss /= len(val_loader)


    # Print epoch results
    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Training Loss: {train_loss:.6f} "
        f"Validation Loss: {val_loss:.6f}"
    )


# --------------------------------
# 9. Save trained model
# --------------------------------

torch.save(
    model.state_dict(),
    "experiments/p1_lstm.pth"
)

print("\nModel training completed!")
print("Model saved successfully.")
