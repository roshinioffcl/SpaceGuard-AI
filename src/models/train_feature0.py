
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from lstm_model import TelemetryLSTM


# -----------------------------------------
# 1. Configuration
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = Path(
    r"C:\Users\roshi\Downloads\archive\data\data\train\P-1.npy"
)

MODEL_PATH = PROJECT_ROOT / "experiments" / "p1_feature0_lstm.pth"

WINDOW_SIZE = 30
HIDDEN_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001


# -----------------------------------------
# 2. Load only Feature 0
# -----------------------------------------

data = np.load(DATA_PATH)

# Keep the first feature only.
data = data[:, [0]]

print("Feature 0 data shape:", data.shape)


# -----------------------------------------
# 3. Chronological train-validation split
# -----------------------------------------

split_index = int(len(data) * 0.8)

train_data = data[:split_index]
val_data = data[split_index:]

print("Training shape:", train_data.shape)
print("Validation shape:", val_data.shape)


# -----------------------------------------
# 4. Create sliding windows
# -----------------------------------------

def create_sequences(data, window_size):

    X = []
    y = []

    for i in range(len(data) - window_size):

        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)


X_train, y_train = create_sequences(
    train_data, WINDOW_SIZE
)

X_val, y_val = create_sequences(
    val_data, WINDOW_SIZE
)


# -----------------------------------------
# 5. Convert to PyTorch tensors
# -----------------------------------------

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)


print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)


# -----------------------------------------
# 6. Create DataLoaders
# -----------------------------------------

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# -----------------------------------------
# 7. Initialize the LSTM
# -----------------------------------------

model = TelemetryLSTM(
    input_size=1,
    hidden_size=HIDDEN_SIZE,
    output_size=1
)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------------------
# 8. Training loop
# -----------------------------------------

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        predictions = model(X_batch)

        loss = criterion(predictions, y_batch)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # Validation
    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            predictions = model(X_batch)

            loss = criterion(predictions, y_batch)

            val_loss += loss.item()

    val_loss /= len(val_loader)


    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Training Loss: {train_loss:.8f} "
        f"Validation Loss: {val_loss:.8f}"
    )


# -----------------------------------------
# 9. Save model
# -----------------------------------------

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("\nFeature 0 LSTM training completed!")
print("Model saved:", MODEL_PATH)
