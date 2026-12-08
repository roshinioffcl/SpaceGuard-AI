
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

def create_sequences(data, window_size=30):
    X = []
    y = []

    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    return X, y


# Load training data
data = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\train\P-1.npy"
)

# Split the original timeline chronologically
split_index = int(len(data) * 0.8)

train_data = data[:split_index]
val_data = data[split_index:]

print("Training data:", train_data.shape)
print("Validation data:", val_data.shape)

# Generate sequences separately
X_train, y_train = create_sequences(train_data, window_size=30)
X_val, y_val = create_sequences(val_data, window_size=30)

print("\nTraining input:", X_train.shape)
print("Training targets:", y_train.shape)

print("\nValidation input:", X_val.shape)
print("Validation targets:", y_val.shape)

# Convert NumPy arrays into PyTorch tensors
X_train_tensor = torch.tensor(X_train)
y_train_tensor = torch.tensor(y_train)

X_val_tensor = torch.tensor(X_val)
y_val_tensor = torch.tensor(y_val)

print("\nPyTorch tensor information:")

print("X_train:", X_train_tensor.shape)
print("y_train:", y_train_tensor.shape)

print("X_val:", X_val_tensor.shape)
print("y_val:", y_val_tensor.shape)

print("\nData type:", X_train_tensor.dtype)

# Create PyTorch datasets
train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
)

# Create DataLoaders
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

# Inspect one batch
inputs, targets = next(iter(train_loader))

print("\nDataLoader information:")
print("Number of training batches:", len(train_loader))
print("Number of validation batches:", len(val_loader))

print("\nOne training batch:")
print("Input:", inputs.shape)
print("Target:", targets.shape)
