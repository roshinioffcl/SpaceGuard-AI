
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

train_data = np.load(DATA_ROOT / "train" / "P-1.npy")
test_data = np.load(DATA_ROOT / "test" / "P-1.npy")

split_index = int(len(train_data) * 0.8)
val_data = train_data[split_index:]

WINDOW_SIZE = 30


def create_sequences(data):

    X = []
    y = []

    for i in range(len(data) - WINDOW_SIZE):
        X.append(data[i:i + WINDOW_SIZE])
        y.append(data[i + WINDOW_SIZE])

    return np.array(X), np.array(y)


X_val, y_val = create_sequences(val_data)
X_test, y_test = create_sequences(test_data)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


sys.path.insert(
    0,
    str(PROJECT_ROOT / "src" / "models")
)

from lstm_model import TelemetryLSTM

feature_count = train_data.shape[1]

model = TelemetryLSTM(
    input_size=feature_count,
    hidden_size=64,
    output_size=feature_count
)

model.load_state_dict(
    torch.load(
        PROJECT_ROOT / "experiments" / "p1_lstm.pth",
        map_location="cpu"
    )
)

model.eval()

with torch.no_grad():
    val_predictions = model(X_val)
    test_predictions = model(X_test)

val_errors = (
    (val_predictions - y_val) ** 2
).numpy()

test_errors = (
    (test_predictions - y_test) ** 2
).numpy()


# Feature-wise validation thresholds
thresholds = np.percentile(
    val_errors,
    99,
    axis=0
)

# Normalized scores
safe_thresholds = np.maximum(thresholds, 1e-10)

test_normalized = test_errors / safe_thresholds

test_scores = np.max(test_normalized, axis=1)

# Find the feature responsible for each maximum
dominant_features = np.argmax(
    test_normalized,
    axis=1
)

print("\nFEATURE THRESHOLD INVESTIGATION")
print("=" * 55)

print(
    f"{'Feature':<10}"
    f"{'Threshold':<18}"
    f"{'Val max error':<18}"
    f"{'Test max error':<18}"
)

for feature in range(feature_count):

    print(
        f"{feature:<10}"
        f"{thresholds[feature]:<18.8f}"
        f"{val_errors[:, feature].max():<18.8f}"
        f"{test_errors[:, feature].max():<18.8f}"
    )


print("\nDOMINANT FEATURE FREQUENCY")
print("=" * 55)

unique, counts = np.unique(
    dominant_features,
    return_counts=True
)

for feature, count in zip(unique, counts):

    print(
        f"Feature {feature}: "
        f"{count} timesteps "
        f"({count / len(dominant_features) * 100:.2f}%)"
    )


print("\nEXTREME NORMALIZED SCORES")
print("=" * 55)

largest_indices = np.argsort(test_scores)[-10:][::-1]

for index in largest_indices:

    print(
        f"Timestep {index + WINDOW_SIZE}: "
        f"Score={test_scores[index]:.2f}, "
        f"Dominant feature={dominant_features[index]}"
    )


print("\nInvestigation completed!")
