
import numpy as np
import pandas as pd
import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

test_data = np.load(
    DATA_ROOT / "test" / "P-1.npy"
)

feature0 = test_data[:, 0]

labels = pd.read_csv(
    PROJECT_ROOT / "data" / "external"
    / "labeled_anomalies.csv"
)

p1 = labels[labels["chan_id"] == "P-1"].iloc[0]

intervals = ast.literal_eval(p1["anomaly_sequences"])

# Mark labelled anomaly positions.
anomaly_mask = np.zeros(len(feature0), dtype=bool)

for start, end in intervals:
    anomaly_mask[start:end + 1] = True

# This is unlabelled telemetry, not guaranteed normal telemetry.
unlabelled = feature0[~anomaly_mask]

def calculate_statistics(values):

    changes = np.diff(values)

    return {
        "mean": np.mean(values),
        "std": np.std(values),
        "min": np.min(values),
        "max": np.max(values),
        "mean_absolute_change": np.mean(np.abs(changes)),
        "max_absolute_change": np.max(np.abs(changes))
    }


print("\nUNLABELLED TELEMETRY")
print("====================")

print(
    pd.Series(
        calculate_statistics(unlabelled)
    ).to_string()
)


print("\nEVENT-BY-EVENT TELEMETRY")
print("========================")

for i, (start, end) in enumerate(intervals, start=1):

    event = feature0[start:end + 1]

    stats = calculate_statistics(event)

    print(f"\nEVENT {i}: {start}-{end}")

    for name, value in stats.items():

        print(f"{name}: {value:.6f}")


print("\nFEATURE 0 INVESTIGATION COMPLETED")
