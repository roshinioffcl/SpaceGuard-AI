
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

intervals = ast.literal_eval(
    p1["anomaly_sequences"]
)


def calculate_statistics(values):

    return {
        "mean": np.mean(values),
        "std": np.std(values),
        "mean_abs_change": np.mean(np.abs(np.diff(values))),
        "min": np.min(values),
        "max": np.max(values)
    }


context_size = 100

print("\nEVENT TRANSITION ANALYSIS")
print("=========================")

for event_number, (start, end) in enumerate(
    intervals, start=1
):

    before_start = max(0, start - context_size)

    after_end = min(
        len(feature0),
        end + context_size + 1
    )

    before = feature0[before_start:start]

    during = feature0[start:end + 1]

    after = feature0[end + 1:after_end]

    print(f"\nEVENT {event_number}: {start}-{end}")

    regions = {
        "BEFORE": before,
        "DURING": during,
        "AFTER": after
    }

    for region_name, values in regions.items():

        stats = calculate_statistics(values)

        print(f"\n{region_name} ({len(values)} points)")

        for metric, value in stats.items():

            print(f"{metric}: {value:.6f}")


print("\nTRANSITION ANALYSIS COMPLETED")
