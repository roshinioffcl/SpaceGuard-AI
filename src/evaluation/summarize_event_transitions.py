
import numpy as np
import pandas as pd
import ast

from pathlib import Path

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

CHANNELS = ["C-2", "M-6", "D-16", "M-7"]

FEATURES = [0, 5, 11, 12, 27, 33, 35, 39, 47, 49]

CONTEXT = 100

labels = pd.read_csv(LABEL_PATH)


def describe(values):
    return {
        "mean": np.mean(values),
        "std": np.std(values),
        "min": np.min(values),
        "max": np.max(values),
        "mean_abs_change": np.mean(np.abs(np.diff(values)))
    }


for channel in CHANNELS:

    test = np.load(DATA_ROOT / "test" / f"{channel}.npy")

    row = labels[labels["chan_id"] == channel].iloc[0]
    intervals = ast.literal_eval(row["anomaly_sequences"])

    print("\n" + "=" * 85)
    print("CHANNEL:", channel)
    print("=" * 85)

    for event_number, (start, end) in enumerate(intervals, 1):

        before_start = max(0, start - CONTEXT)
        after_end = min(len(test), end + CONTEXT + 1)

        before = test[before_start:start]
        during = test[start:end + 1]
        after = test[end + 1:after_end]

        print(f"\nEVENT {event_number}: {start}-{end}")

        for feature in FEATURES:

            print(f"\nFeature {feature}")

            for name, section in [
                ("BEFORE", before),
                ("DURING", during),
                ("AFTER", after)
            ]:

                values = section[:, feature]

                stats = describe(values)

                print(
                    f"{name:7} "
                    f"mean={stats['mean']:.4f} "
                    f"std={stats['std']:.4f} "
                    f"min={stats['min']:.4f} "
                    f"max={stats['max']:.4f} "
                    f"mean_abs_change={stats['mean_abs_change']:.4f}"
                )
