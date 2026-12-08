from pathlib import Path
import ast
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

LABEL_FILE = ROOT / "data" / "external" / "labeled_anomalies.csv"

CHANNELS = ["P-4", "M-7", "D-16"]

CONTEXT_SIZE = 100


def describe_features(data):
    return {
        "mean": np.mean(data, axis=0),
        "std": np.std(data, axis=0),
        "unique": np.array([
            len(np.unique(data[:, i]))
            for i in range(data.shape[1])
        ]),
        "active_rate": np.mean(data != 0, axis=0)
    }


labels = pd.read_csv(LABEL_FILE)

for channel in CHANNELS:

    print("\n" + "=" * 85)
    print(f"CHANNEL: {channel}")
    print("=" * 85)

    test = np.load(
        DATASET_ROOT / "test" / f"{channel}.npy"
    )

    row = labels[labels["chan_id"] == channel].iloc[0]
    intervals = ast.literal_eval(row["anomaly_sequences"])

    print(f"Telemetry shape: {test.shape}")

    for event_number, (start, end) in enumerate(intervals, 1):

        # We assume the annotation's end index is inclusive.
        before_start = max(0, start - CONTEXT_SIZE)
        after_end = min(len(test), end + 1 + CONTEXT_SIZE)

        before = test[before_start:start]
        during = test[start:end + 1]
        after = test[end + 1:after_end]

        if min(len(before), len(during), len(after)) == 0:
            print(f"\nSkipping event {event_number}: insufficient context")
            continue

        before_stats = describe_features(before)
        during_stats = describe_features(during)
        after_stats = describe_features(after)

        mean_diff = np.abs(
            during_stats["mean"] - before_stats["mean"]
        )

        std_diff = np.abs(
            during_stats["std"] - before_stats["std"]
        )

        top_features = np.argsort(
            mean_diff + std_diff
        )[::-1][:10]

        print("\n" + "-" * 85)
        print(f"EVENT {event_number}: {start}–{end}")
        print(
            f"Before: {before_start}–{start - 1} "
            f"({len(before)} points)"
        )
        print(f"During: {start}–{end} ({len(during)} points)")
        print(
            f"After: {end + 1}–{after_end - 1} "
            f"({len(after)} points)"
        )

        print("\nTOP 10 CHANGING FEATURES")
        print(
            "Feature | Before mean | During mean | After mean "
            "| Before std | During std | Unique during"
        )

        for feature in top_features:

            print(
                f"{feature:7d} | "
                f"{before_stats['mean'][feature]:11.4f} | "
                f"{during_stats['mean'][feature]:11.4f} | "
                f"{after_stats['mean'][feature]:10.4f} | "
                f"{before_stats['std'][feature]:10.4f} | "
                f"{during_stats['std'][feature]:10.4f} | "
                f"{during_stats['unique'][feature]:14d}"
            )