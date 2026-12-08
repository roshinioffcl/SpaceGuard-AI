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
TOP_N = 15


def get_stats(data):
    return {
        "mean": np.mean(data, axis=0),
        "std": np.std(data, axis=0),
        "active_rate": np.mean(data != 0, axis=0)
    }


labels = pd.read_csv(LABEL_FILE)

for channel in CHANNELS:

    print("\n" + "=" * 90)
    print(f"CHANNEL: {channel}")
    print("=" * 90)

    test = np.load(
        DATASET_ROOT / "test" / f"{channel}.npy"
    )

    row = labels[labels["chan_id"] == channel].iloc[0]
    intervals = ast.literal_eval(row["anomaly_sequences"])

    for event_number, (start, end) in enumerate(intervals, 1):

        before = test[max(0, start - CONTEXT_SIZE):start]
        during = test[start:end + 1]
        after = test[end + 1:min(len(test), end + 1 + CONTEXT_SIZE)]

        before_stats = get_stats(before)
        during_stats = get_stats(during)
        after_stats = get_stats(after)

        mean_shift = np.abs(
            during_stats["mean"] - before_stats["mean"]
        )

        std_shift = np.abs(
            during_stats["std"] - before_stats["std"]
        )

        activation_shift = np.abs(
            during_stats["active_rate"] - before_stats["active_rate"]
        )

        # Rank features using changes in all three measurements.
        score = mean_shift + std_shift + activation_shift

        changed = np.where(score > 1e-10)[0]
        ranked = changed[np.argsort(score[changed])[::-1]]

        print(f"\nEVENT {event_number}: {start}–{end}")
        print(f"Features with measurable changes: {len(changed)}")

        print(
            "\nFeature | Mean shift | Std shift | "
            "Before active % | During active % | After active %"
        )

        for feature in ranked[:TOP_N]:

            print(
                f"{feature:7d} | "
                f"{mean_shift[feature]:10.4f} | "
                f"{std_shift[feature]:9.4f} | "
                f"{before_stats['active_rate'][feature] * 100:14.2f} | "
                f"{during_stats['active_rate'][feature] * 100:14.2f} | "
                f"{after_stats['active_rate'][feature] * 100:13.2f}"
            )