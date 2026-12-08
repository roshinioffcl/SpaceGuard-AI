
import numpy as np
import pandas as pd
import ast

from pathlib import Path

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

CHANNELS = ["C-2", "M-6", "D-16", "M-7"]

all_results = []

labels = pd.read_csv(LABEL_PATH)

for channel in CHANNELS:

    print("\n" + "=" * 75)
    print("CHANNEL:", channel)
    print("=" * 75)

    test = np.load(
        DATA_ROOT / "test" / f"{channel}.npy"
    )

    row = labels[labels["chan_id"] == channel].iloc[0]

    intervals = ast.literal_eval(
        row["anomaly_sequences"]
    )

    all_anomaly_mask = np.zeros(
        len(test), dtype=bool
    )

    for start, end in intervals:
        all_anomaly_mask[start:end + 1] = True

    other_mask = ~all_anomaly_mask

    for event_number, (start, end) in enumerate(
        intervals, start=1
    ):

        print("\n" + "-" * 75)
        print(f"EVENT {event_number}: {start} - {end}")
        print("-" * 75)

        event_values = test[start:end + 1]

        event_results = []

        for feature in range(test.shape[1]):

            event_feature = event_values[:, feature]

            other_feature = test[
                other_mask, feature
            ]

            event_mean = np.mean(event_feature)
            other_mean = np.mean(other_feature)

            event_std = np.std(event_feature)
            other_std = np.std(other_feature)

            mean_diff = abs(event_mean - other_mean)
            std_diff = abs(event_std - other_std)

            result = {
                "channel": channel,
                "event": event_number,
                "start": start,
                "end": end,
                "feature": feature,
                "event_mean": event_mean,
                "other_mean": other_mean,
                "event_std": event_std,
                "other_std": other_std,
                "mean_difference": mean_diff,
                "std_difference": std_diff
            }

            event_results.append(result)
            all_results.append(result)

        event_df = pd.DataFrame(event_results)

        print("\nTOP 5 FEATURES BY MEAN DIFFERENCE")

        print(
            event_df.nlargest(
                5, "mean_difference"
            )[
                [
                    "feature",
                    "event_mean",
                    "other_mean",
                    "mean_difference"
                ]
            ].to_string(index=False)
        )

        print("\nTOP 5 FEATURES BY STD DIFFERENCE")

        print(
            event_df.nlargest(
                5, "std_difference"
            )[
                [
                    "feature",
                    "event_std",
                    "other_std",
                    "std_difference"
                ]
            ].to_string(index=False)
        )


output = pd.DataFrame(all_results)

output_path = Path(
    "experiments/event_feature_signatures.csv"
)

output.to_csv(output_path, index=False)

print("\nSaved:", output_path)
