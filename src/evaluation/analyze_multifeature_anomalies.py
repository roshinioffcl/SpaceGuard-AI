
import numpy as np
import pandas as pd
import ast

from pathlib import Path

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

CHANNELS = ["C-2", "M-6", "D-16", "M-7"]

labels = pd.read_csv(LABEL_PATH)

all_results = []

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

    anomaly_mask = np.zeros(len(test), dtype=bool)

    for start, end in intervals:
        anomaly_mask[start:end + 1] = True

    normal_mask = ~anomaly_mask

    print("Total test points:", len(test))
    print("Anomaly points:", anomaly_mask.sum())
    print("Other points:", normal_mask.sum())

    results = []

    for feature in range(test.shape[1]):

        anomaly_values = test[anomaly_mask, feature]
        other_values = test[normal_mask, feature]

        anomaly_mean = np.mean(anomaly_values)
        other_mean = np.mean(other_values)

        anomaly_std = np.std(anomaly_values)
        other_std = np.std(other_values)

        mean_difference = abs(
            anomaly_mean - other_mean
        )

        std_difference = abs(
            anomaly_std - other_std
        )

        results.append({
            "channel": channel,
            "feature": feature,
            "anomaly_mean": anomaly_mean,
            "other_mean": other_mean,
            "anomaly_std": anomaly_std,
            "other_std": other_std,
            "mean_difference": mean_difference,
            "std_difference": std_difference
        })

    feature_df = pd.DataFrame(results)

    # Rank features by the difference in their means.
    print("\nTOP 10 FEATURES BY MEAN DIFFERENCE")
    print("-" * 75)

    print(
        feature_df.sort_values(
            "mean_difference",
            ascending=False
        ).head(10).to_string(index=False)
    )

    # Rank features by the difference in their variability.
    print("\nTOP 10 FEATURES BY STANDARD DEVIATION DIFFERENCE")
    print("-" * 75)

    print(
        feature_df.sort_values(
            "std_difference",
            ascending=False
        ).head(10).to_string(index=False)
    )

    all_results.extend(results)


output = pd.DataFrame(all_results)

output_path = Path(
    "experiments/multifeature_anomaly_analysis.csv"
)

output.to_csv(output_path, index=False)

print("\nSaved:", output_path)
