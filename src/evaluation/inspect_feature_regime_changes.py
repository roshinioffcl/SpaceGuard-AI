
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

LABEL_PATH = "data/external/labeled_anomalies.csv"

# Ignore tiny floating-point differences.
TOLERANCE = 1e-8

labels = pd.read_csv(LABEL_PATH)
labels = (
    labels[labels["chan_id"] != "P-2"]
    .drop_duplicates(subset=["chan_id"])
)

records = []

for _, row in labels.iterrows():

    channel = row["chan_id"]

    train = np.load(
        DATA_PATH / "train" / f"{channel}.npy"
    )

    split = int(len(train) * 0.8)

    earlier = train[:split]
    later = train[split:]

    for feature in range(train.shape[1]):

        a = earlier[:, feature]
        b = later[:, feature]

        range_a = np.ptp(a)
        range_b = np.ptp(b)

        constant_a = range_a <= TOLERANCE
        constant_b = range_b <= TOLERANCE

        if constant_a != constant_b:

            records.append({
                "channel": channel,
                "spacecraft": row["spacecraft"],
                "feature": feature,
                "earlier_range": range_a,
                "later_range": range_b,
                "earlier_std": np.std(a),
                "later_std": np.std(b),
                "earlier_mean": np.mean(a),
                "later_mean": np.mean(b),
                "transition": (
                    "constant_to_variable"
                    if constant_a
                    else "variable_to_constant"
                )
            })

df = pd.DataFrame(records)

print("========== REGIME CHANGE ANALYSIS ==========")

if df.empty:
    print("No transitions detected.")
else:

    print("\nTotal transitions:", len(df))

    print("\nTransition counts:")
    print(df["transition"].value_counts().to_string())

    print("\n========== VARIABLE TO CONSTANT ==========")

    disappearing = df[
        df["transition"] == "variable_to_constant"
    ].sort_values("earlier_std", ascending=False)

    print(
        disappearing.head(20).to_string(index=False)
    )

    print("\n========== CONSTANT TO VARIABLE ==========")

    appearing = df[
        df["transition"] == "constant_to_variable"
    ].sort_values("later_std", ascending=False)

    print(
        appearing.to_string(index=False)
    )

    output = Path(
        "experiments/feature_regime_changes.csv"
    )

    df.to_csv(output, index=False)

    print("\nSaved:", output)
