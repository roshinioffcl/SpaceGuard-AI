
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

labels = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

labels = labels[
    labels["chan_id"] != "P-2"
].drop_duplicates(subset=["chan_id"])

summary = []

for _, row in labels.iterrows():

    channel = row["chan_id"]

    train_path = DATA_PATH / "train" / f"{channel}.npy"

    train = np.load(train_path)

    split = int(len(train) * 0.8)

    training = train[:split]
    validation = train[split:]

    for feature in range(train.shape[1]):

        train_std = np.std(training[:, feature])
        validation_std = np.std(validation[:, feature])

        train_unique = len(np.unique(training[:, feature]))
        validation_unique = len(np.unique(validation[:, feature]))

        summary.append({
            "channel": channel,
            "spacecraft": row["spacecraft"],
            "feature": feature,
            "train_std": train_std,
            "validation_std": validation_std,
            "train_unique": train_unique,
            "validation_unique": validation_unique,
            "constant_train": train_unique == 1,
            "constant_validation": validation_unique == 1
        })

df = pd.DataFrame(summary)

print("========== CONSTANT FEATURE ANALYSIS ==========")

print("\nTotal channels:", df["channel"].nunique())
print("Total feature-channel combinations:", len(df))

print(
    "\nConstant during training:",
    int(df["constant_train"].sum())
)

print(
    "Constant during validation:",
    int(df["constant_validation"].sum())
)

print(
    "\nFeatures constant during training but variable during validation:",
    int(
        (
            df["constant_train"]
            & ~df["constant_validation"]
        ).sum()
    )
)

print(
    "\nFeatures variable during training but constant during validation:",
    int(
        (
            ~df["constant_train"]
            & df["constant_validation"]
        ).sum()
    )
)

print("\n========== CHANNELS WITH MOST CONSTANT FEATURES ==========")

channel_summary = (
    df.groupby(["channel", "spacecraft"])
    .agg(
        total_features=("feature", "count"),
        constant_train=("constant_train", "sum"),
        constant_validation=("constant_validation", "sum")
    )
    .sort_values("constant_train", ascending=False)
)

print(channel_summary.head(20).to_string())

print("\n========== FEATURE 0 EXAMPLES ==========")

print(
    df[df["feature"] == 0][
        [
            "channel",
            "spacecraft",
            "train_std",
            "validation_std",
            "constant_train",
            "constant_validation"
        ]
    ].to_string(index=False)
)

output = Path("experiments/constant_feature_analysis.csv")
df.to_csv(output, index=False)

print("\nSaved:", output)
