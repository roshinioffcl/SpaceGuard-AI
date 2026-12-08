
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

train = np.load(DATA_ROOT / "train" / "P-1.npy")
test = np.load(DATA_ROOT / "test" / "P-1.npy")

split_index = int(len(train) * 0.8)

train_part = train[:split_index]
val_part = train[split_index:]

datasets = {
    "Train": train_part,
    "Validation": val_part,
    "Test": test
}

rows = []

for feature in range(train.shape[1]):

    row = {"Feature": feature}

    for name, data in datasets.items():

        values = data[:, feature]

        nonzero_count = np.count_nonzero(values)

        row[f"{name} nonzero"] = nonzero_count

        row[f"{name} zero %"] = (
            np.mean(values == 0) * 100
        )

        row[f"{name} unique"] = len(np.unique(values))

    rows.append(row)

df = pd.DataFrame(rows)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\nP-1 TELEMETRY FEATURE PROFILE")
print("=" * 100)

print(df.to_string(index=False))

print("\nFEATURES WITH VERY FEW TRAINING ACTIVATIONS")
print("=" * 100)

rare_features = df[
    df["Train nonzero"] < 20
]

print(
    rare_features[
        ["Feature", "Train nonzero",
         "Validation nonzero", "Test nonzero",
         "Train zero %"]
    ].to_string(index=False)
)

output_path = (
    PROJECT_ROOT / "experiments"
    / "p1_feature_profile.csv"
)

df.to_csv(output_path, index=False)

print("\nFeature profile saved:", output_path)
