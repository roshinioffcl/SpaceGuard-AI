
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

datasets = {
    "Train": train[:split_index],
    "Validation": train[split_index:],
    "Test": test
}

print("\nEXACT FEATURE VALUES")
print("=" * 75)

for feature in range(train.shape[1]):

    print(f"\nFEATURE {feature}")
    print("-" * 40)

    for name, data in datasets.items():

        values, counts = np.unique(
            data[:, feature],
            return_counts=True
        )

        print(f"{name}:")

        if len(values) <= 10:

            for value, count in zip(values, counts):

                percentage = count / len(data) * 100

                print(
                    f"  Value: {value:.6f} | "
                    f"Count: {count} | "
                    f"Percentage: {percentage:.2f}%"
                )

        else:

            print(
                f"  Unique values: {len(values)}"
            )

            print(
                f"  Min: {values.min():.6f}, "
                f"Max: {values.max():.6f}"
            )


# Identify features that are constant across all splits
constant_features = []

for feature in range(train.shape[1]):

    all_values = np.concatenate([
        data[:, feature] for data in datasets.values()
    ])

    if np.unique(all_values).size == 1:
        constant_features.append(feature)


print("\nCONSTANT FEATURES")
print("=" * 75)
print(constant_features)


print("\nVALUE INSPECTION COMPLETED!")
