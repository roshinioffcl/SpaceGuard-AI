
import ast
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import precision_score, recall_score, f1_score


DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

WINDOW = 30
PERCENTILE = 0.95

labels = pd.read_csv(LABEL_PATH)

# Exclude conflicting duplicate annotations.
duplicates = labels.loc[
    labels.duplicated("chan_id", keep=False),
    "chan_id"
].unique()

labels = labels[
    ~labels["chan_id"].isin(duplicates)
]


def calculate_change(values):

    series = pd.Series(values)

    rolling_std = series.rolling(WINDOW).std()

    return (
        rolling_std - rolling_std.shift(WINDOW)
    ).abs()


results = []

total = {
    "validation": [0, 0, 0, 0],
    "full_training": [0, 0, 0, 0]
}

for _, row in labels.iterrows():

    channel = row["chan_id"]

    train_path = TRAIN_DIR / f"{channel}.npy"
    test_path = TEST_DIR / f"{channel}.npy"

    train = np.load(train_path)[:, 0]
    test = np.load(test_path)[:, 0]

    split = int(len(train) * 0.8)

    validation = train[split:]

    # Strategy A: final 20% only.
    validation_change = calculate_change(validation)

    threshold_validation = (
        validation_change.quantile(PERCENTILE)
    )

    # Strategy B: complete training sequence.
    full_training_change = calculate_change(train)

    threshold_full = (
        full_training_change.quantile(PERCENTILE)
    )

    test_change = calculate_change(test)

    valid = test_change.notna().to_numpy()

    # Ground-truth anomaly labels.
    actual = np.zeros(len(test), dtype=int)

    if pd.notna(row["anomaly_sequences"]):

        intervals = ast.literal_eval(
            row["anomaly_sequences"]
        )

        for start, end in intervals:

            if (
                start >= 0
                and end < len(test)
                and start <= end
            ):
                actual[start:end + 1] = 1

    actual = actual[valid]

    predictions_a = (
        test_change[valid].to_numpy()
        > threshold_validation
    ).astype(int)

    predictions_b = (
        test_change[valid].to_numpy()
        > threshold_full
    ).astype(int)

    for name, predictions in [
        ("validation", predictions_a),
        ("full_training", predictions_b)
    ]:

        tp = int(np.sum((actual == 1) & (predictions == 1)))
        fp = int(np.sum((actual == 0) & (predictions == 1)))
        fn = int(np.sum((actual == 1) & (predictions == 0)))
        tn = int(np.sum((actual == 0) & (predictions == 0)))

        total[name][0] += tp
        total[name][1] += fp
        total[name][2] += fn
        total[name][3] += tn

        precision = precision_score(
            actual, predictions, zero_division=0
        )

        recall = recall_score(
            actual, predictions, zero_division=0
        )

        f1 = f1_score(
            actual, predictions, zero_division=0
        )

        results.append({
            "channel": channel,
            "strategy": name,
            "threshold": (
                threshold_validation
                if name == "validation"
                else threshold_full
            ),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "alerts": int(predictions.sum())
        })


df = pd.DataFrame(results)

print("=" * 65)
print("CALIBRATION STRATEGY COMPARISON")
print("=" * 65)

for name in ["validation", "full_training"]:

    tp, fp, fn, tn = total[name]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    strategy_df = df[df["strategy"] == name]

    print(f"\nSTRATEGY: {name.upper()}")
    print("-" * 45)

    print(f"Micro Precision: {precision:.4f}")
    print(f"Micro Recall:    {recall:.4f}")
    print(f"Micro F1:        {f1:.4f}")

    print(
        "Macro F1:",
        f"{strategy_df['f1'].mean():.4f}"
    )

    print(
        "Zero thresholds:",
        int((strategy_df["threshold"] == 0).sum())
    )

    print("Alerts:", int(strategy_df["alerts"].sum()))


print("\n" + "=" * 65)
print("PROBLEM CHANNEL COMPARISON")
print("=" * 65)

problem_channels = ["C-2", "D-16", "M-6", "M-7"]

print(
    df[df["channel"].isin(problem_channels)]
    .sort_values(["channel", "strategy"])
    .to_string(index=False)
)

output_path = Path(
    "experiments/calibration_strategy_comparison.csv"
)

df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
