
import pandas as pd
import numpy as np

INPUT_PATH = "experiments/std_feature_strategy_comparison.csv"
OUTPUT_PATH = "experiments/hybrid_std_strategy_results.csv"

df = pd.read_csv(INPUT_PATH)

feature0 = df[df["detector"] == "feature0"].copy()
all_features = df[df["detector"] == "all"].copy()

# Use Feature 0 wherever it was successfully evaluated.
# Otherwise, use the all-feature detector.
hybrid = pd.concat(
    [
        feature0,
        all_features[
            ~all_features["channel"].isin(feature0["channel"])
        ]
    ],
    ignore_index=True
)

def calculate_metrics(data, name):
    tp = data["TP"].sum()
    fp = data["FP"].sum()
    fn = data["FN"].sum()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n{name}")
    print("Channels:", len(data))
    print("Micro precision:", round(precision, 4))
    print("Micro recall:", round(recall, 4))
    print("Micro F1:", round(f1, 4))
    print("Macro F1:", round(data["f1"].mean(), 4))
    print("Median F1:", round(data["f1"].median(), 4))
    print("Zero-F1 channels:", (data["f1"] == 0).sum())
    print("TP:", tp, "FP:", fp, "FN:", fn)


print("========== HYBRID STRATEGY ==========")

calculate_metrics(hybrid, "HYBRID")

# Fair comparison: evaluate all-feature detector
# on exactly the same channels as the hybrid.
all_common = all_features[
    all_features["channel"].isin(hybrid["channel"])
].copy()

calculate_metrics(all_common, "ALL FEATURES — SAME CHANNELS")

hybrid.to_csv(OUTPUT_PATH, index=False)

print("\nDetector selection:")
print("Feature 0:", len(feature0))
print("All-feature fallback:", len(hybrid) - len(feature0))
print("Total hybrid channels:", len(hybrid))
print("\nSaved:", OUTPUT_PATH)
