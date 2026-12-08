
import pandas as pd
import numpy as np

path = "experiments/std_feature_strategy_comparison.csv"

df = pd.read_csv(path)

feature0 = df[df["detector"] == "feature0"].copy()
all_features = df[df["detector"] == "all"].copy()

# Only channels successfully evaluated by both strategies.
paired = feature0.merge(
    all_features,
    on=["channel", "spacecraft"],
    suffixes=("_feature0", "_all"),
    how="inner"
)

print("\n========== PAIRED CHANNEL COMPARISON ==========")

print("Feature 0 channels:", len(feature0))
print("All-feature channels:", len(all_features))
print("Common channels:", len(paired))

if paired.empty:
    raise ValueError("No common channels available.")


# --------------------------------------------------
# MICRO METRICS ON THE SAME CHANNELS
# --------------------------------------------------

def calculate_micro(data, suffix):

    tp = data[f"TP{suffix}"].sum()
    fp = data[f"FP{suffix}"].sum()
    fn = data[f"FN{suffix}"].sum()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn
    }


for name, suffix in [
    ("FEATURE 0", "_feature0"),
    ("ALL FEATURES", "_all")
]:

    result = calculate_micro(paired, suffix)

    print(f"\n{name}")

    for key, value in result.items():
        print(f"{key}: {value:.5f}" if isinstance(value, (float, np.floating)) else f"{key}: {value}")


# --------------------------------------------------
# MACRO AND MEDIAN METRICS
# --------------------------------------------------

print("\n========== CHANNEL-LEVEL METRICS ==========")

for name, column in [
    ("FEATURE 0", "f1_feature0"),
    ("ALL FEATURES", "f1_all")
]:

    print(f"\n{name}")
    print("Macro F1:", round(paired[column].mean(), 4))
    print("Median F1:", round(paired[column].median(), 4))
    print("Zero-F1 channels:", int((paired[column] == 0).sum()))


# --------------------------------------------------
# HEAD-TO-HEAD CHANNEL WINS
# --------------------------------------------------

feature0_wins = (
    paired["f1_feature0"] > paired["f1_all"]
).sum()

all_wins = (
    paired["f1_all"] > paired["f1_feature0"]
).sum()

ties = (
    paired["f1_feature0"] == paired["f1_all"]
).sum()

print("\n========== HEAD-TO-HEAD ==========")
print("Feature 0 wins:", feature0_wins)
print("All-feature wins:", all_wins)
print("Ties:", ties)


# --------------------------------------------------
# SAVE
# --------------------------------------------------

paired.to_csv(
    "experiments/paired_std_strategy_results.csv",
    index=False
)

print("\nSaved paired comparison.")
