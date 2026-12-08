
import pandas as pd

path = "experiments/std_feature_strategy_comparison.csv"
df = pd.read_csv(path)

feature0 = df[df["detector"] == "feature0"]
all_features = df[df["detector"] == "all"]

feature0_channels = set(feature0["channel"])
all_channels = set(all_features["channel"])

fallback_channels = sorted(all_channels - feature0_channels)

print("========== HYBRID FALLBACK CHANNELS ==========")
print("Count:", len(fallback_channels))

for channel in fallback_channels:
    row = all_features[all_features["channel"] == channel].iloc[0]

    print(
        f"{channel:8} "
        f"Spacecraft: {row['spacecraft']:4} "
        f"F1: {row['f1']:.4f} "
        f"Precision: {row['precision']:.4f} "
        f"Recall: {row['recall']:.4f} "
        f"Alerts: {row['alerts']}"
    )

print("\n========== CHANNELS WITHOUT ANY DETECTOR ==========")

all_known = set(feature0["channel"]) | set(all_features["channel"])

# The source file only contains successful detector evaluations.
# These are the unique channels absent from both result sets.
print("Not evaluated:", 80 - len(all_known))
