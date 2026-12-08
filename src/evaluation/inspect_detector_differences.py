
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

old = pd.read_csv(
    ROOT / "experiments" / "all_channel_results_clean.csv"
)

new = pd.read_csv(
    ROOT / "experiments" / "all_channel_multivariate_results_p95.csv"
)

old = old.rename(columns={"channel": "chan_id"})

comparison = old.merge(
    new,
    on="chan_id",
    suffixes=("_old", "_new")
)

# Channels selected for investigation.
selected = [
    "P-4", "M-7", "D-16",
    "D-4", "E-7", "T-13"
]

columns = [
    "chan_id",
    "spacecraft_old",
    "features",
    "valid_mean_features",
    "valid_std_features",
    "alerts",
    "predicted_points",
    "anomaly_points",
    "f1_old",
    "f1_new",
]

print("\n========== SELECTED CHANNELS ==========\n")

print(
    comparison[
        comparison["chan_id"].isin(selected)
    ][columns].to_string(index=False)
)

print("\n========== ALL CHANNELS: LARGEST REGRESSIONS ==========\n")

comparison["f1_difference"] = (
    comparison["f1_new"] - comparison["f1_old"]
)

print(
    comparison.sort_values("f1_difference")[
        columns + ["f1_difference"]
    ].head(15).to_string(index=False)
)

print("\n========== ALL CHANNELS: LARGEST IMPROVEMENTS ==========\n")

print(
    comparison.sort_values(
        "f1_difference", ascending=False
    )[columns + ["f1_difference"]]
    .head(15)
    .to_string(index=False)
)
