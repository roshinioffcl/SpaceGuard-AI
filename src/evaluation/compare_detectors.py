
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

old = pd.read_csv(
    ROOT / "experiments" / "all_channel_results_clean.csv"
)

new = pd.read_csv(
    ROOT / "experiments" / "all_channel_multivariate_results_p95.csv"
)

# Standardise the channel identifier.
old = old.rename(columns={"channel": "chan_id"})

# Compare channels successfully evaluated by both detectors.
common = old.merge(
    new,
    on="chan_id",
    suffixes=("_old", "_new")
)

print("Old detector channels:", len(old))
print("New detector channels:", len(new))
print("Common channels:", len(common))


print("\n========== SAME-CHANNEL COMPARISON ==========")

# Macro metrics: every channel gets equal weight.
for name, suffix in [
    ("Feature-0-only detector", "_old"),
    ("Multivariate detector", "_new")
]:
    print(f"\n{name}")

    print(
        "Macro precision:",
        round(common[f"precision{suffix}"].mean(), 4)
    )
    print(
        "Macro recall:",
        round(common[f"recall{suffix}"].mean(), 4)
    )
    print(
        "Macro F1:",
        round(common[f"f1{suffix}"].mean(), 4)
    )

    print(
        "Median F1:",
        round(common[f"f1{suffix}"].median(), 4)
    )


# Compare F1 channel by channel.
common["f1_difference"] = (
    common["f1_new"] - common["f1_old"]
)

print("\n========== CHANNEL-WISE IMPROVEMENT ==========")

print(
    "Multivariate better:",
    int((common["f1_difference"] > 0).sum())
)

print(
    "Feature-0-only better:",
    int((common["f1_difference"] < 0).sum())
)

print(
    "Equal:",
    int((common["f1_difference"] == 0).sum())
)

print("\nLargest multivariate improvements:")

print(
    common.sort_values(
        "f1_difference",
        ascending=False
    )[
        ["chan_id", "spacecraft_old",
         "f1_old", "f1_new", "f1_difference"]
    ].head(10).to_string(index=False)
)

print("\nLargest multivariate regressions:")

print(
    common.sort_values(
        "f1_difference"
    )[
        ["chan_id", "spacecraft_old",
         "f1_old", "f1_new", "f1_difference"]
    ].head(10).to_string(index=False)
)
