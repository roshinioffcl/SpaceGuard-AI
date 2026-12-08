
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ast

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

test_data = np.load(
    DATA_ROOT / "test" / "P-1.npy"
)

feature0 = test_data[:, 0]

labels = pd.read_csv(
    PROJECT_ROOT / "data" / "external"
    / "labeled_anomalies.csv"
)

p1 = labels[labels["chan_id"] == "P-1"].iloc[0]

intervals = ast.literal_eval(
    p1["anomaly_sequences"]
)

# Create a DataFrame for rolling calculations.
df = pd.DataFrame({
    "value": feature0
})

# Calculate local behaviour.
window = 30

df["rolling_mean"] = (
    df["value"]
    .rolling(window=window)
    .mean()
)

df["rolling_std"] = (
    df["value"]
    .rolling(window=window)
    .std()
)

df["rolling_abs_change"] = (
    df["value"]
    .diff()
    .abs()
    .rolling(window=window)
    .mean()
)

# Print event statistics.
print("\nROLLING STATISTICS")
print("==================")

for i, (start, end) in enumerate(intervals, start=1):

    event = df.iloc[start:end + 1]

    print(f"\nEVENT {i}: {start}-{end}")

    print(
        "Rolling mean:",
        round(event["rolling_mean"].mean(), 6)
    )

    print(
        "Rolling std:",
        round(event["rolling_std"].mean(), 6)
    )

    print(
        "Rolling absolute change:",
        round(event["rolling_abs_change"].mean(), 6)
    )


# Plot the signal and rolling statistics.
fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 11),
    sharex=True
)

axes[0].plot(
    df.index,
    df["value"],
    linewidth=0.7
)

axes[0].set_title("P-1 Feature 0 Telemetry")

axes[1].plot(
    df.index,
    df["rolling_mean"],
    linewidth=0.8
)

axes[1].set_title("30-Timestep Rolling Mean")

axes[2].plot(
    df.index,
    df["rolling_std"],
    label="Rolling standard deviation",
    linewidth=0.8
)

axes[2].set_title("30-Timestep Rolling Standard Deviation")

for ax in axes:

    for start, end in intervals:

        ax.axvspan(
            start,
            end,
            color="red",
            alpha=0.15
        )

    ax.grid(alpha=0.2)

plt.xlabel("Timestep")

plt.tight_layout()

plt.savefig(
    PROJECT_ROOT / "experiments"
    / "p1_feature0_rolling_analysis.png",
    dpi=300
)

plt.show()
