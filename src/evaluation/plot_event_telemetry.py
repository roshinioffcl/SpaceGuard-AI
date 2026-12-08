
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ast

from pathlib import Path

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

OUTPUT_DIR = Path("experiments/event_plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS = ["C-2", "M-6", "D-16", "M-7"]

FEATURES = [0, 5, 11, 12, 27, 33, 35, 39, 47, 49]

CONTEXT = 100

labels = pd.read_csv(LABEL_PATH)

for channel in CHANNELS:

    test = np.load(
        DATA_ROOT / "test" / f"{channel}.npy"
    )

    row = labels[labels["chan_id"] == channel].iloc[0]

    intervals = ast.literal_eval(
        row["anomaly_sequences"]
    )

    for event_number, (start, end) in enumerate(
        intervals, start=1
    ):

        left = max(0, start - CONTEXT)
        right = min(len(test), end + CONTEXT + 1)

        time = np.arange(left, right)

        fig, axes = plt.subplots(
            len(FEATURES),
            1,
            figsize=(14, 20),
            sharex=True
        )

        for ax, feature in zip(axes, FEATURES):

            ax.plot(
                time,
                test[left:right, feature],
                linewidth=1
            )

            ax.axvspan(
                start,
                end,
                alpha=0.2,
                color="red"
            )

            ax.set_ylabel(f"F{feature}")
            ax.grid(alpha=0.3)

        axes[0].set_title(
            f"{channel} - Event {event_number}: "
            f"{start} to {end}"
        )

        axes[-1].set_xlabel("Timestep")

        plt.tight_layout()

        output_path = OUTPUT_DIR / (
            f"{channel}_event_{event_number}.png"
        )

        plt.savefig(output_path, dpi=150)
        plt.close()

        print("Saved:", output_path)
