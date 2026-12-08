
from pathlib import Path
import ast
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABEL_FILE = ROOT / "data" / "external" / "labeled_anomalies.csv"

df = pd.read_csv(LABEL_FILE)

channels = {
    "D-4": (5200, 8472),
    "E-7": (5400, 5700),
}

for channel, transition in channels.items():
    print("\n" + "=" * 65)
    print(f"CHANNEL: {channel}")
    print("=" * 65)

    rows = df[df["chan_id"] == channel]

    if rows.empty:
        print("No annotation found.")
        continue

    transition_start, transition_end = transition

    for _, row in rows.iterrows():
        intervals = ast.literal_eval(row["anomaly_sequences"])

        print(f"\nSpacecraft: {row['spacecraft']}")
        print(f"Annotated intervals: {intervals}")
        print(f"Class labels: {row['class']}")

        for i, (start, end) in enumerate(intervals, start=1):
            overlap_start = max(start, transition_start)
            overlap_end = min(end, transition_end)

            overlap = max(0, overlap_end - overlap_start + 1)

            print(f"\nEvent {i}: {start}–{end}")
            print(f"Transition overlap: {overlap} points")

            if overlap > 0:
                print(
                    f"Overlapping region: "
                    f"{overlap_start}–{overlap_end}"
                )
            else:
                print("No overlap with the investigated transition.")
