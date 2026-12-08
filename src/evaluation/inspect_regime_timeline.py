
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

# Representative channel-feature combinations.
TARGETS = {
    "D-16": [0],
    "A-5": [5, 6],
    "G-2": [14],
    "T-9": [19],
    "T-12": [0],
    "M-7": [0]
}

CHUNKS = 8
TOLERANCE = 1e-8

records = []

print("========== TELEMETRY REGIME TIMELINE ==========")

for channel, features in TARGETS.items():

    train_path = DATA_PATH / "train" / f"{channel}.npy"
    telemetry = np.load(train_path)

    print(f"\n{'=' * 55}")
    print(f"CHANNEL: {channel}")
    print("Training shape:", telemetry.shape)

    chunks = np.array_split(
        telemetry,
        CHUNKS,
        axis=0
    )

    for feature in features:

        print(f"\nFeature {feature}")

        for index, chunk in enumerate(chunks):

            values = chunk[:, feature]

            minimum = float(np.min(values))
            maximum = float(np.max(values))
            mean = float(np.mean(values))
            std = float(np.std(values))
            unique = len(np.unique(values))

            is_constant = (
                maximum - minimum <= TOLERANCE
            )

            records.append({
                "channel": channel,
                "feature": feature,
                "chunk": index + 1,
                "samples": len(values),
                "minimum": minimum,
                "maximum": maximum,
                "mean": mean,
                "std": std,
                "unique_values": unique,
                "constant": is_constant
            })

            print(
                f"Chunk {index + 1}: "
                f"mean={mean:.5f}, "
                f"std={std:.5f}, "
                f"range=[{minimum:.5f}, {maximum:.5f}], "
                f"unique={unique}, "
                f"constant={is_constant}"
            )

df = pd.DataFrame(records)

output = Path(
    "experiments/regime_timeline.csv"
)

df.to_csv(output, index=False)

print("\nSaved:", output)
print("\n========== COMPLETE ==========")
