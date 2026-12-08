
from pathlib import Path
import numpy as np

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

EVENTS = {
    "E-6": {
        "start": 5610,
        "end": 5675,
        "features": [1, 2, 4, 7, 8, 13, 14, 15, 16, 20, 21, 22, 23, 24],
        "tolerance": 0.01,
    },
    "G-2": {
        "start": 4030,
        "end": 4070,
        "features": [2, 5, 6, 7, 8, 11, 18, 21, 22],
        "tolerance": 1e-8,
    },
}

CONTEXT = 15

for channel, config in EVENTS.items():

    data = np.load(
        DATA_PATH / "test" / f"{channel}.npy"
    )

    start = config["start"]
    end = config["end"]
    features = config["features"]
    tolerance = config["tolerance"]

    baseline_start = max(0, start - 60)
    baseline = np.median(
        data[baseline_start:start, 0]
    )

    region_start = max(0, start - CONTEXT)
    region_end = min(
        len(data) - 1,
        end + CONTEXT
    )

    print("\n" + "=" * 70)
    print(f"CHANNEL: {channel}")
    print(f"NASA interval: {start}–{end}")
    print(f"Inspection range: {region_start}–{region_end}")
    print("=" * 70)

    print(
        f"{'Timestep':>10} "
        f"{'Feature 0':>12} "
        f"{'F0 changed':>12} "
        f"{'Active binary features':>30}"
    )

    for timestep in range(region_start, region_end + 1):

        feature0 = data[timestep, 0]

        f0_changed = (
            abs(feature0 - baseline) > tolerance
        )

        active_features = [
            feature
            for feature in features
            if data[timestep, feature] == 1
        ]

        if f0_changed or active_features:

            print(
                f"{timestep:>10} "
                f"{feature0:>12.6f} "
                f"{str(f0_changed):>12} "
                f"{str(active_features):>30}"
            )
