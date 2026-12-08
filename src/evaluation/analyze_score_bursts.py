
from pathlib import Path
import numpy as np

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

CHANNELS = ["D-4", "E-7"]


def analyze_channel(channel):
    print("\n" + "=" * 60)
    print("CHANNEL:", channel)
    print("=" * 60)

    telemetry = np.load(
        DATA_ROOT / "test" / f"{channel}.npy"
    )

    n = len(telemetry)
    boundaries = np.linspace(0, n, 5, dtype=int)

    regions = {
        "EARLIER TEST (CHUNKS 1-3)": (
            boundaries[0],
            boundaries[3]
        ),
        "SCORE BURST (CHUNK 4)": (
            boundaries[3],
            boundaries[4]
        )
    }

    for region_name, (start, end) in regions.items():
        data = telemetry[start:end]

        print(f"\n{region_name}")
        print("Timesteps:", start, "to", end - 1)

        feature_std = np.std(data, axis=0)
        feature_mean = np.mean(data, axis=0)

        print("\nFeatures ranked by standard deviation:")

        ranking = np.argsort(feature_std)[::-1]

        for feature in ranking[:10]:
            print(
                f"Feature {feature:2d} | "
                f"Mean: {feature_mean[feature]:9.4f} | "
                f"Std: {feature_std[feature]:9.4f} | "
                f"Min: {np.min(data[:, feature]):9.4f} | "
                f"Max: {np.max(data[:, feature]):9.4f}"
            )

        print("\nConstant features:",
              np.where(feature_std == 0)[0].tolist())


for channel in CHANNELS:
    analyze_channel(channel)
