
import numpy as np
import pandas as pd

from pathlib import Path

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

CHANNELS = ["C-2", "D-16", "M-6", "M-7"]

WINDOW = 30


def describe(name, values):

    print(f"\n{name}")
    print("-" * 45)

    print("Length:", len(values))
    print("Unique values:", len(np.unique(values)))
    print("Min:", np.min(values))
    print("Max:", np.max(values))
    print("Mean:", np.mean(values))
    print("Std:", np.std(values))


for channel in CHANNELS:

    print("\n" + "=" * 60)
    print("CHANNEL:", channel)
    print("=" * 60)

    train = np.load(
        DATA_ROOT / "train" / f"{channel}.npy"
    )[:, 0]

    test = np.load(
        DATA_ROOT / "test" / f"{channel}.npy"
    )[:, 0]

    split = int(len(train) * 0.8)

    training = train[:split]
    validation = train[split:]

    describe("TRAINING", training)
    describe("VALIDATION", validation)
    describe("TEST", test)

    # Inspect rolling standard deviation changes.
    validation_series = pd.Series(validation)

    validation_std = validation_series.rolling(
        WINDOW
    ).std()

    validation_change = (
        validation_std - validation_std.shift(WINDOW)
    ).abs().dropna()

    print("\nVALIDATION CHANGE DISTRIBUTION")
    print("-" * 45)

    if len(validation_change) > 0:

        for percentile in [50, 90, 95, 99, 100]:

            value = validation_change.quantile(
                percentile / 100
            )

            print(
                f"{percentile}th percentile: {value:.10f}"
            )

    # Inspect test changes without using test labels.
    test_series = pd.Series(test)

    test_std = test_series.rolling(WINDOW).std()

    test_change = (
        test_std - test_std.shift(WINDOW)
    ).abs().dropna()

    print("\nTEST CHANGE DISTRIBUTION")
    print("-" * 45)

    if len(test_change) > 0:

        for percentile in [50, 90, 95, 99, 100]:

            value = test_change.quantile(
                percentile / 100
            )

            print(
                f"{percentile}th percentile: {value:.10f}"
            )

    # Check the first few values for constant segments.
    print("\nFIRST 15 TRAINING VALUES:")
    print(training[:15])

    print("\nFIRST 15 VALIDATION VALUES:")
    print(validation[:15])

    print("\nFIRST 15 TEST VALUES:")
    print(test[:15])
