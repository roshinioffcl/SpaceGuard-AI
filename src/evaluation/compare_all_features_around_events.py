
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
    "D-3": (5225, 8500),
    "D-4": (5225, 8472),
    "E-6": (5610, 5675),
    "G-2": (4030, 4070),
}

CONTEXT = 60


def describe_features(data, start, end):
    segment = data[start:end + 1]

    means = np.mean(segment, axis=0)
    stds = np.std(segment, axis=0)
    activation_rates = np.mean(segment == 1, axis=0)

    return means, stds, activation_rates


for channel, (label_start, label_end) in EVENTS.items():

    test = np.load(
        DATA_PATH / "test" / f"{channel}.npy"
    )

    before_start = max(0, label_start - CONTEXT)
    before_end = label_start - 1

    after_start = label_end + 1
    after_end = min(
        len(test) - 1,
        label_end + CONTEXT
    )

    before = describe_features(
        test, before_start, before_end
    )

    during = describe_features(
        test, label_start, label_end
    )

    if after_start <= after_end:
        after = describe_features(
            test, after_start, after_end
        )
    else:
        after = None

    print("\n" + "=" * 75)
    print(f"CHANNEL: {channel}")
    print(f"NASA interval: {label_start}–{label_end}")
    print("=" * 75)

    print(
        f"{'Feature':>8} "
        f"{'Before mean':>13} "
        f"{'During mean':>13} "
        f"{'Before std':>12} "
        f"{'During std':>12} "
        f"{'Before 1s':>11} "
        f"{'During 1s':>11}"
    )

    for feature in range(test.shape[1]):

        before_mean = before[0][feature]
        during_mean = during[0][feature]

        before_std = before[1][feature]
        during_std = during[1][feature]

        before_rate = before[2][feature]
        during_rate = during[2][feature]

        mean_change = abs(
            during_mean - before_mean
        )

        std_change = abs(
            during_std - before_std
        )

        activation_change = abs(
            during_rate - before_rate
        )

        # Display features with meaningful descriptive changes.
        if (
            mean_change > 0.05
            or std_change > 0.05
            or activation_change > 0.05
        ):
            print(
                f"{feature:>8} "
                f"{before_mean:>13.4f} "
                f"{during_mean:>13.4f} "
                f"{before_std:>12.4f} "
                f"{during_std:>12.4f} "
                f"{before_rate:>11.3f} "
                f"{during_rate:>11.3f}"
            )

    if after is not None:

        print("\nRECOVERY COMPARISON")

        print(
            f"{'Feature':>8} "
            f"{'Before mean':>13} "
            f"{'After mean':>13} "
            f"{'Before std':>12} "
            f"{'After std':>12}"
        )

        for feature in range(test.shape[1]):

            before_mean = before[0][feature]
            after_mean = after[0][feature]

            before_std = before[1][feature]
            after_std = after[1][feature]

            if (
                abs(after_mean - before_mean) > 0.05
                or abs(after_std - before_std) > 0.05
            ):
                print(
                    f"{feature:>8} "
                    f"{before_mean:>13.4f} "
                    f"{after_mean:>13.4f} "
                    f"{before_std:>12.4f} "
                    f"{after_std:>12.4f}"
                )
