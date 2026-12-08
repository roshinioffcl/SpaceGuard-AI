
import numpy as np

from statistical_signals import (
    calculate_statistical_signals
)


# Create artificial telemetry:
# First 100 points are stable around 10.
# Next 100 points are stable around 30.

np.random.seed(42)

before = np.random.normal(
    loc=10,
    scale=1,
    size=(100, 3)
)

after = np.random.normal(
    loc=30,
    scale=5,
    size=(100, 3)
)

telemetry = np.vstack([
    before,
    after
])


signals = calculate_statistical_signals(
    telemetry,
    window_size=20
)


mean_change = signals["mean_change"]
std_change = signals["std_change"]


print("Telemetry shape:", telemetry.shape)

print(
    "Mean change shape:",
    mean_change.shape
)

print(
    "Std change shape:",
    std_change.shape
)


# Examine the signals around the transition.

print("\nBefore transition:")
print(mean_change[90, :])
print(std_change[90, :])

print("\nAfter transition:")
print(mean_change[110, :])
print(std_change[110, :])
