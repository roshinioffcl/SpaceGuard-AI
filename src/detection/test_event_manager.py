
import numpy as np

from event_manager import group_anomaly_events


flags = np.zeros(100, dtype=bool)

# First event: 10–15
flags[10:16] = True

# Second event: 30–45
flags[30:46] = True

# Third event: 70–75
flags[70:76] = True


scores = np.random.default_rng(42).uniform(0, 1, 100)
scores[10:16] = [2, 3, 4, 5, 3, 2]
scores[30:46] = np.linspace(2, 10, 16)
scores[70:76] = [2, 3, 8, 4, 3, 2]

dominant_features = np.zeros(100, dtype=int)
dominant_features[10:16] = 1
dominant_features[30:46] = 2
dominant_features[70:76] = 3

dominant_signals = np.full(
    100, "none", dtype=object
)

dominant_signals[10:16] = "mean_change"
dominant_signals[30:46] = "std_change"
dominant_signals[70:76] = "mean_change"

contributing_features = np.zeros(100, dtype=int)
contributing_features[10:16] = 1
contributing_features[30:46] = 2
contributing_features[70:76] = 1


events = group_anomaly_events(
    anomaly_flags=flags,
    anomaly_scores=scores,
    dominant_features=dominant_features,
    dominant_signals=dominant_signals,
    contributing_features=contributing_features,
    max_gap=0,
    min_duration=3
)


print("Detected events:")

for event in events:
    print(event)
