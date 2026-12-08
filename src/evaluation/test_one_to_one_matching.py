
from src.evaluation.one_to_one_event_evaluation import (
    calculate_iou,
    calculate_event_metrics,
)

# Example 1: One detected event closely matches one NASA label.
detected = [
    {"start": 5237, "end": 8472}
]

labels = [
    {"start": 5225, "end": 8472}
]

result = calculate_event_metrics(detected, labels)

print("========== D-4 TEST ==========")
print(result)


# Example 2: Nine detected events overlap one NASA label.
detected = [
    {"start": 4455, "end": 4618},
    {"start": 4662, "end": 5107},
    {"start": 5136, "end": 5561},
    {"start": 5613, "end": 5820},
    {"start": 5846, "end": 5907},
    {"start": 5963, "end": 6307},
    {"start": 6319, "end": 6531},
    {"start": 6720, "end": 6804},
    {"start": 6828, "end": 8374},
]

labels = [
    {"start": 4569, "end": 8374}
]

result = calculate_event_metrics(detected, labels)

print("\n========== A-8 TEST ==========")
print(result)


# Example 3: One long detection overlaps a much smaller label.
detected = [
    {"start": 59, "end": 6099}
]

labels = [
    {"start": 4575, "end": 4755}
]

result = calculate_event_metrics(detected, labels)

print("\n========== P-14 TEST ==========")
print(result)
