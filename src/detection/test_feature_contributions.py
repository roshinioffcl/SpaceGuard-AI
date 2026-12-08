
import numpy as np

from feature_contributions import (
    analyze_feature_contributions
)


mean_scores = np.array([
    [0.5, 1.2, 0.4],
    [0.2, 0.8, 0.6],
    [1.5, 0.3, 0.9]
])

std_scores = np.array([
    [0.8, 0.7, 2.5],
    [0.4, 0.9, 0.3],
    [0.5, 0.6, 0.7]
])


results = analyze_feature_contributions(
    mean_scores,
    std_scores
)


print("Anomaly scores:")
print(results["anomaly_scores"])

print("\nFeature scores:")
print(results["feature_scores"])

print("\nDominant feature indices:")
print(results["dominant_features"])

print("\nContributing feature counts:")
print(results["contributing_features"])
