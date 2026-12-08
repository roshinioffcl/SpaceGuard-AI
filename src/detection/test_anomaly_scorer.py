
import numpy as np

from anomaly_scorer import calculate_anomaly_score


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


scores = calculate_anomaly_score(
    mean_scores,
    std_scores
)


print("Mean scores:")
print(mean_scores)

print("\nStandard deviation scores:")
print(std_scores)

print("\nFinal anomaly scores:")
print(scores)
