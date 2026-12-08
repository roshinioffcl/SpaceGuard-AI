
import pandas as pd
from pathlib import Path

results_path = Path("experiments/all_channel_results_clean.csv")
labels_path = Path("data/external/labeled_anomalies.csv")

results = pd.read_csv(results_path)
labels = pd.read_csv(labels_path)

print("=" * 65)
print("1. DATASET AND DUPLICATE CHECK")
print("=" * 65)

print("Result rows:", len(results))
print("Unique channel IDs:", results["channel"].nunique())

duplicates = results[
    results.duplicated("channel", keep=False)
].sort_values("channel")

if duplicates.empty:
    print("No duplicate channel IDs found.")
else:
    print("\nDuplicate channel IDs:")
    print(duplicates.to_string(index=False))

print("\n" + "=" * 65)
print("2. MACRO METRICS")
print("=" * 65)

print(f"Macro Precision: {results['precision'].mean():.4f}")
print(f"Macro Recall:    {results['recall'].mean():.4f}")
print(f"Macro F1:        {results['f1'].mean():.4f}")

print("\nMedian channel F1:", results["f1"].median())
print("Channels with F1 >= 0.5:", (results["f1"] >= 0.5).sum())
print("Channels with F1 = 0:", (results["f1"] == 0).sum())

print("\n" + "=" * 65)
print("3. RESULTS BY SPACECRAFT")
print("=" * 65)

spacecraft_summary = results.groupby("spacecraft").agg(
    channels=("channel", "count"),
    mean_precision=("precision", "mean"),
    mean_recall=("recall", "mean"),
    mean_f1=("f1", "mean")
)

print(spacecraft_summary.round(4).to_string())

print("\n" + "=" * 65)
print("4. TOP 10 CHANNELS")
print("=" * 65)

print(
    results.sort_values("f1", ascending=False)
    [["channel", "spacecraft", "precision", "recall", "f1"]]
    .head(10)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("5. BOTTOM 10 CHANNELS")
print("=" * 65)

print(
    results.sort_values("f1")
    [["channel", "spacecraft", "precision", "recall", "f1"]]
    .head(10)
    .to_string(index=False)
)
