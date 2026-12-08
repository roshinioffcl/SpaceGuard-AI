
import pandas as pd

df = pd.read_csv(
    "experiments/all_channel_persistence_results.csv"
)

baseline = df["f1_run_1"]

print("========== PERSISTENCE CHANNEL ANALYSIS ==========")

for run in [3, 5, 10]:
    column = f"f1_run_{run}"
    delta = df[column] - baseline

    improved = int((delta > 0.000001).sum())
    declined = int((delta < -0.000001).sum())
    unchanged = int((delta.abs() <= 0.000001).sum())

    print(f"\nMinimum run length: {run}")
    print("Improved channels:", improved)
    print("Declined channels:", declined)
    print("Unchanged channels:", unchanged)
    print("Average F1 change:", round(delta.mean(), 5))
    print("Median F1 change:", round(delta.median(), 5))

    print("\nLargest improvements:")
    print(
        df.assign(f1_change=delta)
        .nlargest(5, "f1_change")[
            ["channel", "f1_run_1", column, "f1_change"]
        ].to_string(index=False)
    )

    print("\nLargest declines:")
    print(
        df.assign(f1_change=delta)
        .nsmallest(5, "f1_change")[
            ["channel", "f1_run_1", column, "f1_change"]
        ].to_string(index=False)
    )

print("\n========== COMPLETE ==========")
