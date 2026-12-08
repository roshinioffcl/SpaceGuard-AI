
import pandas as pd

path = "experiments/hybrid_std_strategy_results.csv"
df = pd.read_csv(path)

feature0_group = df[df["detector"] == "feature0"]
fallback_group = df[df["detector"] == "all"]

def summarize(group, name):
    tp = group["TP"].sum()
    fp = group["FP"].sum()
    fn = group["FN"].sum()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n========== {name} ==========")
    print("Channels:", len(group))
    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("Alerts:", group["alerts"].sum())
    print("Micro precision:", round(precision, 4))
    print("Micro recall:", round(recall, 4))
    print("Micro F1:", round(f1, 4))
    print("Macro F1:", round(group["f1"].mean(), 4))
    print("Median F1:", round(group["f1"].median(), 4))
    print("Zero-F1 channels:", (group["f1"] == 0).sum())

summarize(feature0_group, "FEATURE 0 GROUP")
summarize(fallback_group, "ALL-FEATURE FALLBACK GROUP")
