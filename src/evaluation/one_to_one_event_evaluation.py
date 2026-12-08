import numpy as np
from scipy.optimize import linear_sum_assignment


def calculate_iou(event, label):
    """
    Calculate Intersection over Union between
    one detected event and one labelled interval.
    """

    overlap_start = max(event["start"], label["start"])
    overlap_end = min(event["end"], label["end"])

    overlap = max(0, overlap_end - overlap_start + 1)

    event_duration = event["end"] - event["start"] + 1
    label_duration = label["end"] - label["start"] + 1

    union = event_duration + label_duration - overlap

    return overlap / union if union > 0 else 0.0


def match_events_one_to_one(
    detected_events,
    labelled_intervals,
    min_iou=0.1
):
    """
    Match detected events and labelled intervals
    using maximum total IoU.

    A match is accepted only when IoU >= min_iou.
    Each event and label can be matched at most once.
    """

    if not 0 <= min_iou <= 1:
        raise ValueError("min_iou must be between 0 and 1")

    if not detected_events or not labelled_intervals:
        return {
            "matches": [],
            "unmatched_events": list(range(len(detected_events))),
            "unmatched_labels": list(range(len(labelled_intervals))),
        }

    iou_matrix = np.zeros(
        (len(detected_events), len(labelled_intervals))
    )

    for i, event in enumerate(detected_events):
        for j, label in enumerate(labelled_intervals):
            iou = calculate_iou(event, label)

            # Reject matches below the acceptance threshold.
            if iou >= min_iou:
                iou_matrix[i, j] = iou

    # Find the assignment that maximizes total IoU.
    row_indices, col_indices = linear_sum_assignment(-iou_matrix)

    matches = []

    matched_events = set()
    matched_labels = set()

    for event_index, label_index in zip(row_indices, col_indices):

        iou = iou_matrix[event_index, label_index]

        # Zero means no overlap or below min_iou: not a match.
        if iou < min_iou:
            continue

        matches.append({
            "event_index": int(event_index),
            "label_index": int(label_index),
            "iou": float(iou),
        })

        matched_events.add(event_index)
        matched_labels.add(label_index)

    unmatched_events = [
        i for i in range(len(detected_events))
        if i not in matched_events
    ]

    unmatched_labels = [
        i for i in range(len(labelled_intervals))
        if i not in matched_labels
    ]

    return {
        "matches": matches,
        "unmatched_events": unmatched_events,
        "unmatched_labels": unmatched_labels,
    }


def calculate_event_metrics(
    detected_events,
    labelled_intervals,
    min_iou=0.1
):
    result = match_events_one_to_one(
        detected_events,
        labelled_intervals,
        min_iou=min_iou
    )

    tp = len(result["matches"])
    fp = len(result["unmatched_events"])
    fn = len(result["unmatched_labels"])

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    ious = [match["iou"] for match in result["matches"]]

    return {
        **result,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }