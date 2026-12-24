"""Window-level and event-based evaluation.

Event-based scoring is what matters clinically: a seizure counts as
detected if an alarm fires during it (or within a short grace period),
detection latency is measured from electrographic onset to the first
alarm, and false alarms are counted per hour of non-ictal recording.
Alarms require `min_consecutive` positive windows and then refractory
suppression, mirroring real detector post-processing.
"""
from __future__ import annotations

import numpy as np


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC AUC (Mann-Whitney), ties handled by average ranks."""
    y = np.asarray(y); scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def window_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "specificity": tn / max(tn + fp, 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def alarms_from_predictions(starts_s: np.ndarray, pred: np.ndarray,
                            min_consecutive: int = 3,
                            refractory_s: float = 30.0) -> list[float]:
    """Convert per-window predictions to alarm times (seconds).

    An alarm fires at the start of the window completing a run of
    `min_consecutive` positives; further alarms are suppressed for
    `refractory_s` seconds.
    """
    alarms: list[float] = []
    run = 0
    last_alarm = -np.inf
    for t, p in zip(starts_s, pred):
        run = run + 1 if p == 1 else 0
        if run >= min_consecutive and t - last_alarm >= refractory_s:
            alarms.append(float(t))
            last_alarm = float(t)
            run = 0
    return alarms


def event_metrics(recordings, per_recording_pred: list[tuple[np.ndarray, np.ndarray]],
                  min_consecutive: int = 3, refractory_s: float = 30.0,
                  grace_s: float = 10.0) -> dict:
    """Event-based sensitivity, false alarms/hour and detection latency.

    per_recording_pred: list of (starts_s, pred) aligned with recordings.
    An alarm in [onset, offset + grace] detects that seizure; latency is
    alarm time minus onset (alarms before onset never count as detections
    and are counted as false alarms).
    """
    n_seizures = 0
    detected = 0
    latencies: list[float] = []
    false_alarms = 0
    nonictal_seconds = 0.0
    total_seconds = 0.0
    for rec, (starts, pred) in zip(recordings, per_recording_pred):
        alarms = alarms_from_predictions(starts, pred, min_consecutive, refractory_s)
        ictal = sum(sz.offset_s - sz.onset_s for sz in rec.seizures)
        total_seconds += rec.duration_s
        nonictal_seconds += rec.duration_s - ictal
        matched = [False] * len(alarms)
        for sz in rec.seizures:
            n_seizures += 1
            hits = [i for i, a in enumerate(alarms)
                    if sz.onset_s <= a <= sz.offset_s + grace_s]
            if hits:
                first = min(hits, key=lambda i: alarms[i])
                detected += 1
                latencies.append(alarms[first] - sz.onset_s)
                for i in hits:
                    matched[i] = True
        false_alarms += sum(1 for m in matched if not m)
    hours = nonictal_seconds / 3600.0
    return {
        "n_seizures": n_seizures,
        "detected": detected,
        "sensitivity": detected / max(n_seizures, 1),
        "false_alarms": false_alarms,
        "nonictal_hours": hours,
        "false_alarms_per_hour": false_alarms / max(hours, 1e-9),
        "mean_latency_s": float(np.mean(latencies)) if latencies else None,
        "median_latency_s": float(np.median(latencies)) if latencies else None,
        "latencies_s": [round(float(x), 2) for x in latencies],
        "total_hours": total_seconds / 3600.0,
    }
