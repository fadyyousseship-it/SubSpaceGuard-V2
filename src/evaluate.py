from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score


def binary_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    fpr = fp/(fp+int((y_true == 0).sum())) if (fp+int((y_true == 0).sum())) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "fpr": fpr}


def host_metrics(host_alert, infected_hosts, normal_hosts, host_scores=None):
    hosts = sorted(set(infected_hosts) | set(normal_hosts))
    y = np.array([h in infected_hosts for h in hosts], dtype=int)
    pred = np.array([bool(host_alert.get(h, False)) for h in hosts], dtype=int)
    metrics = binary_metrics(y, pred)

    if host_scores is not None:
        scores = np.array([host_scores.get(h, 0.0) for h in hosts], dtype=float)
        try:
            metrics["pr_auc"] = float(average_precision_score(y, scores))
        except ValueError:
            metrics["pr_auc"] = 0.0
    else:
        metrics["pr_auc"] = 0.0

    metrics["infected_detected"] = int(pred[y == 1].sum())
    metrics["infected_total"] = int(y.sum())
    return metrics


def unlabeled_alert_rate(rows, window_alert):
    unlabeled = (rows["positive"] == 0) & (rows["negative"] == 0)
    if not unlabeled.any():
        return 0.0
    return float(np.asarray(window_alert)[unlabeled.to_numpy()].mean())
