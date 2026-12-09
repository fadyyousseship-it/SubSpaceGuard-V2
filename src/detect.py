import numpy as np
import pandas as pd

from src.core import fit_scaler, fit_subspace, scores


def fit_detector(train_X, calibration_X, var=0.95, q_quantile=0.995, t2_quantile=0.995):
    center, scale = fit_scaler(train_X, robust=False)
    Z_train = (train_X - center) / scale
    mu, V, ev = fit_subspace(Z_train, var)

    Z_cal = (calibration_X - center) / scale
    q_cal, t2_cal = scores(Z_cal, mu, V, ev)
    q_threshold = float(np.quantile(q_cal, q_quantile))
    t2_threshold = float(np.quantile(t2_cal, t2_quantile))
    return {
        "center": center,
        "scale": scale,
        "mu": mu,
        "V": V,
        "ev": ev,
        "q_threshold": q_threshold,
        "t2_threshold": t2_threshold,
    }


def score_rows(model, X):
    Z = (X - model["center"])/model["scale"]
    q, t2 = scores(Z, model["mu"], model["V"], model["ev"])
    q_scaled = q/model["q_threshold"]
    t2_scaled = t2/model["t2_threshold"]
    score = np.maximum(q_scaled, t2_scaled)
    alert = score > 1.0
    return q, t2, score, alert


def host_level_alerts(test_rows, window_alert, window_minutes=2):
    result = test_rows[["host", "window_start", "window_end"]].copy()
    result["window_alert"] = window_alert
    host_alert = {}
    first_detection = {}

    for host, g in result.groupby("host"):
        g = g.sort_values("window_start")
        starts = g["window_start"].to_numpy()
        alerts = g["window_alert"].to_numpy(dtype=bool)
        detected = False
        detection_time = None
        for i in range(len(g)):
            if i < 2:
                continue
            expected = pd.Timestamp(starts[i-2])
            if pd.Timestamp(starts[i]) - expected == pd.Timedelta(minutes=2*window_minutes):
                if alerts[i-2:i+1].sum() >= 2:
                    detected = True
                    detection_time = pd.Timestamp(starts[i])
                    break
        host_alert[host] = detected
        first_detection[host] = detection_time

    return host_alert, first_detection
