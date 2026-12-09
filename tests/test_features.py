import numpy as np
import pandas as pd

from src.features import build_feature_rows, FEATURE_NAMES


def make_synthetic(window_count=10):
    rows = []
    for w in range(window_count):
        for i in range(5):
            rows.append({
                "StartTime": pd.Timestamp("2011-01-01 10:00:00") + pd.Timedelta(minutes=5*w),
                "Dur": 1.0, "Proto": "tcp", "SrcAddr": "147.32.84.170",
                "Sport": "1234", "Dir": "->", "DstAddr": f"8.8.8.{i%2}",
                "Dport": "80", "State": "REQ", "sTos": 0, "dTos": 0,
                "TotPkts": 2, "TotBytes": 100, "SrcBytes": 40,
                "Label": "flow=Background",
            })
    return pd.DataFrame(rows)


def test_feature_matrix_is_finite_and_label_shuffle_does_not_change_X():
    df = make_synthetic()
    df_shuffled = df.copy()
    df_shuffled["Label"] = np.random.default_rng(42).permutation(df_shuffled["Label"].to_numpy())
    a, X = build_feature_rows(df, "2011-01-01 12:00:00", "2011-01-01 12:30:00", 5)
    b, Y = build_feature_rows(df_shuffled, "2011-01-01 12:00:00", "2011-01-01 12:30:00", 5)
    assert len(FEATURE_NAMES) == 14
    assert np.isfinite(X).all()
    assert np.allclose(X, Y)
    assert set(a["split"]).issubset({"train", "calibration", "test", "drop", "unlabeled"})
