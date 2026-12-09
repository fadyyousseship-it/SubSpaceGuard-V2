from pathlib import Path

import numpy as np
import pandas as pd


INTERNAL_NETWORK = "147.32.0.0/16"
INFECTED_HOSTS = {
    "147.32.84.165", "147.32.84.191", "147.32.84.192", "147.32.84.193",
    "147.32.84.204", "147.32.84.205", "147.32.84.206", "147.32.84.207",
    "147.32.84.208", "147.32.84.209",
}
VERIFIED_NORMAL_HOSTS = {
    "147.32.84.170", "147.32.84.134", "147.32.84.164",
    "147.32.87.36", "147.32.80.9", "147.32.87.11",
}
FEATURE_NAMES = [
    "n_flows", "unique_dst_ip", "unique_dport", "total_bytes", "src_bytes",
    "total_pkts", "mean_duration", "mean_bytes_per_packet", "dst_entropy",
    "dport_entropy", "tcp_fraction", "udp_fraction", "icmp_fraction",
    "one_way_fraction",
]


def load_binetflow(path):
    df = pd.read_csv(
        Path(path), sep=",", skipinitialspace=True,
        dtype={"Sport": "string", "Dport": "string"},
    )
    df["StartTime"] = pd.to_datetime(df["StartTime"], errors="coerce")
    for col in ["Dur", "TotPkts", "TotBytes", "SrcBytes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Label"] = df["Label"].fillna("").astype(str)
    return df


def _entropy(values):
    counts = values.value_counts(dropna=False)
    m = len(counts)
    if m <= 1:
        return 0.0
    p = counts.to_numpy(dtype=float) / counts.sum()
    h = -np.sum(p * np.log2(p))
    return float(h / np.log2(m))


def build_feature_rows(df, capture_start, first_infection, window_minutes=5):
    internal = pd.Series(df["SrcAddr"].fillna("").astype(str)).str.match(r"^147\.32\.")
    df = df.loc[internal].copy()

    capture = pd.Timestamp(capture_start)
    infection = pd.Timestamp(first_infection)

    # The brief timestamps are CEST (UTC+2); StartTime in the .binetflow is UTC-like.
    origin_naive = capture.tz_localize(None) if capture.tz is not None else capture
    origin_naive = origin_naive - pd.Timedelta(hours=2)
    infection_naive = infection.tz_localize(None) if infection.tz is not None else infection
    infection_naive = infection_naive - pd.Timedelta(hours=2)

    times = pd.to_datetime(df["StartTime"], errors="coerce")
    if times.dt.tz is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)

    seconds = (times - origin_naive).dt.total_seconds()
    window_seconds = window_minutes * 60
    df["window_index"] = np.floor(seconds / window_seconds).astype("Int64")
    df["window_start"] = origin_naive + df["window_index"].astype(float) * pd.Timedelta(seconds=window_seconds)

    # Reference interval starts at capture start, as explicitly required.
    groups = df[df["window_index"].notna()].groupby(["SrcAddr", "window_start"], sort=True)
    records = []
    for (host, window_start), g in groups:
        window_end = window_start + pd.Timedelta(minutes=window_minutes)
        n = len(g)
        if n < 5:
            continue
        total_pkts = g["TotPkts"].fillna(0).sum()
        mean_bpp = float(g["TotBytes"].fillna(0).sum() / max(total_pkts, 1.0))
        proto = g["Proto"].fillna("").astype(str).str.lower()
        record = {
            "host": host,
            "window_start": window_start,
            "window_end": window_end,
            "n_flows": n,
            "unique_dst_ip": g["DstAddr"].nunique(),
            "unique_dport": g["Dport"].nunique(dropna=True),
            "total_bytes": g["TotBytes"].fillna(0).sum(),
            "src_bytes": g["SrcBytes"].fillna(0).sum(),
            "total_pkts": total_pkts,
            "mean_duration": g["Dur"].fillna(0).mean(),
            "mean_bytes_per_packet": mean_bpp,
            "dst_entropy": _entropy(g["DstAddr"]),
            "dport_entropy": _entropy(g["Dport"]),
            "tcp_fraction": float(proto.str.startswith("tcp").mean()),
            "udp_fraction": float(proto.str.startswith("udp").mean()),
            "icmp_fraction": float(proto.str.startswith("icmp").mean()),
            "one_way_fraction": float((g["TotBytes"] == g["SrcBytes"]).mean()),
            "positive": int(host in INFECTED_HOSTS and g["Label"].str.contains("From-Botnet", regex=False).any()),
            "negative": int(host in VERIFIED_NORMAL_HOSTS),
        }
        records.append(record)

    rows = pd.DataFrame(records)
    if rows.empty:
        raise ValueError("No feature rows generated")

    for col in ["n_flows", "unique_dst_ip", "unique_dport", "total_bytes", "src_bytes",
                "total_pkts", "mean_duration", "mean_bytes_per_packet"]:
        rows[col] = np.log1p(rows[col].clip(lower=0))

    clean_end = rows["window_end"] <= infection_naive
    test_start = rows["window_start"] >= infection_naive
    straddles = (rows["window_start"] < infection_naive) & (rows["window_end"] > infection_naive)

    clean_windows = sorted(rows.loc[clean_end, "window_start"].unique())
    clean_count = len(clean_windows)
    train_count = int(np.floor(0.7 * clean_count))
    train_windows = set(clean_windows[:train_count])
    calibration_windows = set(clean_windows[train_count:])

    rows["split"] = "unlabeled"
    rows.loc[rows["window_start"].isin(train_windows), "split"] = "train"
    rows.loc[rows["window_start"].isin(calibration_windows), "split"] = "calibration"
    rows.loc[test_start, "split"] = "test"
    rows.loc[straddles, "split"] = "drop"

    X = rows.loc[rows["split"] != "drop", FEATURE_NAMES].to_numpy(dtype=float)
    kept = rows["split"] != "drop"
    rows = rows.loc[kept].copy()

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or Inf")

    return rows, X
