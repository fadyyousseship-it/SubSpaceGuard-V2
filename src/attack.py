import numpy as np
import pandas as pd

from src.core import fit_scaler, fit_subspace, rpca, scores


def robust_scaler_and_subspace(X, lam=None, rpca_rows=False, rpca_enabled=False, var=0.95):
    c = np.median(X, axis=0)
    mad = 1.4826*np.median(np.abs(X-c), axis=0)
    std = X.std(axis=0)
    s = np.where(mad > 1e-9, mad, std)
    s = np.where(s > 1e-9, s, 1.0)
    Z = (X-c)/s
    if rpca_enabled:
        L, S, info = rpca(Z, lam=lam, rows=rpca_rows)
        if not info["converged"]:
            raise RuntimeError("RPCA did not converge")
        Z_fit = L
    else:
        Z_fit = Z
    mu, V, ev = fit_subspace(Z_fit, var)
    return c, s, mu, V, ev


def poison_training_rows(train_X, target, fractions, rounds=8, seed=42):
    rng = np.random.default_rng(seed)
    n_clean = len(train_X)
    result = train_X.copy()
    poison_schedule = {}
    for p in fractions:
        total = int(round(p/100/(1-p/100)*n_clean)) if p < 100 else int(n_clean)
        base, rem = divmod(total, rounds)
        counts = [base + (1 if i < rem else 0) for i in range(rounds)]
        poison_schedule[p] = counts
    return result, poison_schedule


def poison_round(train_X, target, count, alpha, seed):
    rng = np.random.default_rng(seed)
    if count <= 0:
        return train_X.copy()
    indices = rng.integers(0, len(train_X), size=count)
    return np.vstack([train_X, train_X[indices] + alpha*(target-train_X[indices])])


def evasion_positive_row(raw_df, positive_row, keep_fraction, seed):
    host = positive_row["host"]
    start = positive_row["window_start"]
    end = positive_row["window_end"]
    g = raw_df[(raw_df["SrcAddr"] == host) & (raw_df["StartTime"] >= start) & (raw_df["StartTime"] < end)]
    rng = np.random.default_rng(seed)
    keep = int(round(len(g)*keep_fraction))
    if keep <= 0:
        return None
    g = g.iloc[rng.choice(len(g), size=keep, replace=False)]
    if len(g) < 5:
        return None

    total_pkts = g["TotPkts"].fillna(0).sum()
    proto = g["Proto"].fillna("").astype(str).str.lower()
    def entropy(values):
        counts = values.value_counts(dropna=False)
        m=len(counts)
        if m<=1:
            return 0.0
        p=counts.to_numpy(float)/counts.sum()
        return float((-np.sum(p*np.log2(p)))/np.log2(m))
    vals = np.array([
        np.log1p(len(g)), np.log1p(g["DstAddr"].nunique()), np.log1p(g["Dport"].nunique()),
        np.log1p(g["TotBytes"].fillna(0).sum()), np.log1p(g["SrcBytes"].fillna(0).sum()),
        np.log1p(total_pkts), np.log1p(g["Dur"].fillna(0).mean()),
        np.log1p(g["TotBytes"].fillna(0).sum()/max(total_pkts,1)), entropy(g["DstAddr"]),
        entropy(g["Dport"]), float(proto.str.startswith("tcp").mean()),
        float(proto.str.startswith("udp").mean()), float(proto.str.startswith("icmp").mean()),
        float((g["TotBytes"] == g["SrcBytes"]).mean()),
    ], dtype=float)
    return vals


def flow_level_copy(raw_df, host, fraction, spread_windows, padding_bytes, cover, seed=42):
    """Offline copy-only CTU flow simulation: never sends or writes live traffic."""
    rng=np.random.default_rng(seed)
    bot=raw_df[(raw_df["SrcAddr"]==host) & raw_df["Label"].fillna("").str.contains("From-Botnet",regex=False)].copy()
    if bot.empty:
        return raw_df.copy(), 0.0, 0
    keep=max(1,int(round(len(bot)*fraction)))
    keep=min(keep,len(bot))
    kept=bot.iloc[rng.choice(len(bot),size=keep,replace=False)].copy()
    if spread_windows>1:
        offsets=np.arange(spread_windows)*pd.Timedelta(minutes=5)
        shifts=rng.choice(len(offsets),size=len(kept))
        kept["StartTime"]+=offsets[shifts]
    if padding_bytes:
        kept["TotBytes"]=(kept["TotBytes"].fillna(0)+padding_bytes).clip(lower=0)
        kept["SrcBytes"]=(kept["SrcBytes"].fillna(0)+padding_bytes).clip(lower=0)
        kept["TotPkts"]=(np.ceil(kept["TotBytes"]/1500).clip(lower=1).astype(int))
    out=raw_df.copy().drop(index=bot.index)
    out=pd.concat([out,kept],ignore_index=True)
    if cover:
        clean=raw_df[(raw_df["SrcAddr"]==host) & ~raw_df["Label"].fillna("").str.contains("Botnet",regex=False)].head(cover)
        out=pd.concat([out,clean.copy()],ignore_index=True)
    return out,float(keep/max(len(bot),1)),len(kept)
