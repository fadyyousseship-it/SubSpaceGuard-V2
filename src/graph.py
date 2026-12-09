import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.core import laplacian_eig, choose_k


def build_host_graph(df_slice, threshold=0.2, detector_host_alert=None):
    internal = df_slice["SrcAddr"].fillna("").astype(str).str.startswith("147.32.")
    g = df_slice.loc[internal].copy()
    counts = g.groupby(["SrcAddr", "DstAddr"]).size()
    host_counts = g.groupby("SrcAddr").size()
    hosts = sorted(host_counts[host_counts >= 5].index.tolist())
    if len(hosts) < 3:
        return hosts, set(), set()

    df_counts = counts.reset_index(name="count")
    df_counts = df_counts[df_counts["SrcAddr"].isin(hosts)]
    destination_df = df_counts.groupby("DstAddr")["SrcAddr"].nunique()
    destinations = set(destination_df[destination_df >= 2].index)

    B = np.zeros((len(hosts), len(destinations)), dtype=float)
    dest_index = {d:i for i,d in enumerate(sorted(destinations))}
    host_index = {h:i for i,h in enumerate(hosts)}
    for (host, destination), count in counts.items():
        if host in host_index and destination in dest_index:
            B[host_index[host], dest_index[destination]] = np.log1p(count) * np.log(len(hosts)/destination_df[destination])

    norms = np.linalg.norm(B, axis=1, keepdims=True)
    B = B/np.maximum(norms, 1e-12)
    A = B @ B.T
    np.fill_diagonal(A, 0.0)
    A[A < threshold] = 0.0

    keep, w, U = laplacian_eig(A)
    if len(keep) < 3:
        return hosts, set(), set()
    k = choose_k(w)
    k = min(k, len(keep))
    E = U[:, :k]
    E = E/np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    labels = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(E)

    cluster_hosts = {}
    for node, label in zip([hosts[i] for i in keep], labels):
        cluster_hosts.setdefault(int(label), []).append(node)
    suspicious = set()
    if detector_host_alert is not None:
        for members in cluster_hosts.values():
            alerted = sum(1 for host in members if detector_host_alert.get(host, False))
            if len(members) >= 3 and alerted / len(members) >= 0.5:
                suspicious.update(members)
    isolated = set(hosts) - set([hosts[i] for i in keep])
    return hosts, suspicious, isolated


def graph_suspicious_hosts(df, test_start, test_end, detector_host_alert, threshold=0.2, slice_minutes=30):
    current = test_start
    suspicious = set()
    while current < test_end:
        end = current + pd.Timedelta(minutes=slice_minutes)
        df_slice = df[(df["StartTime"] >= current) & (df["StartTime"] < end)]
        _, slice_suspicious, _ = build_host_graph(df_slice, threshold, detector_host_alert)
        suspicious.update(slice_suspicious)
        current = end
    return suspicious
