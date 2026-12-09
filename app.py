import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="SubspaceGuard Replay", layout="wide")
st.title("SubspaceGuard — replay of recorded 2011 traffic")

st.caption("Offline replay of precomputed CTU-13 results. This is not live monitoring.")

try:
    scores = pd.read_csv("results/window_scores.csv")
    host_results = pd.read_csv("results/host_results.csv")
except FileNotFoundError:
    st.warning("Run python run_all.py first to generate results.")
    st.stop()

host = st.selectbox("Host", sorted(scores["host"].unique()))
g = scores[scores["host"] == host].sort_values("window_start")

st.subheader("Q and T2")
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(g["window_start"], g["q_scaled"], label="Q / q threshold")
ax.plot(g["window_start"], g["t2_scaled"], label="T2 / T2 threshold")
ax.axhline(1.0, color="red", linestyle="--", label="alert threshold")
ax.legend()
ax.set_xlabel("Window start")
ax.set_ylabel("Normalized score")
st.pyplot(fig)

st.dataframe(g[["window_start", "q", "t2", "q_scaled", "t2_scaled", "window_alert"]])

st.subheader("Host status")
status = host_results[host_results["host"] == host]
st.dataframe(status)

st.subheader("Recorded host graph")
try:
    graph_path = "results/graph_edges.csv"
    if os.path.getsize(graph_path) == 0:
        st.info("No suspicious graph clusters were recorded.")
    else:
        graph = pd.read_csv(graph_path)
        merged = host_results.merge(graph, on="host", how="left")
        fig, ax = plt.subplots(figsize=(8, 3))
        for status_name, marker, color in [("infected", "o", "red"), ("verified-normal", "s", "green"), ("unlabeled", "^", "gray")]:
            g = merged[merged["status"] == status_name]
            ax.scatter(range(len(g)), [0]*len(g), marker=marker, color=color, s=70, label=status_name)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.legend(ncol=3)
        st.pyplot(fig)
        st.dataframe(merged)
except FileNotFoundError:
    st.info("No graph edge replay file was generated.")
except pd.errors.EmptyDataError:
    st.info("No suspicious graph clusters were recorded.")

st.subheader("Poison-level replay")
try:
    poison=pd.read_csv("results/poisoning.csv")
    levels=sorted(poison["fraction"].unique().tolist())
    level=st.slider("Poison fraction (%)",min_value=int(min(levels)),max_value=int(max(levels)),value=int(min(levels)))
    st.dataframe(poison[poison["fraction"]==level])
except FileNotFoundError:
    st.info("No precomputed poisoning results are available.")

st.subheader("Alert explanations")
try:
    explanations=pd.read_csv("results/alert_explanations.csv")
    st.dataframe(explanations[explanations["host"]==host])
except FileNotFoundError:
    st.info("No alert explanations were generated.")
