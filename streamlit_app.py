import streamlit as st
import pandas as pd
import json
import yaml
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="SubspaceGuard - CTU-13 Botnet Detection", layout="wide")

st.title("🛡️ SubspaceGuard: CTU-13 Botnet Detection Dashboard")
st.caption("Spectral subspace anomaly detection on NetFlow windows — Scenario 9/10 CTU-13 dataset")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Overview", "Window Scores", "Host Results", "Robustness Experiments", "Config & Logs"])

# Load data
@st.cache_data
def load_summary():
    path = RESULTS / "summary.json"
    if path.exists():
        return json.loads(path.read_text())
    return None

@st.cache_data
def load_window_scores():
    path = RESULTS / "window_scores.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["window_start", "window_end"])
    return None

@st.cache_data
def load_host_results():
    path = RESULTS / "host_results.csv"
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data
def load_csv(name):
    path = RESULTS / name
    if path.exists():
        return pd.read_csv(path)
    return None

summary = load_summary()
window_scores = load_window_scores()
host_results = load_host_results()

if page == "Overview":
    st.header("📊 Experiment Overview")
    
    if summary:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Scenario", summary.get("scenario", "N/A"))
        col2.metric("Window Size", f"{summary.get('window_minutes', 'N/A')} min")
        col3.metric("Train Rows", f"{summary.get('train_rows', 'N/A'):,}")
        col4.metric("Test Rows", f"{summary.get('test_rows', 'N/A'):,}")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Underpowered", "Yes" if summary.get("underpowered") else "No")
        col2.metric("Q Threshold", f"{summary.get('q_threshold', 0):.4f}")
        col3.metric("T² Threshold", f"{summary.get('t2_threshold', 0):.4f}")
        col4.metric("Config Hash", summary.get("config_hash", "N/A")[:12] + "...")
        
        st.divider()
        
        st.subheader("Method A Results")
        ma = summary.get("method_a", {})
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Precision", f"{ma.get('precision', 0):.6f}")
        col2.metric("Recall", f"{ma.get('recall', 0):.6f}")
        col3.metric("F1", f"{ma.get('f1', 0):.6f}")
        col4.metric("FPR", f"{ma.get('fpr', 0):.6f}")
        col5.metric("PR-AUC", f"{ma.get('pr_auc', 0):.6f}")
        
        st.subheader("After Graph Filtering")
        ga = summary.get("after_graph", {})
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Precision", f"{ga.get('precision', 0):.6f}")
        col2.metric("Recall", f"{ga.get('recall', 0):.6f}")
        col3.metric("F1", f"{ga.get('f1', 0):.6f}")
        col4.metric("FPR", f"{ga.get('fpr', 0):.6f}")
        col5.metric("PR-AUC", f"{ga.get('pr_auc', 0):.6f}")
        
        st.subheader("Infected Host Detection")
        st.write(f"Detected: {ma.get('infected_detected', 0)} / {ma.get('infected_total', 0)}")
        st.write(f"Unlabeled Alert Rate: {summary.get('unlabeled_alert_rate', 0):.6f}")
    else:
        st.warning("No summary.json found. Run `python run_all.py` first.")

elif page == "Window Scores":
    st.header("📈 Window-Level Anomaly Scores")
    
    if window_scores is not None:
        st.write(f"Total windows: {len(window_scores):,}")
        st.write(f"Alerts triggered: {window_scores['window_alert'].sum():,}")
        
        # Host filter
        hosts = ["All"] + sorted(window_scores["host"].unique().tolist())
        selected_host = st.selectbox("Filter by host", hosts)
        
        df = window_scores if selected_host == "All" else window_scores[window_scores["host"] == selected_host]
        
        # Plot
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        
        ax1.plot(df["window_start"], df["q_scaled"], label="Q / Q_threshold", alpha=0.7)
        ax1.axhline(1, color="red", linestyle="--", label="Threshold")
        ax1.set_ylabel("Normalized Q")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(df["window_start"], df["t2_scaled"], label="T² / T²_threshold", alpha=0.7, color="orange")
        ax2.axhline(1, color="red", linestyle="--", label="Threshold")
        ax2.set_ylabel("Normalized T²")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3.plot(df["window_start"], df["score"], label="Max(Q/qQ, T²/T²q)", alpha=0.7, color="green")
        ax3.axhline(1, color="red", linestyle="--", label="Alert threshold")
        ax3.scatter(df[df["window_alert"]]["window_start"], df[df["window_alert"]]["score"], color="red", zorder=5, label="Alerts")
        ax3.set_ylabel("Anomaly Score")
        ax3.set_xlabel("Window Start Time")
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close(fig)
        
        # Data table
        st.subheader("Data Table")
        st.dataframe(df.sort_values("window_start", ascending=False).head(100), use_container_width=True)
        
        # Download
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, f"window_scores_{selected_host}.csv", "text/csv")
    else:
        st.warning("No window_scores.csv found.")

elif page == "Host Results":
    st.header("🖥️ Host-Level Detection Results")
    
    if host_results is not None:
        st.write(f"Total hosts: {len(host_results):,}")
        
        # Summary metrics
        infected = host_results[host_results["status"] == "infected"]
        normal = host_results[host_results["status"] == "verified-normal"]
        unlabeled = host_results[host_results["status"] == "unlabeled"]
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Infected Hosts", len(infected))
        col2.metric("Verified Normal", len(normal))
        col3.metric("Unlabeled", len(unlabeled))
        
        # Detection status
        detected = host_results[host_results["detector_alert"] == True]
        st.metric("Hosts with Alert", len(detected))
        
        # Table
        st.dataframe(host_results, use_container_width=True)
        
        # Download
        csv = host_results.to_csv(index=False).encode("utf-8")
        st.download_button("Download Host Results", csv, "host_results.csv", "text/csv")
    else:
        st.warning("No host_results.csv found.")

elif page == "Robustness Experiments":
    st.header("🔬 Robustness & Ablation Experiments")
    
    experiments = {
        "Sensitivity (Window Size)": "sensitivity_windows.csv",
        "RPCA Grid": "rpca_grid.csv",
        "Poisoning": "poisoning.csv",
        "Evasion": "evasion.csv",
        "K-Gap Metrics": "k_gap_metrics.csv",
        "Protected Updates": "protected_updates.csv",
        "Davis-Kahan": "davis_kahan.csv",
        "Tensor Ranks": "tensor_ranks.csv",
        "Baselines": "baselines.csv",
        "Headline Attacker": "headline_attacker.csv",
    }
    
    tabs = st.tabs(list(experiments.keys()))
    
    for tab, (name, filename) in zip(tabs, experiments.items()):
        with tab:
            df = load_csv(filename)
            if df is not None:
                st.subheader(name)
                st.dataframe(df, use_container_width=True)
                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button(f"Download {name}", csv, filename, "text/csv")
            else:
                st.info(f"{filename} not found")

elif page == "Config & Logs":
    st.header("⚙️ Configuration & Logs")
    
    # Config
    config_path = ROOT / "config.yaml"
    if config_path.exists():
        st.subheader("config.yaml")
        config_text = config_path.read_text()
        st.code(config_text, language="yaml")
    
    # Report
    report_path = ROOT / "report.md"
    if report_path.exists():
        st.subheader("Report (report.md)")
        st.markdown(report_path.read_text())
    
    # Run log
    log_path = ROOT / "run_all.log"
    if log_path.exists():
        st.subheader("Run Log")
        st.text(log_path.read_text()[-5000:])  # Last 5000 chars

st.divider()
st.caption("SubspaceGuard — Spectral subspace anomaly detection for CTU-13 botnet traffic | Built with Streamlit")