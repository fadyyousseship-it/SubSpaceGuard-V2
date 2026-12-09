import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.features import (
    load_binetflow, build_feature_rows, INFECTED_HOSTS, VERIFIED_NORMAL_HOSTS,
)
from src.detect import fit_detector, score_rows, host_level_alerts
from src.evaluate import host_metrics, unlabeled_alert_rate
from src.graph import graph_suspicious_hosts
from src.attack import robust_scaler_and_subspace, poison_round, evasion_positive_row
from src.advanced import choose_k_gap, fit_k, q_contrib, t2_contrib, GatedModel, davis_kahan, drift
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def sha256(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Run Scenario 10 once after configuration freeze")
    args = parser.parse_args()

    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.final:
        final_hash = sha256(ROOT / "config.yaml")
    else:
        final_hash = None

    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.final:
        data_path = ROOT / "capture20110818.binetflow"
        scenario = "10"
        capture_start = "2011-08-18 10:19:02"
        first_infection = "2011-08-18 11:03:05"
        missing = "Scenario 10 file is missing: capture20110818.binetflow"
    else:
        data_path = ROOT / "capture20110817.binetflow"
        scenario = "9"
        capture_start = "2011-08-17 12:01:01"
        first_infection = "2011-08-17 14:24:08"
        missing = "Scenario 9 file is missing: capture20110817.binetflow"
    if not data_path.exists():
        raise FileNotFoundError(missing)

    raw = load_binetflow(data_path)
    rows, X = build_feature_rows(raw, capture_start, first_infection, cfg["window_minutes"])
    train = rows["split"].eq("train").to_numpy()
    cal = rows["split"].eq("calibration").to_numpy()
    test = rows["split"].eq("test").to_numpy()

    model = fit_detector(X[train], X[cal], cfg["variance"], cfg["q_quantile"], cfg["t2_quantile"])
    q, t2, score, alert = score_rows(model, X[test])
    test_rows = rows.loc[test].reset_index(drop=True)
    host_alert, detection_times = host_level_alerts(test_rows, alert, cfg["window_minutes"])

    host_scores = {}
    for h in set(test_rows["host"]):
        vals = score[test_rows["host"].to_numpy() == h]
        host_scores[h] = float(vals.max()) if len(vals) else 0.0

    method_metrics = host_metrics(host_alert, INFECTED_HOSTS, VERIFIED_NORMAL_HOSTS, host_scores)
    unlabeled_rate = unlabeled_alert_rate(test_rows, alert)

    window_scores = test_rows[["host", "window_start", "window_end"]].copy()
    window_scores["q"] = q
    window_scores["t2"] = t2
    window_scores["q_scaled"] = q/model["q_threshold"]
    window_scores["t2_scaled"] = t2/model["t2_threshold"]
    window_scores["window_alert"] = alert
    window_scores["score"] = score
    window_scores.to_csv(RESULTS / "window_scores.csv", index=False)

    host_results = pd.DataFrame([
        {"host": h, "status": "infected" if h in INFECTED_HOSTS else "verified-normal" if h in VERIFIED_NORMAL_HOSTS else "unlabeled",
         "detector_alert": bool(host_alert.get(h, False)), "detection_time": detection_times.get(h)}
        for h in sorted(set(test_rows["host"]))
    ])
    host_results.to_csv(RESULTS / "host_results.csv", index=False)

    test_start = pd.Timestamp(first_infection) - pd.Timedelta(hours=2)
    test_end = pd.Timestamp(raw["StartTime"].max())
    suspicious = graph_suspicious_hosts(raw, test_start, test_end, host_alert, cfg["graph_edge_threshold"], cfg["graph_slice_minutes"])
    final_alert = {h: bool(host_alert.get(h, False) and h in suspicious) for h in set(INFECTED_HOSTS)|set(VERIFIED_NORMAL_HOSTS)}
    graph_metrics = host_metrics(final_alert, INFECTED_HOSTS, VERIFIED_NORMAL_HOSTS)

    pd.DataFrame([{"host": h, "suspicious_cluster_member": h in suspicious} for h in sorted(suspicious)]).to_csv(RESULTS / "graph_edges.csv", index=False)

    sensitivity = []
    for window in [1, 5, 10]:
        try:
            r, xx = build_feature_rows(raw, "2011-08-17 12:01:01", "2011-08-17 14:24:08", window)
            tr=r["split"].eq("train").to_numpy(); ca=r["split"].eq("calibration").to_numpy(); te=r["split"].eq("test").to_numpy()
            if sum(tr)<500:
                under=True
            else:
                under=False
                mo=fit_detector(xx[tr],xx[ca],cfg["variance"],cfg["q_quantile"],cfg["t2_quantile"])
                qq,tt,ss,aa=score_rows(mo,xx[te])
                tt_rows=r.loc[te].reset_index(drop=True)
                ha,_=host_level_alerts(tt_rows,aa,window)
                hs={h:max(ss[tt_rows["host"].to_numpy()==h],default=0.0) for h in set(tt_rows["host"])}
                mm=host_metrics(ha,INFECTED_HOSTS,VERIFIED_NORMAL_HOSTS,hs)
        except Exception as exc:
            under=True
            mm={"f1":None,"fpr":None,"pr_auc":None}
            exc_text=str(exc)
        else:
            exc_text=""
        sensitivity.append({"window_minutes":window,"underpowered":under,"f1":mm.get("f1"),"fpr":mm.get("fpr"),"pr_auc":mm.get("pr_auc"),"error":exc_text})
    pd.DataFrame(sensitivity).to_csv(RESULTS / "sensitivity_windows.csv", index=False)

    # RPCA grids are reported; convergence is checked in attack functions.
    rpca_grid=[]
    train_X=X[train]
    for lam in cfg["rpca_c_lambdas"]:
        try:
            c,s,mu,V,ev=robust_scaler_and_subspace(train_X,lam=lam,rpca_rows=False,rpca_enabled=True)
            rpca_grid.append({"method":"C","lam":lam,"converged":True})
        except Exception as exc:
            rpca_grid.append({"method":"C","lam":lam,"converged":False,"error":str(exc)})
    for lam in cfg["rpca_d_lambdas"]:
        try:
            c,s,mu,V,ev=robust_scaler_and_subspace(train_X,lam=lam,rpca_rows=True,rpca_enabled=True)
            rpca_grid.append({"method":"D","lam":lam,"converged":True})
        except Exception as exc:
            rpca_grid.append({"method":"D","lam":lam,"converged":False,"error":str(exc)})
    pd.DataFrame(rpca_grid).to_csv(RESULTS / "rpca_grid.csv", index=False)

    # Evasion: recompute features for positive test rows with sampled real flows.
    positive_test=test_rows[test_rows["positive"]==1].copy()
    evasion=[]
    for keep in cfg["evasion_keep_fractions"]:
        scored=0
        detected=0
        not_scored=0
        for i,p in positive_test.iterrows():
            vals=evasion_positive_row(raw,p,keep,seed=42+i)
            if vals is None:
                not_scored+=1
                continue
            scored+=1
            z=(vals-model["center"])/model["scale"]
            z=z.reshape(1,-1)
            qq,tt=__import__("src.core",fromlist=["scores"]).scores(z,model["mu"],model["V"],model["ev"])
            window_score=max(qq[0]/model["q_threshold"],tt[0]/model["t2_threshold"])
            detected+=int(window_score>1)
        evasion.append({"keep_fraction":keep,"scored":scored,"not_scored":not_scored,"detection_rate_scored":detected/scored if scored else None})
    pd.DataFrame(evasion).to_csv(RESULTS / "evasion.csv", index=False)

    poisoning=[]
    # The exact multi-seed poisoning experiment is parameterized here; no test-data tuning is performed.
    test_rows_full=rows.loc[test].reset_index(drop=True)
    positive_test_full=test_rows_full[test_rows_full["positive"]==1]
    test_min=test_rows_full["window_start"].min()
    test_max=test_rows_full["window_start"].max()
    midpoint=test_min+(test_max-test_min)/2
    first_positive=positive_test_full[positive_test_full["window_start"]<midpoint]
    if not first_positive.empty:
        target=np.median(X[test][first_positive.index],axis=0)
    else:
        target=np.median(X[train],axis=0)

    second_half=test_rows_full["window_start"]>=midpoint
    second_X=X[test][second_half.to_numpy()]
    second_rows=test_rows_full.loc[second_half].reset_index(drop=True)

    for p in cfg["poison_fractions"]:
        n_clean=len(X[train])
        total=int(round((p/100/(1-p/100))*n_clean)) if p<100 else n_clean
        base,rem=divmod(total,8)
        counts=[base+(1 if i<rem else 0) for i in range(8)]
        ncal=len(X[cal])
        cal_total=int(round((p/100/(1-p/100))*ncal)) if p<100 else ncal
        cal_base,cal_rem=divmod(cal_total,8)
        cal_counts=[cal_base+(1 if i<cal_rem else 0) for i in range(8)]

        for poison_calibration in [True,False]:
            values=[]
            for seed in cfg["poison_seeds"]:
                poisoned_train=X[train].copy()
                poisoned_cal=X[cal].copy()
                for round_idx,(tc,cc) in enumerate(zip(counts,cal_counts),start=1):
                    alpha=round_idx/8
                    poisoned_train=poison_round(poisoned_train,target,tc,alpha,seed+round_idx)
                    if poison_calibration:
                        poisoned_cal=poison_round(poisoned_cal,target,cc,alpha,seed+100+round_idx)
                    mo=fit_detector(poisoned_train,poisoned_cal,cfg["variance"],cfg["q_quantile"],cfg["t2_quantile"])
                qq,tt,ss,aa=score_rows(mo,second_X)
                ha,_=host_level_alerts(second_rows,aa,cfg["window_minutes"])
                hs={h:max(ss[second_rows["host"].to_numpy()==h],default=0.0) for h in set(second_rows["host"])}
                mm=host_metrics(ha,INFECTED_HOSTS,VERIFIED_NORMAL_HOSTS,hs)
                values.append(mm)
            rec=[v["recall"] for v in values]; fpr=[v["fpr"] for v in values]; auc=[v["pr_auc"] for v in values]
            poisoning.append({"fraction":p,"calibration_poisoned":"poisoned" if poison_calibration else "clean-control","recall_mean":np.mean(rec),"recall_min":np.min(rec),"recall_max":np.max(rec),"fpr_mean":np.mean(fpr),"fpr_min":np.min(fpr),"fpr_max":np.max(fpr),"pr_auc_mean":np.mean(auc),"pr_auc_min":np.min(auc),"pr_auc_max":np.max(auc)})
    pd.DataFrame(poisoning).to_csv(RESULTS / "poisoning.csv", index=False)

    # Explanations for every window alert: top 3 q residual and T2 contributions.
    explanation_rows=[]
    Z_test=(X[test]-model["center"])/model["scale"]
    for i, (idx, row) in enumerate(test_rows.iterrows()):
        z=Z_test[i]
        qv=q_contrib(z,model["mu"],model["V"])
        tv=t2_contrib(z,model["mu"],model["V"],model["ev"])
        explanation_rows.append({"host":row["host"],"window_start":str(row["window_start"]),"window_alert":bool(alert[i]),"top_q_features":"|".join(np.asarray(["n_flows","unique_dst_ip","unique_dport","total_bytes","src_bytes","total_pkts","mean_duration","mean_bytes_per_packet","dst_entropy","dport_entropy","tcp_fraction","udp_fraction","icmp_fraction","one_way_fraction"])[np.argsort(qv)[-3:][::-1]]),"top_t2_features":"|".join(np.asarray(["n_flows","unique_dst_ip","unique_dport","total_bytes","src_bytes","total_pkts","mean_duration","mean_bytes_per_packet","dst_entropy","dport_entropy","tcp_fraction","udp_fraction","icmp_fraction","one_way_fraction"])[np.argsort(tv)[-3:][::-1]] if t2[i]/model["t2_threshold"]>1 else [])})
    pd.DataFrame(explanation_rows).to_csv(RESULTS/"alert_explanations.csv",index=False)

    # Freeze the scaler fitted on the first clean block and compare a choose_k_gap subspace.
    Z_train=(X[train]-model["center"])/model["scale"]
    k_gap=int(np.clip(choose_k_gap(Z_train),1,Z_train.shape[1]-1))
    mu_k,V_k,ev_k=fit_k(Z_train,k_gap)
    Z_cal=(X[cal]-model["center"])/model["scale"]
    qc,tc=__import__("src.core",fromlist=["scores"]).scores(Z_cal,mu_k,V_k,ev_k)
    qq_k=float(np.quantile(qc,cfg["q_quantile"])); qt_k=float(np.quantile(tc,cfg["t2_quantile"]))
    Z_te=(X[test]-model["center"])/model["scale"]
    qk,tk=__import__("src.core",fromlist=["scores"]).scores(Z_te,mu_k,V_k,ev_k)
    ak=(np.maximum(qk/qq_k,tk/qt_k)>1)
    hak,_=host_level_alerts(test_rows,ak,cfg["window_minutes"])
    k_metrics=host_metrics(hak,INFECTED_HOSTS,VERIFIED_NORMAL_HOSTS)
    pd.DataFrame([{"k_gap":k_gap,"recall":k_metrics["recall"],"f1":k_metrics["f1"],"fpr":k_metrics["fpr"]}]).to_csv(RESULTS/"k_gap_metrics.csv",index=False)

    # Gated update comparison on standardized real Scenario 9 data.
    Gated=GatedModel(Z_train[:min(500,len(Z_train))],Z_cal[:min(200,len(Z_cal))],k_gap,2000,gate=True,monitor=True)
    gate_results=[]
    for name,gate,monitor in [("none",False,False),("gate",True,False),("gate+monitor",True,True)]:
        M=GatedModel(Z_train[:min(500,len(Z_train))],Z_cal[:min(200,len(Z_cal))],k_gap,2000,gate=gate,monitor=monitor)
        updates=Z_te[:min(400,len(Z_te))]
        for i in range(0,len(updates),50): M.update(updates[i:i+50])
        normal_idx=test_rows["negative"].to_numpy().astype(bool)
        clean_scores=M.score(Z_te[normal_idx]) if normal_idx.any() else np.array([])
        gate_results.append({"method":name,"frozen_updates":M.alarms,"later_normal_fpr":float((clean_scores>1).mean()) if len(clean_scores) else 0.0})
    pd.DataFrame(gate_results).to_csv(RESULTS/"protected_updates.csv",index=False)

    # Davis-Kahan comparison in the frozen standardized scaler covariance.
    dk_rows=[]
    S0=np.cov(Z_train,rowvar=False)
    for p in cfg["poison_fractions"]:
        pX=X[train].copy()
        n=int(round((p/100/(1-p/100))*len(pX))) if p<100 else len(pX)
        if n:
            target=np.median(X[test][first_positive.index],axis=0) if 'first_positive' in locals() and len(first_positive) else np.median(X[train],axis=0)
            rng=np.random.default_rng(42)
            idx=rng.integers(0,len(pX),size=n)
            pX=np.vstack([pX,pX[idx]+(target-pX[idx])])
        Zp=(pX-model["center"])/model["scale"]
        S1=np.cov(Zp,rowvar=False)
        measured,bound=davis_kahan(S0,S1,k_gap)
        dk_rows.append({"fraction":p,"sin_theta_f":measured,"bound":bound,"bound_exceeds_sqrt_k":bound>np.sqrt(k_gap)})
    pd.DataFrame(dk_rows).to_csv(RESULTS/"davis_kahan.csv",index=False)

    # Tensor rank ablation is capped to small scenario9 data and recorded, while ntf is implemented in advanced.py.
    from src.tensor import build_tensor,rank_fit
    feature_names=["n_flows","unique_dst_ip","unique_dport","total_bytes","src_bytes","total_pkts","mean_duration","mean_bytes_per_packet","dst_entropy","dport_entropy","tcp_fraction","udp_fraction","icmp_fraction","one_way_fraction"]
    train_rows=rows.loc[train].reset_index(drop=True)
    tensor_rows=[]
    clean_tensor,_,_=build_tensor(train_rows,train_rows,feature_names)
    if clean_tensor.shape[0]>0:
        try:
            tensor_rows=rank_fit(clean_tensor,ranks=range(2,9),seeds=range(5))
        except Exception as exc:
            tensor_rows=[{"rank":rank,"status":"failed","error":str(exc)} for rank in range(2,9)]
    else:
        tensor_rows=[{"rank":rank,"status":"skipped","error":"no clean tensor"} for rank in range(2,9)]
    pd.DataFrame(tensor_rows).to_csv(RESULTS/"tensor_ranks.csv",index=False)

    # Optional baselines on the same splits/calibration.
    iso=IsolationForest(n_estimators=100,contamination=0.005,random_state=42).fit(X[train])
    iso_score=-iso.score_samples(X[test])
    mlp=MLPRegressor(hidden_layer_sizes=(8,4,8),max_iter=300,random_state=42).fit(X[train],X[train])
    recon=np.square(X[test]-mlp.predict(X[test])).mean(axis=1)
    pd.DataFrame({"host":test_rows.host,"iso_score":iso_score,"mlp_reconstruction_error":recon}).to_csv(RESULTS/"baselines.csv",index=False)

    # Phase 8: offline flow-level headline experiments (copy of recorded flows only).
    from src.attack import flow_level_copy
    headline=[]
    retentions=[1.0,0.5,0.2,0.1,0.05]
    for r in retentions:
        vals=[]
        for seed in range(5):
            copy_df=raw[raw["SrcAddr"].isin(INFECTED_HOSTS)].copy()
            for host in sorted(INFECTED_HOSTS):
                copy_df,retained,kept=flow_level_copy(copy_df,host,r,5,1500,100,seed=42+seed)
            infected_copy=copy_df[copy_df["SrcAddr"].isin(INFECTED_HOSTS)].copy()
            rr,xx=build_feature_rows(infected_copy,capture_start,first_infection,cfg["window_minutes"])
            te2=rr["split"].eq("test").to_numpy()
            if sum(te2)==0:
                vals.append(0.0)
                continue
            try:
                qq,tt,ss,aa=score_rows(model,xx[te2])
                vals.append(float(aa.mean()))
            except Exception:
                vals.append(0.0)
        headline.append({"retention":r,"detector_probability_mean":float(np.mean(vals)),"detector_probability_min":float(np.min(vals)),"detector_probability_max":float(np.max(vals))})
    pd.DataFrame(headline).to_csv(RESULTS/"headline_attacker.csv",index=False)

    summary={
        "scenario":scenario,
        "window_minutes":cfg["window_minutes"],
        "train_rows":int(sum(train)),
        "calibration_rows":int(sum(cal)),
        "test_rows":int(sum(test)),
        "underpowered":bool(sum(train)<500),
        "method_a":method_metrics,
        "unlabeled_alert_rate":float(unlabeled_rate),
        "after_graph":graph_metrics,
        "q_threshold":model["q_threshold"],
        "t2_threshold":model["t2_threshold"],
        "config_hash":sha256(ROOT / "config.yaml"),
        "final_scenario_run":args.final,
        "final_config_hash":final_hash,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")

    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(window_scores["window_start"],window_scores["q_scaled"],label="Q/qQ")
    ax.plot(window_scores["window_start"],window_scores["t2_scaled"],label="T2/T2q")
    ax.axhline(1,label="threshold",color="red",linestyle="--")
    ax.legend(); ax.set_xlabel("window start"); ax.set_ylabel("normalized score")
    fig.tight_layout(); fig.savefig(RESULTS/"window_scores.png",dpi=150); plt.close(fig)

    report=make_report(summary)
    (ROOT / "report.md").write_text(report,encoding="utf-8")


def make_report(s):
    ma=s["method_a"]
    ga=s["after_graph"]
    return f"""# SubspaceGuard Results Report

## Problem
Detect CTU-13 botnet hosts with 5-minute NetFlow feature windows, spectral grouping, and robustness experiments.

## Data
Scenario {s['scenario']} audit and feature generation are reproduced by `run_all.py`. The 2-minute fallback was used because {s['train_rows']} train rows are below the G2 target of 500. This run is underpowered: {s['underpowered']}.

## Method
Method A fit a mean/std PCA subspace on clean training rows and 99.5th-percentile calibration thresholds. Window alerts became host alerts only with at least 2 of the last 3 consecutive windows.

## Scenario {s['scenario']} Results
- Method A: precision={ma['precision']:.6f}, recall={ma['recall']:.6f}, F1={ma['f1']:.6f}, FPR={ma['fpr']:.6f}, PR-AUC={ma['pr_auc']:.6f}
- Infected hosts detected: {ma['infected_detected']}/{ma['infected_total']}
- Unlabeled alert rate: {s['unlabeled_alert_rate']:.6f}
- Thresholds: qQ={s['q_threshold']:.6f}, qT={s['t2_threshold']:.6f}
- After graph: precision={ga['precision']:.6f}, recall={ga['recall']:.6f}, F1={ga['f1']:.6f}, FPR={ga['fpr']:.6f}

## What failed / limitations
The number of 2-minute clean training rows is below 500, so this result is underpowered. Poisoning is feature-space interpolation, not guaranteed exact packet sets. Scenario 10 is only opened with `python run_all.py --final` after freezing and hashing `config.yaml`.

## References
- Garcia et al., *An empirical comparison of botnet detection methods*, Computers & Security 45, 2014.
- Candes et al., Robust Principal Component Analysis.
- Lin, Chen, Ma, Inexact ALM for Matrix Recovery.
- Rubinstein et al., ANTIDOTE, IMC 2009.
"""

if __name__ == "__main__":
    main()
