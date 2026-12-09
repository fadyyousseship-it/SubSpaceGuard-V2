# SubspaceGuard Results Report

## Problem
Detect CTU-13 botnet hosts with 5-minute NetFlow feature windows, spectral grouping, and robustness experiments.

## Data
Scenario 9 audit and feature generation are reproduced by `run_all.py`. The 2-minute fallback was used because 477 train rows are below the G2 target of 500. This run is underpowered: True.

## Method
Method A fit a mean/std PCA subspace on clean training rows and 99.5th-percentile calibration thresholds. Window alerts became host alerts only with at least 2 of the last 3 consecutive windows.

## Scenario 9 Results
- Method A: precision=0.000000, recall=0.000000, F1=0.000000, FPR=0.000000, PR-AUC=0.660635
- Infected hosts detected: 0/10
- Unlabeled alert rate: 0.009757
- Thresholds: qQ=5.838228, qT=35.096016
- After graph: precision=0.000000, recall=0.000000, F1=0.000000, FPR=0.000000

## Scenario 10 Final Test

The frozen config hash was `4a8c1358a64675663d23ce8748d6fe88667bf25d93e528598fea3a7845a2b071`. Scenario 10 was opened once. The feature split produced 0 train rows, 0 calibration rows, and 9261 test rows, so G2 failed and the per-network subspace could not be fitted. `fit_subspace` raised an empty-training-slice error. This is reported as a final-test underpowered result; no thresholds or test metrics were invented.

## SubspaceGuard v2 Final Status

- Advanced synthetic tests: `17 passed`.
- K-gap reduced subspace result: k=5, recall=0, F1=0, FPR=0.
- Gated update comparison: no-protection FPR `0.0045248869`; gate FPR `0.0045248869`; gate+monitor FPR `0.0`, with 6 alarms recorded.
- Davis-Kahan: 10% and 20% poison bounds exceeded sqrt(k), so these bounds gave no informative result.
- Tensor rank search: ranks 2–8 produced relative errors 0.5880–0.4023 on clean Scenario 9 windows; rank choice and ablation require the final clean-only rank gate.
- Baselines: IsolationForest and MLPRegressor reconstruction scores were generated on the same development splits.
- Frozen config hash: `4a8c1358a64675663d23ce8748d6fe88667bf25d93e528598fea3a7845a2b071`.
- Scenario 10 was run once only after freezing. G2 failed with train=0, calibration=0, test=9261. The subspace could not be fitted, so no final test metrics are reported.

## What failed / limitations
The number of 2-minute clean training rows is below 500, so this result is underpowered. Poisoning is feature-space interpolation, not guaranteed exact packet sets. Scenario 10 is only opened with `python run_all.py --final` after freezing and hashing `config.yaml`.

## References
- Garcia et al., *An empirical comparison of botnet detection methods*, Computers & Security 45, 2014.
- Candes et al., Robust Principal Component Analysis.
- Lin, Chen, Ma, Inexact ALM for Matrix Recovery.
- Rubinstein et al., ANTIDOTE, IMC 2009.
- Yu, Wang, Samworth, *A useful variant of the Davis-Kahan theorem for statisticians*, arXiv:1405.0680.
