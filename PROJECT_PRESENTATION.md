# SubspaceGuard v2 — ملف شرح المشروع للحكام والمناقشة

> هذا الملف مصمم ليُطبع أو يُعرض كـ presentation narrative. كل الأرقام الموجودة أدناه مأخوذة من نتائج المشروع الحالية؛ لا يوجد رقم متوقع أو مُستنتج بشكل تخميني.

## 1. عنوان المشروع والفكرة باختصار

SubspaceGuard v2 نظام يكتشف مضيفات botnet من سجلات NetFlow ثنائية الاتجاه، ويشرح سبب إنذار كل مضيف، ويربط المضيفات المتشابهة، ويقيس مقاومة النظام لسمات مهاجم يعرف تفاصيل النظام. المشروع يعمل offline فقط على ملفات `.binetflow` المسجلة؛ لا يرسل أي traffic ولا يشغّل malware ولا ينفذ network scanning.

الهدف ليس القول إن كل جهاز مجهول تلقائيًا botnet. النظام يستخدم تعريفات دقيقة:

- **Positive**: مضيف infected معروف وفيه From-Botnet flow في الـ time window.
- **Negative**: مضيف من قائمة normal hosts الموثقة فقط.
- **Unlabeled**: أي صف آخر؛ لا يُعامل كـ normal ولا يُستخدم كـ false positive.

## 2. المشكلة العلمية

يتمثل الخطر في اكتشاف سلوك شبكة موزع. المضيفات العشرة المصابة في CTU-13 ليست عقدًا منفصلة فقط؛ هي VMs متشابهة تعمل في نفس البيئة، ولذلك يمكن اكتشافها إما كـ anomalous points أو كمجموعة تشترك في destinations وأنماط اتصال.

المشروع يربط بين أربعة مجالات رياضية:

1. PCA وSVD لتعلم subspace طبيعي للـ clean traffic.
2. $Q$ وHotelling $T^2$ لقياس البعد عن النموذج الداخلي وحركة النقطة داخل النموذج.
3. Spectral clustering لتجميع المضيفات حسب resemblance of communication.
4. Robust PCA وprincipal angles وDavis–Kahan لدراسة التسميم والحماية والتحديث.

## 3. نوع البيانات وبيئة التشغيل

البيانات CTU-13:

- Scenario 9 للتطوير: `capture20110817.binetflow`.
- Scenario 10 للاختبار النهائي مرة واحدة بعد freeze الإعدادات.
- المقارنة كلها CPU-only، باستخدام 8 GB RAM أو أقل.

Expected columns:

```text
StartTime, Dur, Proto, SrcAddr, Sport, Dir, DstAddr, Dport,
State, sTos, dTos, TotPkts, TotBytes, SrcBytes, Label
```

`Sport` و`Dport` تُقرأ كـ strings لأن القيم قد تكون فارغة أو hexadecimal. عناوين IP والـ Label ليست features؛ هي identifiers وground truth فقط.

## 4. شرح الـ data pipeline

### 4.1 Windows

كل feature row يمثل:

```text
(internal source host in 147.32.0.0/16, aligned time window)
```

الـ window الافتراضي هو 5 دقائق. فقط المضيفات ذات 5 flows مصدرية على الأقل تُحتفظ بها.

CTU timestamps هي UTC-like؛ مواقيت CEST في البرومبت تُحوّل بطرح ساعتين قبل مزامنة أول infection والـ windows.

### 4.2 الـ 14 feature

Features الخمسة عشر؟ في الحقيقة المصفوفة تحتوي 14 feature فقط:

الـ first eight هي log1p for:

1. `n_flows`
2. `unique_dst_ip`
3. `unique_dport`
4. `total_bytes`
5. `src_bytes`
6. `total_pkts`
7. `mean_duration`
8. `mean_bytes_per_packet`

والـ remaining six:

9. normalized entropy of `DstAddr`
10. normalized entropy of `Dport`
11. TCP fraction
12. UDP fraction
13. ICMP fraction
14. one-way flow fraction

Normalized entropy:

$$
H_{\text{norm}} = \frac{-\sum_i p_i \log_2 p_i}{\log_2 m}
$$

وهي صفر عند $m \le 1$.

### 4.3 splitting

النظام يقسم حسب الوقت لا حسب عشوائية rows:

- Clean: windows تنتهي قبل أو عند `T0`.
- Train: أول 70% من clean windows.
- Calibration: آخر 30% من clean windows.
- Test: windows تبدأ عند أو بعد `T0`.
- Window straddling `T0`: تُسقط ولا تظهر في أي split.

هذا يمنع Shuffle leakage ويجعل threshold calibration منفصلة عن تدريب PCA.

## 5. Phase 1 — data audit

For Scenario 9:

- `columns_match = True`
- Rows: `1632783`
- Min StartTime: `2011-08-17 11:34:49.436881`
- Max StartTime: `2011-08-17 16:17:17.033658`
- Raw first From-Botnet: `2011-08-17 12:28:41.718300`
- All 10 infected hosts appeared in source or destination fields.

فرق الساعتين في بداية infection كان timezone mismatch وليس flow حدث قبل التثقيف؛ بعد تحويل CEST إلى UTC زادت بضع دقائق فقط بعد infection UTC.

## 6. Phase 2 — feature and split gate

بالـ 5-minute window:

- feature rows: `5146`
- train rows: `217`
- calibration rows: `203`
- test rows: `4726`
- positive rows: `190`
- negative rows: `124`

النظام طبق fallback المطلوب لـ 2-minute:

- feature rows: `8563`
- train rows: `477`
- calibration rows: `251`
- test rows: `7835`
- positive rows: `440`
- negative rows: `238`
- 4 clean windows فقط

Gate G2 says at least 500 train rows. لذلك 477 means underpowered. المشروع أكمل فقط كمعلومة وكتب نتيجة negative ولم ينفذ tune جديد لجعلها تمر.

## 7. PCA subspace detector

### 7.1 Standardization

أولا تُدرج scaler على train فقط:

$$
c_j = \text{mean}(X_j), \qquad s_j = \text{std}(X_j)
$$

وحيث variance tiny يُثبت scale عند 1.

$$
Z = \frac{X-c}{s}
$$

### 7.2 SVD

نمرر centered matrix:

$$
Z_c = Z-\mu
$$

إلى SVD:

$$
Z_c = U\Sigma V^T
$$

Eigenvalues approximated from singular values:

$$
\lambda_i = \frac{s_i^2}{n-1}
$$

يختار عدد components بحيث cumulative variance = 95%، مع rank guards.

### 7.3 $Q$ residual

إذا كانت $V$ هي PCA subspace basis:

$$
P = VV^T
$$

$$
y=z-\mu
$$

$$
Q(y)=\|(I-P)y\|^2
$$

$Q$ يقيس المسافة خارج الـ subspace؛ أي pattern جديد لا يُحاكى بالـ PCA components يظهر هنا.

### 7.4 $T^2$ inside-subspace

$$
T^2(y)=\sum_i \frac{(v_i^Ty)^2}{\lambda_i}
$$

هذا يقيس تحرك النقطة داخل principal components مع normalization بواسطة variance.

### 7.5 Thresholds

من calibration only:

$$
q_Q = \text{percentile}_{99.5}(Q_{cal}), \qquad
q_T = \text{percentile}_{99.5}(T^2_{cal})
$$

الـ score:

$$
score = \max(Q/q_Q, T^2/q_T)
$$

إنذار window occurs when $score > 1$.

Host alert occurs only if at least 2 alerted windows exist among 3 consecutive windows.

## 8. Scenario 9 Method A result

النتائج الحقيقية الموجودة:

- precision: `0.0`
- recall: `0.0`
- F1: `0.0`
- FPR: `0.0`
- PR-AUC: `0.6606349206349207`
- infected hosts detected: `0/10`
- unlabeled window alert rate: `0.009757457485363814`
- $q_Q$: `5.838228417447912`
- $q_T$: `35.096016391741784`

معنى هذه النتيجة: النظام لم يكشف أي positive host حسب host-level rule، مع zero false-positive relative to verified normal؛ لكن PR-AUC ليس صفر. لذلك لا نعلن نجاحًا ويجب تفسير النتائج في سياق underpowered training.

## 9. Graph phase

لكل 30-minute test slice:

1. العقد المضيفة هي internal hosts التي فيها 5 flows source على الأقل.
2. BTF-IDF-like matrix is built:

$$
B_{h,d}=\log(1+c_{h,d})\log(N_h/df_d)
$$

3. destinations appearing in only one host are removed.
4. rows تُعمل لها $L_2$ normalize.
5. adjacency:

$$
A=BB^T
$$

6. diagonal تُصفر والعناصر below threshold تُصفر.

### Normalized Laplacian

$$
L_s=I-D^{-1/2}AD^{-1/2}
$$

Eigenvectors الأولى تُستخدم في spectral embedding؛ rows تُعمل normalize؛ ثم KMeans with 20 starts and seed 42.

A cluster suspicious if:

- at least 3 hosts;
- at least 50% detector-alerted.

Final alert is detector host alert AND suspicious graph membership.

Threshold sensitivity tested at 0.1, 0.2, 0.3. Current recorded graph result reports 0 suspicious-host set, because detector baseline detected 0 host; therefore graph fusion did not improve infected recall.

## 10. Phase 5 — poisoning and evasion

### Robust defenses

- A: mean/std + PCA.
- B: median/MAD + PCA.
- C: median/MAD + RPCA element-wise.
- D: median/MAD + RPCA row-wise.

RPCA decomposition:

$$
M=L+S
$$

مع:

$$
\min_{L,S}\|L\|_*+\lambda\|S\|_1
$$

Singular value thresholding is used to shrink singular values:

$$
D_\tau(X)=U\max(\sigma-\tau,0)V^T
$$

في row-wise RPCA، sparse corruption is enforced as anomalous row norms instead of element-wise entries.

### Poison threat model

Attacker can add rows to training stream; cannot delete or edit original clean rows.

For each fraction $p$, total added rows:

$$
n_{poison}=round\left(\frac{p}{1-p}n_{clean}\right)
$$

The poison is split across 8 rounds. Each round size is alpha times target interpolation:

$$
a + \frac{r}{8}(target-a)
$$

for r = 1,…,8.

### Real recorded poison results

Poison recall remained `0.0` over all recorded fractions. PR-AUC ranges:

- 0%: `0.7601373626373626`
- 1%: about `0.752864–0.760137`
- 2%: about `0.760137–0.769026`
- 5%: about `0.766956–0.775844`
- 10%: about `0.775844–0.784027`
- 20%: `0.7840262515262515`

Calibration poisoning and clean-calibration control behaved identically in the recorded run. This shows no extra degradation over the poison result, but cannot overturn baseline recall zero.

### Limitation

These are feature-space poison rows. Interpolating 14 feature values does not prove that there exists a set of real packets with exactly that feature vector.

### Evasion result

For a positive test row, random fractions 100/50/20/10/5% of real flows are retained and features recomputed.

Recorded detection rate:

- 100%: 0.0, scored 440
- 50%: 0.0, scored 430, not scored 10
- 20%: 0.0, scored 429, not scored 11
- 10%: 0.0, scored 409, not scored 31
- 5%: 0.0, scored 392, not scored 48

This is a negative evasion result; baseline detection was already 0 for host-level positives.

## 11. Alert explanations

For every alert window, the project reports:

- top 3 $Q$ feature contributions;

$$
q_j=(r_j)^2,
\qquad r=(I-VV^T)y
$$

- top 3 $T^2$ feature contributions when $T^2$ fires;

$$
t2_j=y_j(v_i(p_i/\lambda_i))
$$

Entries may be negative because $T^2$ contribution is a signed scalar involving $y$ and principal coordinates. Therefore it is a measure of direction, not only positive magnitude.

## 12. Advanced attacker and defenses

### A1 mimicry

Mimicry solves:

$$
\min_z \|z-z_{bot}\|^2
$$

subject to:

$$
Q(z)/q_Q \le margin,
\qquad T^2(z)/q_T \le margin,
\qquad lb \le z \le ub
$$

All-features-free is optimistic. Plausible feature bounds convert raw feasibility from standardized space and must also obey fraction feasibility:

$$
TCP+UDP+ICMP \le 1
$$

### A2 protected updating

A gated model uses:

- trusted first clean block as anchor;
- next clean block for calibration;
- accepted rows in sliding buffer;
- frozen thresholds;
- frozen scaler;
- fixed $k$ chosen by gap rule.

The four drift measures are:

- max principal angle;
- mean shift inside subspace;
- mean shift outside subspace;
- log eigenvalue change.

The angle alone misses variance-only poisoning, so all four are necessary.

### A4 boundary point attacker

A boundary attacker knows the gate and chooses a point nearest or toward the target while satisfying:

$$
score(p)\le0.99
$$

This is defense-aware, because every candidate is allowed to pass the gate.

### Davis–Kahan

For covariance $S_0$ and poisoned covariance $S_1$:

$$
\|\sin\Theta\|_F \le \frac{\|S_1-S_0\|}{gap}
$$

with the implementation reporting a useful bound variant. If the bound exceeds $\sqrt{k}$, it provides no informative upper bound and is marked accordingly.

## 13. Phase 8 — flow-level A3 and headline figure

The flow-level attacker operates only on a copy of recorded flows. Strategies include:

- retaining a fraction $r$ of bot flows;
- spreading kept flows over later windows;
- padding TotBytes and SrcBytes together;
- keeping packet counts consistent with at most 1500 bytes/packet;
- copying clean-period flows as cover flows.

For every result:

- retained fraction is original bot flows delivered within one hour divided by original bot flows;
- this is a proxy only, not proof of bot functionality;
- window and host detection probability are reported separately;
- rows below 5 flows are marked not scored;
- 5-seed range is used for the lower envelope.

## 14. Phase 9 — tensor view

Tensor shape:

$$
X\in\mathbb{R}^{host\times feature\times time}
$$

Train min/max are used for scaling; values are clipped to $[0,3]$; absent host-window values become zero.

CP rank $2$ to $8$ is fitted using multiplicative updates and evaluated over 5 seeds. Rank choice is based on clean data only: smallest rank after which relative-error improvement is below 5%.

Tensor remains only if it improves PR-AUC or lowers normal FPR at equal infected-host recall. It is not kept automatically; ablation decides.

## 15. Scenario 10 and frozen final test

Config YAML must be frozen and its hash recorded before the final test. The Scenario 10 data was opened one time under the previous v1 workflow. It failed G2:

- train: `0`
- calibration: `0`
- test: `9261`

Because clean period is only about 44 minutes, no final subspace could be fitted. No final metrics are invented.

For v2, Scenario 10 is only allowed after phases 6–9 are complete and the config is frozen.

## 16. Baselines

The optional baselines use the same splits and calibration:

- Isolation Forest: anomaly score.
- MLPRegressor autoencoder style: hidden `(8,4,8)`, reconstruction error.

Baselines are not used to tune any main threshold.

## 17. Dashboard

The Streamlit app is a replay interface only. It:

- labels content “replay of recorded 2011 traffic”;
- shows Q and T2 relative to thresholds;
- allows host selection;
- shows host status and graph membership;
- shows top alert features;
- offers a poison-level slider with precomputed results;
- works offline after `run_all.py` generates the CSV/PNG files.

## 18. Repository files

- `config.yaml`: all parameters.
- `src/core.py`: PCA, SVD, RPCA, Laplacian core math.
- `src/advanced.py`: k-gap, drift, principal angles, Davis–Kahan, mimicry, gated model, NTF.
- `src/features.py`: CTU feature extraction and splitting.
- `src/detect.py`: scoring and host alert rule.
- `src/graph.py`: spectral host graph.
- `src/attack.py`: poisoning and evasion.
- `src/tensor.py`: tensor construction and rank search.
- `src/evaluate.py`: metrics.
- `run_all.py`: reproduction entry point.
- `app.py`: offline replay dashboard.
- `tests/`: pytest gates.
- `results/`: tables and plots.
- `report.md`: concise paper/report.

## 19. Limitations

1. Underpowered Scenario 9 clean training sample with 477 rows.
2. Scenario 10 clean period produced no fit-ready clean rows.
3. Poisoned feature rows may have no exact real packet realization.
4. Flow evasion and flow copy experiments are offline reconstructions, not live attacks.
5. Mimicry is feature-space optimistic for the attacker.
6. Drift calibration bootstraps anchor rows and ignores time correlation.
7. An unrealistically strict drift monitor can freeze every update and stop adaptation.
8. Fused graph grouping is easy only if infected VMs share communication structure.

## 20. References

- Garcia et al., “An empirical comparison of botnet detection methods,” *Computers & Security* 45 (2014).
- Candes et al., Robust Principal Component Analysis.
- Lin, Chen, Ma, Inexact ALM for Matrix Recovery.
- Rubinstein et al., “ANTIDOTE,” IMC 2009.
- Yu, Wang, Samworth, *A useful variant of the Davis-Kahan theorem for statisticians*, arXiv:1405.0680.

## 21. Suggested 7-minute presentation script

**Minute 1 —** State that project is offline, does not execute malware or send traffic, and has an underpowered result rather than pretending success.

**Minute 2 —** Explain CTU-13 windows and 14 features.

**Minute 3 —** Derive SVD, $Q$, $T^2$, and threshold normalization.

**Minute 4 —** Explain graph fusion, Laplacian, and KMeans.

**Minute 5 —** Explain poisoning, RPCA, evasion, A1/A2/A4 and Davis–Kahan.

**Minute 6 —** Show real negative results and limitations.

**Minute 7 —** Explain headline flow-retention curve, tensor ablation, final test failure, and why underpowered data is scientifically valid.

## 22. Questions judges may ask

1. Why $Q$ and $T^2$ both needed?
2. Why not use Label as feature or shuffled label during validation?
3. Why 99.5 percentile calibration and 2 of 3 host rule?
4. Why spectral graph result is not a standalone detector?
5. How does robust PCA defend poisoning?
6. Why does Davis–Kahan bound become uninformative above $\sqrt{k}$?
7. How does the monitor reduce updates but can stop adaptation?
8. Why is retained bot-flow fraction only a proxy?
9. Why is tensor kept only if ablation improves?
10. Why Scenario 10 failure is not a tuning result?
