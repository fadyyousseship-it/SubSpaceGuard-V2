import numpy as np
from scipy.linalg import subspace_angles
from src.core import *
from src.advanced import *
rng = np.random.default_rng(1)
A = rng.normal(size=(3, 10))
def clean(n): return rng.normal(size=(n, 3)) @ A + 0.3 * rng.normal(size=(n, 10))
Z = clean(2000); k = choose_k_gap(Z); mu, V, ev = fit_k(Z, k)
q, t = scores(clean(2000), mu, V, ev); qq, qt = np.percentile(q, 99.5), np.percentile(t, 99.5)

def test_contributions_sum():
    z = rng.normal(size=10) * 4
    q1, t1 = scores(z[None], mu, V, ev)
    assert np.isclose(q_contrib(z, mu, V).sum(), q1[0]) and np.isclose(t2_contrib(z, mu, V, ev).sum(), t1[0])

def test_angles_match_scipy():
    a = np.linalg.qr(rng.normal(size=(10, 3)))[0]; b = np.linalg.qr(rng.normal(size=(10, 3)))[0]
    assert np.allclose(np.sort(principal_angles(a, b)), np.sort(np.degrees(subspace_angles(a, b))))

def test_davis_kahan_holds():
    for _ in range(500):
        X = rng.normal(size=(50, 6)) * rng.uniform(0.1, 3, 6)
        S0 = np.cov(X, rowvar=False)
        N = rng.normal(size=(6, 6)) * rng.uniform(0, 0.5)
        lhs, rhs = davis_kahan(S0, S0 + (N + N.T) / 2, int(rng.integers(1, 6)))
        assert lhs <= rhs + 1e-8

def test_mixture_covariance_identity():
    a, b = clean(900), clean(100) + 3
    p = 100 / 1000
    c = lambda X: np.cov(X, rowvar=False, bias=True)
    dm = b.mean(0) - a.mean(0)
    assert np.allclose(c(np.vstack([a, b])), (1-p)*c(a) + p*c(b) + p*(1-p)*np.outer(dm, dm))

def test_mimicry():
    z = mu + 8 * rng.normal(size=10)
    assert max(scores(z[None], mu, V, ev)[0][0] / qq, scores(z[None], mu, V, ev)[1][0] / qt) > 1
    x, dist = mimicry(z, mu, V, ev, qq, qt)
    q1, t1 = scores(x[None], mu, V, ev)
    assert q1[0] <= qq * 1.000001 and t1[0] <= qt * 1.000001 and 0 < dist <= np.linalg.norm(z - mu)
    free = np.ones(10, bool); free[:2] = False
    x2, d2 = mimicry(mu + np.eye(10)[5] * 8, mu, V, ev, qq, qt, free=free)
    assert x2 is not None and np.allclose(x2[:2], mu[:2])
    none = np.zeros(10, bool); none[0] = True
    assert mimicry(mu + 50 * np.ones(10), mu, V, ev, qq, qt, free=none)[0] is None
    cand = mu + rng.normal(size=(100000, 10)) @ np.diag(np.full(10, 2.0))
    qc, tc = scores(cand, mu, V, ev); ok = (qc <= qq) & (tc <= qt)
    assert np.linalg.norm(cand[ok] - z, axis=1).min() >= dist - 1e-4

def test_gate_and_monitor_against_slow_poisoning():
    anchor, calib = clean(1000), clean(1000)
    target = mu + 9 * np.linalg.svd(Z - mu)[2][-1]
    res = {}
    for name, g, m in [("none", False, False), ("gate", True, False), ("gate+monitor", True, True)]:
        M = GatedModel(anchor, calib, k, 2000, gate=g, monitor=m)
        for r in range(1, 21):
            batch = clean(200); poison = batch[:60] + (r / 20) * (target - batch[:60])
            M.update(np.vstack([batch, poison]))
        res[name] = (float(M.score(target[None])[0]), M.alarms, drift(M.ref, M.model))
        print(name, "target_score=%.2f alarms=%d angle=%.1f" % (res[name][0], M.alarms, res[name][2]["angle"]))
    assert res["none"][0] < res["gate"][0] + 1e-9

def test_defense_aware_attacker():
    anchor, calib = clean(1000), clean(1000)
    dirs = {"inside": V[:, 0], "outside": np.linalg.svd(Z - mu)[2][-1]}
    for dname, u in dirs.items():
        target = mu + 15 * u
        for name, m in [("gate", False), ("gate+monitor", True)]:
            M = GatedModel(anchor, calib, k, 2000, gate=True, monitor=m)
            s0 = M.score(target[None])[0]
            for r in range(40):
                p = boundary_point(M, target)
                assert M.score(p[None])[0] <= 0.99 + 1e-9
                M.update(np.vstack([clean(200), p + 0.05 * rng.normal(size=(100, 10))]))
            s1 = M.score(target[None])[0]
            print(dname, name, "target score %.1f -> %.1f, alarms=%d, angle=%.1f" % (s0, s1, M.alarms, drift(M.ref, M.model)["angle"]))
            if m:
                assert s1 > 1 and M.alarms > 0
            elif dname == "inside":
                assert s1 <= 1

def test_monitor_quiet_on_clean():
    M = GatedModel(clean(1000), clean(1000), k, 2000)
    for _ in range(20): M.update(clean(200))
    print("clean alarms", M.alarms, "of 20")

def test_ntf():
    F0 = [rng.random((n, 3)) for n in (20, 8, 15)]
    X = np.einsum("ir,jr,kr->ijk", *F0)
    F, h = ntf(X, 3, iters=3000, tol=1e-9)
    print("ntf rel_err", h[-1])
    assert h[-1] < 0.02 and all((f >= 0).all() for f in F) and all(b <= a + 1e-9 for a, b in zip(h, h[1:]))
