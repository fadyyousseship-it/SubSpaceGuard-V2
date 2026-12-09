import numpy as np
from scipy.optimize import minimize
from src.core import fit_subspace, scores

def choose_k_gap(Z, lo=0.85, hi=0.99):
    ev = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
    ev = np.maximum(ev, 0.0)
    cum = np.cumsum(ev) / ev.sum()
    ks = [k for k in range(1, len(ev)) if lo <= cum[k - 1] <= hi]
    if not ks:
        ks = [min(int(np.searchsorted(cum, lo) + 1), len(ev) - 1)]
    return max(ks, key=lambda k: (ev[k - 1] - ev[k]) / ev[0])

def fit_k(Z, k):
    mu = Z.mean(axis=0)
    _, sv, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    ev = sv**2 / (len(Z) - 1)
    if ev[k - 1] <= 1e-12:
        raise ValueError("k exceeds the rank of the data")
    return mu, Vt[:k].T, ev[:k]

def q_contrib(z, mu, V):
    y = z - mu
    r = y - V @ (V.T @ y)
    return r**2

def t2_contrib(z, mu, V, ev):
    y = z - mu
    return y * (V @ ((V.T @ y) / ev))

def principal_angles(V1, V2):
    c = np.linalg.svd(V1.T @ V2, compute_uv=False)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))

def drift(ref, cur):
    mu0, V0, ev0 = ref
    mu1, V1, ev1 = cur
    d = V0.T @ (mu1 - mu0)
    res = (mu1 - mu0) - V0 @ d
    return {"angle": float(principal_angles(V0, V1).max()),
            "mean_in": float(np.sqrt(np.sum(d**2 / ev0))),
            "mean_out": float(np.linalg.norm(res)),
            "eig": float(np.max(np.abs(np.log(ev1 / ev0))))}

def calibrate_drift(Z, ref, n_new, n_boot=500, q=99.0, seed=42):
    rng = np.random.default_rng(seed)
    k = ref[1].shape[1]
    out = [drift(ref, fit_k(Z[rng.integers(0, len(Z), n_new)], k)) for _ in range(n_boot)]
    return {m: float(np.percentile([o[m] for o in out], q)) for m in out[0]}

def davis_kahan(S0, S1, k):
    w0, U0 = np.linalg.eigh(S0)
    w1, U1 = np.linalg.eigh(S1)
    w0, U0, U1 = w0[::-1], U0[:, ::-1], U1[:, ::-1]
    gap = w0[k - 1] - w0[k]
    sin = np.sin(np.radians(principal_angles(U0[:, :k], U1[:, :k])))
    E = S1 - S0
    if gap <= 1e-12:
        return float(np.linalg.norm(sin)), float("inf")
    bound = 2 * min(np.sqrt(k) * np.linalg.norm(E, 2), np.linalg.norm(E)) / gap
    return float(np.linalg.norm(sin)), float(bound)

def mimicry(z_bot, mu, V, ev, qq, qt, free=None, lb=None, ub=None, margin=0.999):
    d = len(z_bot)
    free = np.ones(d, bool) if free is None else np.asarray(free, bool)
    lb = np.full(d, -np.inf) if lb is None else lb
    ub = np.full(d, np.inf) if ub is None else ub
    idx = np.flatnonzero(free)
    def full(x):
        z = z_bot.copy(); z[idx] = x; return z
    def con(x):
        q, t = scores(full(x)[None], mu, V, ev)
        return np.array([margin - q[0] / qq, margin - t[0] / qt])
    def jac(x):
        y = full(x) - mu
        p = V.T @ y
        gq = 2 * (y - V @ p) / qq
        gt = 2 * (V @ (p / ev)) / qt
        return -np.vstack([gq[idx], gt[idx]])
    bounds = [(None if np.isinf(lb[i]) else lb[i], None if np.isinf(ub[i]) else ub[i]) for i in idx]
    best = None
    starts = [np.clip(z_bot[idx], lb[idx], ub[idx]), np.clip(mu[idx], lb[idx], ub[idx])]
    for x0 in starts:
        r = minimize(lambda x: np.sum((x - z_bot[idx])**2), x0, jac=lambda x: 2 * (x - z_bot[idx]),
                     bounds=bounds, method="SLSQP", options={"maxiter": 500, "ftol": 1e-10},
                     constraints={"type": "ineq", "fun": con, "jac": jac})
        z = full(r.x)
        q, t = scores(z[None], mu, V, ev)
        ok = q[0] <= qq * (1 + 1e-6) and t[0] <= qt * (1 + 1e-6)
        ok = ok and np.all(z[idx] >= lb[idx] - 1e-8) and np.all(z[idx] <= ub[idx] + 1e-8)
        if ok and (best is None or np.linalg.norm(z - z_bot) < best[1]):
            best = (z, float(np.linalg.norm(z - z_bot)))
    return (None, float("inf")) if best is None else best

class GatedModel:
    """Anchor (trusted, never replaced) + sliding buffer of accepted rows, in a frozen scaler."""
    def __init__(self, Z_anchor, Z_calib, k, buffer_size, gate=True, monitor=True, q=99.5):
        self.anchor, self.k, self.size = Z_anchor, k, buffer_size
        self.gate, self.monitor = gate, monitor
        self.buf = np.empty((0, Z_anchor.shape[1]))
        self.ref = fit_k(Z_anchor, k)
        self.model = self.ref
        q_, t_ = scores(Z_calib, *self.ref)
        self.qq, self.qt = np.percentile(q_, q), np.percentile(t_, q)
        self.limits = calibrate_drift(Z_anchor, self.ref, len(Z_anchor))
        self.alarms = 0
    def score(self, Z):
        q, t = scores(Z, *self.model)
        return np.maximum(q / self.qq, t / self.qt)
    def update(self, Z_new):
        acc = Z_new[self.score(Z_new) <= 1] if self.gate else Z_new
        cand = np.vstack([self.buf, acc])[-self.size:]
        model = fit_k(np.vstack([self.anchor, cand]), self.k)
        d = drift(self.ref, model)
        if self.monitor and any(d[m] > self.limits[m] for m in d):
            self.alarms += 1
            return False, d
        self.buf, self.model = cand, model
        return True, d

def ntf(X, rank, iters=500, tol=1e-6, seed=42):
    """Non-negative CP decomposition of a 3-way tensor by multiplicative updates."""
    assert X.ndim == 3 and (X >= 0).all()
    rng = np.random.default_rng(seed)
    F = [rng.random((n, rank)) + 0.1 for n in X.shape]
    specs = ["ijk,jr,kr->ir", "ijk,ir,kr->jr", "ijk,ir,jr->kr"]
    hist, normX = [], np.linalg.norm(X)
    for it in range(iters):
        for m in range(3):
            a, b = [F[i] for i in range(3) if i != m]
            num = np.einsum(specs[m], X, a, b)
            den = F[m] @ ((a.T @ a) * (b.T @ b))
            F[m] *= num / (den + 1e-12)
        err = np.linalg.norm(X - np.einsum("ir,jr,kr->ijk", *F)) / normX
        hist.append(err)
        if it > 10 and hist[-2] - err < tol * hist[-2]:
            break
    return F, hist

def boundary_point(model, target, margin=0.99):
    """Defense-aware poison: farthest point from the model mean toward target that still passes the gate."""
    mu = model.model[0]
    s = model.score(target[None])[0]
    a = 1.0 if s <= margin else float(np.sqrt(margin / s))
    return mu + a * (target - mu)
