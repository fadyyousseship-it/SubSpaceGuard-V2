import numpy as np

def fit_scaler(X, robust=False):
    if robust:
        c = np.median(X, axis=0)
        s = 1.4826 * np.median(np.abs(X - c), axis=0)
        std = X.std(axis=0)
        s = np.where(s > 1e-9, s, std)
    else:
        c, s = X.mean(axis=0), X.std(axis=0)
    return c, np.where(s > 1e-9, s, 1.0)

def fit_subspace(Z, var=0.95):
    mu = Z.mean(axis=0)
    _, sv, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    ev = sv**2 / (len(Z) - 1)
    if ev[0] <= 1e-12:
        raise ValueError("training data has no variance")
    k = int(np.searchsorted(np.cumsum(ev) / ev.sum(), var) + 1)
    r = int((ev > ev[0] * 1e-10).sum())
    k = max(1, min(k, r, Z.shape[1] - 1))
    return mu, Vt[:k].T, ev[:k]

def scores(Z, mu, V, ev):
    Y = Z - mu
    P = Y @ V
    q = np.sum((Y - P @ V.T)**2, axis=1)
    t2 = np.sum(P**2 / ev, axis=1)
    return q, t2

def soft(X, tau):
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)

def svt(X, tau):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s = np.maximum(s - tau, 0.0)
    r = int((s > 0).sum())
    return (U[:, :r] * s[:r]) @ Vt[:r]

def row_shrink(X, tau):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X * np.maximum(1.0 - tau / np.maximum(n, 1e-12), 0.0)

def rpca(M, lam=None, rows=False, tol=1e-7, max_iter=500):
    if lam is None:
        lam = 1.0 / np.sqrt(max(M.shape))
    normF = np.linalg.norm(M)
    if normF == 0:
        return M.copy(), M.copy(), {"iters": 0, "converged": True, "err": 0.0}
    norm2 = np.linalg.norm(M, 2)
    dual = np.linalg.norm(M, axis=1).max() if rows else np.abs(M).max()
    Y = M / max(norm2, dual / lam)
    mu = 1.25 / norm2
    mu_max = mu * 1e7
    prox = row_shrink if rows else soft
    S = np.zeros_like(M)
    for it in range(1, max_iter + 1):
        L = svt(M - S + Y / mu, 1.0 / mu)
        S = prox(M - L + Y / mu, lam / mu)
        R = M - L - S
        Y = Y + mu * R
        mu = min(1.5 * mu, mu_max)
        err = np.linalg.norm(R) / normF
        if err < tol:
            return L, S, {"iters": it, "converged": True, "err": err}
    return L, S, {"iters": max_iter, "converged": False, "err": err}

def laplacian_eig(A):
    A = np.asarray(A, float)
    assert np.allclose(A, A.T) and (A >= 0).all()
    d = A.sum(axis=1)
    keep = np.flatnonzero(d > 0)
    A, d = A[np.ix_(keep, keep)], d[keep]
    Dm = 1.0 / np.sqrt(d)
    Ls = np.eye(len(d)) - Dm[:, None] * A * Dm[None, :]
    w, U = np.linalg.eigh((Ls + Ls.T) / 2)
    return keep, w, U

def choose_k(w, kmax=10):
    if len(w) < 2:
        return 1
    m = min(kmax, len(w) - 1)
    gaps = np.diff(w[:m + 1])
    return int(np.argmax(gaps) + 1)
