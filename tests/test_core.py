import numpy as np
from src.core import *
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
rng = np.random.default_rng(0)

def test_pca_matches_sklearn():
    X = rng.normal(size=(300, 8)) @ rng.normal(size=(8, 8))
    mu, V, ev = fit_subspace(X, 0.95)
    p = PCA(n_components=V.shape[1], svd_solver="full").fit(X)
    assert np.allclose(ev, p.explained_variance_)
    assert np.allclose(V @ V.T, p.components_.T @ p.components_)
    q, t2 = scores(X, mu, V, ev)
    assert np.allclose(q, ((X - p.inverse_transform(p.transform(X)))**2).sum(1))

def test_rpca_recovers_sparse_corruption():
    n, d, r = 200, 100, 5
    L0 = rng.normal(size=(n, r)) @ rng.normal(size=(r, d))
    S0 = np.zeros((n, d)); m = rng.random((n, d)) < 0.05
    S0[m] = rng.choice([-10, 10], size=m.sum())
    L, S, info = rpca(L0 + S0)
    e = np.linalg.norm(L - L0) / np.linalg.norm(L0)
    print("PCP", info, "rel_err_L", e, "rank", np.linalg.matrix_rank(L, 1e-6))
    assert info["converged"] and e < 1e-5

def test_row_variant_finds_bad_rows():
    n, d, r = 300, 20, 3
    M = rng.normal(size=(n, r)) @ rng.normal(size=(r, d))
    bad = np.arange(15); M[bad] = 6 * rng.normal(size=(15, d))
    L, S, info = rpca(M, lam=0.3, rows=True)
    nr = np.linalg.norm(S, axis=1)
    top = set(np.argsort(nr)[-15:])
    print("rows", info, "hits", len(top & set(bad)))
    assert info["converged"] and len(top & set(bad)) == 15

def test_spectral():
    A = np.zeros((31, 31))
    for g in range(3):
        i = slice(10 * g, 10 * g + 10); A[i, i] = 1
    A[0, 10] = A[10, 0] = A[10, 20] = A[20, 10] = 0.05
    np.fill_diagonal(A, 0)          # node 30 is isolated
    keep, w, U = laplacian_eig(A)
    k = choose_k(w)
    assert len(keep) == 30 and k == 3 and w.min() > -1e-9 and w.max() <= 2 + 1e-9
    E = U[:, :k]; E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    lab = KMeans(k, n_init=20, random_state=0).fit_predict(E)
    assert all(len(set(lab[10*g:10*g+10])) == 1 for g in range(3)) and len(set(lab)) == 3

def test_edge_cases():
    X = np.c_[rng.normal(size=100), np.ones(100), np.zeros(100)]
    for rob in (False, True):
        c, s = fit_scaler(X, rob); assert np.isfinite((X - c) / s).all()
    L, S, i = rpca(np.zeros((5, 4))); assert not L.any() and i["converged"]
    assert choose_k(np.array([0.0])) == 1
    try:
        fit_subspace(np.ones((10, 3))); raise AssertionError("expected ValueError")
    except ValueError:
        pass

for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
    f(); print("PASS", f.__name__)
