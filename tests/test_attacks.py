import numpy as np

from src.core import rpca
from src.attack import poison_training_rows, poison_round


def test_poison_fraction_schedule_and_rows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 14))
    _, schedule = poison_training_rows(X, X.mean(axis=0), [0, 1, 5])
    assert schedule[0] == [0]*8
    assert sum(schedule[5]) == 5
    Y = poison_round(X, X.mean(axis=0), 10, 0.5, 42)
    assert Y.shape == (110, 14)


def test_rpca_convergence_is_reported():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 14))
    L, S, info = rpca(X, lam=1/np.sqrt(max(X.shape)), rows=True)
    assert isinstance(info["converged"], bool)
