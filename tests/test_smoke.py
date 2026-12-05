"""Fast synthetic checks of the numpy pipeline in experiments/eval_real_images.py.

Run from the repository root:  python -m pytest tests   (or: python tests/test_smoke.py)
No datasets are needed.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import eval_real_images as ev  # noqa: E402


def _synthetic(seed=7, n=30):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3)); a4 = rng.normal(size=3)
    B = rng.normal(size=(3, 3)); b4 = rng.normal(size=3)
    T = np.zeros((3, 3, 3))
    for i in range(3):
        T[i] = np.outer(A[:, i], b4) - np.outer(a4, B[:, i])
    X = rng.normal(size=(3, n)) * 2
    X[2] += 8
    x1 = X.copy(); x2 = A @ X + a4[:, None]; x3 = B @ X + b4[:, None]
    return T, (a4, b4), x1, x2, x3


def test_ndlt_point_transfer_noise_free():
    _, _, x1, x2, x3 = _synthetic()
    T = ev.estimate_trifocal_ndlt(x1, x2, x3)
    errs = [np.linalg.norm(ev.transfer_point(T, x1[:, i], x2[:, i]) - x3[:, i] / x3[2, i])
            for i in range(x1.shape[1])]
    assert max(errs) < 1e-8


def test_epipoles_from_estimated_tensor():
    _, (a4, b4), x1, x2, x3 = _synthetic()
    T = ev.estimate_trifocal_ndlt(x1, x2, x3)
    e1, e2 = ev.epipoles_from_tensor(T)
    cos = lambda u, v: abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
    # epipoles_from_tensor uses a grid search with step 0.002 on the sphere,
    # so agreement is ~1e-6 in cosine, not machine precision.
    assert cos(e1, a4) > 1 - 1e-5
    assert cos(e2, b4) > 1 - 1e-5


if __name__ == "__main__":
    test_ndlt_point_transfer_noise_free()
    test_epipoles_from_estimated_tensor()
    print("ok")
