"""Check the numbers printed in Tables 5.10.1, 5.13.1 and 5.13.2 of the paper.

Run from the repository root:  python -m pytest tests
The corridor test is skipped when data/corridor/ is missing (see data/README.md), and the
autodiff tests are skipped when PyTorch is not installed. Only the NDLT column of
Table 5.13.1 is checked here; the full table takes about a minute, see test_autodiff.py.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "experiments"))
import eval_real_images as ev  # noqa: E402

CORRIDOR = Path(os.environ.get("TRIFOCAL_DATA", REPO_ROOT / "data")) / "corridor"


@pytest.mark.skipif(not (CORRIDOR / "bt.000.pgm").exists(), reason="corridor data not downloaded")
def test_table_5_10_1_corridor():
    ev.DATA_DIR = CORRIDOR.parent
    r = ev.run_corridor()
    # counts are exact
    assert (r["nTrips"], r["guided"]) == (233, 103)
    assert round(r["inl_t"] * r["nTrips"] / 100) == 74
    assert round(r["inl_f"] * r["nTrips"] / 100) == 156
    # the other entries as printed in the paper (2 decimals, PPP residual 2 digits)
    assert f"{r['ppp']:.1e}" == "5.2e-06"
    printed = dict(transfer=13.73, transfer_med=3.21, d_tensor=62.30, d_f=1.49,
                   eR2=79.16, eR3=24.42, et2=98.55, et3=17.92,
                   eR2f=2.56, eR3f=6.00, et2f=2.96, et3f=8.93)
    for key, value in printed.items():
        assert abs(r[key] - value) <= 0.005 + 1e-9, key


def _autodiff_module():
    pytest.importorskip("torch", reason="PyTorch is not installed")
    import test_autodiff
    return test_autodiff


def test_table_5_13_1_ndlt_column():
    ad = _autodiff_module()
    # NDLT column for sigma = 0.005 and 0.01, mean (std) over the five seeds
    printed = {0.005: (1.08e-2, 0.39e-2), 0.01: (2.19e-2, 0.78e-2)}
    for sigma, (mean, std) in printed.items():
        errs = []
        for seed in ad.SEEDS:
            rng = np.random.default_rng(seed)
            A, B, a4, b4 = ad.make_ground_truth(rng)
            x, xp, xpp = ad.make_data(A, B, a4, b4, 50, sigma, rng)
            errs.append(ad.fro_error(ad.ndlt_linear(x, xp, xpp), ad.trifocal_from_cameras(A, B, a4, b4)))
        assert abs(np.mean(errs) - mean) < 0.005e-2
        assert abs(np.std(errs) - std) < 0.005e-2


def test_table_5_13_2_unfolding_ranks():
    ad = _autodiff_module()
    # same configurations and random stream as Experiment 2 of test_autodiff.py
    rng = np.random.default_rng(42)
    configs = [ad.make_ground_truth(rng), ad.make_ground_truth(rng, degenerate=True)]
    A, B, a4, _ = ad.make_ground_truth(rng)
    configs.append((A, B, a4, B @ np.linalg.solve(A, a4)))
    expected = [[3, 3, 3], [3, 3, 3], [2, 3, 3]]
    for (A, B, a4, b4), ranks in zip(configs, expected):
        T = ad.trifocal_from_cameras(A, B, a4, b4)
        x, xp, xpp = ad.make_data(A, B, a4, b4, 50, 0.0, rng)
        T_est = ad.ndlt_linear(x, xp, xpp)
        assert ad.fro_error(T_est, T) <= 1e-14
        assert ad.unfolding_ranks(T) == ranks
        assert ad.unfolding_ranks(T_est) == ranks
