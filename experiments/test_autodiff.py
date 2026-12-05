"""
test_autodiff.py
================
PyTorch autodiff experiment for the trifocal tensor paper (reviewer Major
Comment 1: "The connection to tensor auto-differentiation frameworks ...
A concrete example or experiment using PyTorch/TensorFlow would substantially
strengthen the paper.")

Experiment 1 -- Autodiff refinement of the NDLT estimate
---------------------------------------------------------
Three estimators are compared on synthetic three-view data:

  (a) Linear NDLT baseline (SVD, Section 5.3 of the paper);
  (b) + autodiff refinement, UNSTRUCTURED: all 27 entries of T are free
      parameters, PPP algebraic cost minimized with Adam;
  (c) + autodiff refinement, STRUCTURED: the tensor is parametrized through
      the outer-product (bilinear) form of Theorem 4.1,
          T = A^T x b4  -  B^T x_2 a4,
      i.e. by the 24 camera parameters w = (vec A, vec B, a4, b4), and the
      same cost is minimized. The coordinate-free contractions of the paper
      map one-to-one to torch.einsum calls.

  Metric: normalized Frobenius error  ||T_est - T_true||_F / ||T_true||_F
  (sign-aligned), for two noise levels.

Experiment 2 -- Unfolding ranks as a degeneracy diagnostic (Theorem 4.7)
-------------------------------------------------------------------------
The mode-k unfolding ranks of the estimated tensor are reported for a
non-degenerate and a degenerate (collinear camera centers) configuration,
showing that rank(T[k]) = 3 vs. rank(T[k]) <= 2 separates the two cases and
can be monitored at essentially zero cost inside any autodiff pipeline.

Run (from the repository root):  python experiments/test_autodiff.py
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent

torch.manual_seed(7)
np.random.seed(7)

# ----------------------------------------------------------------------
# Ground-truth canonical three-view configuration  (Eq. (4.1.1) of paper)
# ----------------------------------------------------------------------
def make_ground_truth(rng, degenerate=False):
    while True:
        A = rng.normal(size=(3, 3))
        B = rng.normal(size=(3, 3))
        if abs(np.linalg.det(A)) > 0.5 and abs(np.linalg.det(B)) > 0.5:
            break
    while True:
        a4 = rng.normal(size=3)
        b4 = rng.normal(size=3)
        if degenerate:
            # Collinear camera centers: C'' = lambda * C'  =>  B = A,
            # b4 = lambda * a4.  Choose lambda = 1.7.
            lam = 1.7
            B = A.copy()
            b4 = lam * a4
        if abs(b4[2]) > 0.3:      # stable b34 = 1 scale convention
            break
    return A, B, a4, b4


def trifocal_from_cameras(A, B, a4, b4):
    """T_{ijk} = a_{ji} b_{k4} - a_{j4} b_{ki}   (Eq. (4.1.9))."""
    T = np.einsum("ji,k->ijk", A, b4) - np.einsum("j,k i->ijk", a4, B)
    return T


def project(A, a4, X):
    """X: 4xN homogeneous world points -> 3xN image points (view of [A|a4])."""
    x = A @ X[:3] + np.outer(a4, np.ones(X.shape[1]))
    return x / x[2:3, :]


def make_data(A, B, a4, b4, N, sigma, rng):
    X = np.vstack([rng.normal(size=(3, N)) * 1.5, np.ones((1, N))])
    x = project(np.eye(3), np.zeros(3), X)
    xp = project(A, a4, X)
    xpp = project(B, b4, X)
    if sigma > 0:
        x += rng.normal(scale=sigma, size=x.shape)
        xp += rng.normal(scale=sigma, size=xp.shape)
        xpp += rng.normal(scale=sigma, size=xpp.shape)
        x /= x[2:3, :]
        xp /= xp[2:3, :]
        xpp /= xpp[2:3, :]
    return x, xp, xpp


def skew_np(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


# ----------------------------------------------------------------------
# Baseline: linear NDLT (Algorithm ndlt; 4N x 27 system)
# ----------------------------------------------------------------------
def ndlt_linear(x, xp, xpp):
    """Linear NDLT: constraint coefficients c_ijk = x_i [x']_{a j} [x'']_{b k}
    for the four independent row pairs (a,b) in {0,1}^2, column p = 9i+3j+k."""
    N = x.shape[1]
    C = np.zeros((4 * N, 27))
    for i in range(N):
        r = skew_np(xp[:, i])[[0, 1], :]     # rows of [x']_x
        v = skew_np(xpp[:, i])[[0, 1], :]    # rows of [x'']_x
        m = 0
        for ra in r:
            for vb in v:
                C[4 * i + m, :] = np.kron(np.kron(x[:, i], ra), vb)
                m += 1
    _, _, Vt = np.linalg.svd(C)
    return Vt[-1].reshape(3, 3, 3)


def fro_error(T_est, T_true):
    """Scale- and sign-aligned normalized Frobenius error."""
    a = T_est / np.linalg.norm(T_est)
    b = T_true / np.linalg.norm(T_true)
    return min(np.linalg.norm(a - b), np.linalg.norm(a + b))


# ----------------------------------------------------------------------
# Autodiff refinement (PyTorch)
# ----------------------------------------------------------------------
def ppp_cost(T, x, xp, xpp):
    """Mean PPP algebraic residual  ||[x']_x (sum_i x_i T_i) [x'']_x||_F^2."""
    P = torch.einsum("ni,ijk->njk", x, T)        # P_n = sum_i x_i T_i
    Skp = skew(xp)
    Skpp = skew(xpp)
    R = torch.einsum("nij,njk,nkl->nil", Skp, P, Skpp)
    return (R ** 2).sum(dim=(1, 2)).mean()


def skew(v):
    z = torch.zeros(v.shape[0], device=v.device)
    return torch.stack([
        torch.stack([z, -v[:, 2], v[:, 1]], dim=1),
        torch.stack([v[:, 2], z, -v[:, 0]], dim=1),
        torch.stack([-v[:, 1], v[:, 0], z], dim=1),
    ], dim=1)


def refine_unstructured(T0, x, xp, xpp, iters=4000, lr=5e-4):
    """(b) all 27 entries free."""
    T = torch.tensor(T0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([T], lr=lr)
    xt = torch.tensor(x.T), torch.tensor(xp.T), torch.tensor(xpp.T)
    for it in range(iters):
        opt.zero_grad()
        loss = ppp_cost(T, *xt)
        loss.backward()
        opt.step()
    return T.detach().numpy()


def refine_structured(T0, x, xp, xpp, iters=4000, lr=5e-4):
    """(c) parametrized through Theorem 4.1: T = A^T x b4 - B^T x_2 a4.
    The camera parameters are initialized by fitting the bilinear form to
    the NDLT tensor T0 (LBFGS on the Frobenius fit), then jointly refined."""
    dtype = torch.float64
    rng = np.random.default_rng(0)
    A = torch.tensor(rng.normal(size=(3, 3)), dtype=dtype, requires_grad=True)
    B = torch.tensor(rng.normal(size=(3, 3)), dtype=dtype, requires_grad=True)
    a4 = torch.tensor(rng.normal(size=3), dtype=dtype, requires_grad=True)
    b4 = torch.tensor(rng.normal(size=3), dtype=dtype, requires_grad=True)
    T0t = torch.tensor(T0 / np.linalg.norm(T0), dtype=dtype)

    def build_T(A, B, a4, b4):
        return (torch.einsum("ji,k->ijk", A, b4)
                - torch.einsum("ki,j->ijk", B, a4))

    # Stage 1: fit (A, B, a4, b4) to the NDLT tensor (LBFGS).
    opt = torch.optim.LBFGS([A, B, a4, b4], max_iter=500, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        Tt = build_T(A, B, a4, b4)
        loss = ((Tt / torch.linalg.norm(Tt) - T0t) ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)

    # Stage 2: joint PPP refinement (Adam).
    opt = torch.optim.Adam([A, B, a4, b4], lr=lr)
    xt = torch.tensor(x.T), torch.tensor(xp.T), torch.tensor(xpp.T)
    for it in range(iters):
        opt.zero_grad()
        loss = ppp_cost(build_T(A, B, a4, b4), *xt)
        loss.backward()
        opt.step()
    return build_T(A, B, a4, b4).detach().numpy()


def unfolding_ranks(T, tol=1e-6):
    return [int(np.linalg.matrix_rank(np.moveaxis(T, p, 0).reshape(3, 9),
                                      tol=tol * np.abs(T).max()))
            for p in range(3)]


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
SEEDS = [7, 17, 27, 37, 47]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tables 5.13.1 and 5.13.2 (PyTorch autodiff experiment)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "autodiff_results.json",
                    help="where to write the JSON results")
    args = ap.parse_args(argv)
    results = {"experiment1": [], "experiment2": {}}

    print("=" * 70)
    print("Experiment 1: NDLT vs. autodiff refinement (PyTorch, "
          f"{len(SEEDS)} seeds)")
    print("=" * 70)
    N = 50
    for sigma in (0.0, 0.005, 0.01):
        errs = {"ndlt": [], "free": [], "struct": []}
        t_lin = t_free = t_struct = 0.0
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            A, B, a4, b4 = make_ground_truth(rng)
            T_true = trifocal_from_cameras(A, B, a4, b4)
            cams = (A, B, a4, b4)
            x, xp, xpp = make_data(A, B, a4, b4, N, sigma, rng)

            t0 = time.time()
            T_lin = ndlt_linear(x, xp, xpp)
            t_lin += time.time() - t0
            errs["ndlt"].append(fro_error(T_lin, T_true))

            t0 = time.time()
            T_free = refine_unstructured(T_lin, x, xp, xpp)
            t_free += time.time() - t0
            errs["free"].append(fro_error(T_free, T_true))

            t0 = time.time()
            T_struct = refine_structured(T_lin, x, xp, xpp)
            t_struct += time.time() - t0
            errs["struct"].append(fro_error(T_struct, T_true))

        n = len(SEEDS)
        row = dict(
            sigma=sigma,
            err_ndlt=float(np.mean(errs["ndlt"])),
            err_autodiff_free=float(np.mean(errs["free"])),
            err_autodiff_structured=float(np.mean(errs["struct"])),
            std_ndlt=float(np.std(errs["ndlt"])),
            std_free=float(np.std(errs["free"])),
            std_structured=float(np.std(errs["struct"])),
            time_ndlt=t_lin / n, time_free=t_free / n,
            time_struct=t_struct / n)
        results["experiment1"].append(row)
        print(f"\nsigma = {sigma}  (mean +/- std over {n} seeds)")
        print(f"  NDLT (linear, SVD)            : "
              f"{row['err_ndlt']:.3e} +/- {row['std_ndlt']:.1e}   ({t_lin/n*1e3:.1f} ms)")
        print(f"  + autodiff, unstructured (27) : "
              f"{row['err_autodiff_free']:.3e} +/- {row['std_free']:.1e}   ({t_free/n:.2f} s)")
        print(f"  + autodiff, structured (24)   : "
              f"{row['err_autodiff_structured']:.3e} +/- {row['std_structured']:.1e}   ({t_struct/n:.2f} s)")

    print()
    print("=" * 70)
    print("Experiment 2: unfolding ranks across configuration types (Thm 4.7)")
    print("=" * 70)
    rng = np.random.default_rng(42)
    configs = {}

    # (1) non-degenerate
    A, B, a4, b4 = make_ground_truth(rng)
    configs["non-degenerate"] = (A, B, a4, b4)

    # (2) generic collinear centers: C'' = 1.7 C' (B = A, b4 = 1.7 a4)
    A, B, a4, b4 = make_ground_truth(rng, degenerate=True)
    configs["generic collinear (C''=1.7C')"] = (A, B, a4, b4)

    # (3) coincident centers: C'' = C'  (b4 = B A^{-1} a4)
    A, B, a4, _ = make_ground_truth(rng)
    b4 = B @ np.linalg.solve(A, a4)
    configs["coincident centers (C''=C')"] = (A, B, a4, b4)

    for name, (A, B, a4, b4) in configs.items():
        T = trifocal_from_cameras(A, B, a4, b4)
        x, xp, xpp = make_data(A, B, a4, b4, 50, 0.0, rng)
        T_est = ndlt_linear(x, xp, xpp)
        results["experiment2"][name] = dict(
            ranks_ground_truth=unfolding_ranks(T),
            ranks_estimated=unfolding_ranks(T_est),
            ndlt_error_zero_noise=fro_error(T_est, T))
        print(f"\n{name}:")
        print(f"  NDLT recovery error (sigma=0): "
              f"{fro_error(T_est, T):.2e}")
        print(f"  ranks, ground truth : {unfolding_ranks(T)}")
        print(f"  ranks, NDLT estimate: {unfolding_ranks(T_est)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
