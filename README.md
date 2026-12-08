# Trifocal Tensors in Three-View Geometry: Experiments

This repository contains the code for the numerical and real-image experiments in our paper
*Trifocal Tensors in Three-View Geometry* (Y. Xu and C. Xu), available on arXiv as
[arXiv:2609.24314](https://arxiv.org/abs/2609.24314). All numbers reported in
Tables 5.10.1, 5.13.1 and 5.13.2 can be regenerated from the scripts below.

## Installation and usage

```bash
git clone https://github.com/yiran-xu40/TrifocalTensor_experiments.git
cd TrifocalTensor_experiments
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the corridor data into data/corridor/ (see data/README.md), then
python experiments/eval_real_images.py corridor --out results/corridor_table_5_10_1.json   # Table 5.10.1
python experiments/test_autodiff.py                 # Tables 5.13.1 and 5.13.2
python -m pytest tests                              # checks, see below
```

The real-image pipeline requires only NumPy. PyTorch is needed for Tables 5.13.1 and 5.13.2.
The scripts may be called from any directory, since all paths are resolved relative to the
repository root.

## Correspondence between scripts and the paper

| Paper | Script | Run time | Reference output |
|---|---|---|---|
| Table 5.10.1 (Section 5.10, Oxford corridor, views 1, 5, 9) | `experiments/eval_real_images.py corridor` | about 3 s | `results/corridor_table_5_10_1.txt` |
| Table 5.13.1 (Section 5.13.2) | `experiments/test_autodiff.py`, Experiment 1 | about 1 min (CPU) | `results/autodiff_tables_5_13.txt` |
| Table 5.13.2 (Section 5.13.3) | `experiments/test_autodiff.py`, Experiment 2 | same run | `results/autodiff_results.json` |
| Examples 1 and 2 (Sections 5.9.1, 5.9.2) | `matlab/` | a few seconds | `matlab/expected_output_from_paper/` |
| Not used in the paper | `experiments/eval_real_images.py kitti` | about 1 min, plus a 6 MB download | none |

**Table 5.10.1.** The script reproduces every entry of the table: 233 triplets, 103 triplets
after guided matching, 74 tensor inliers (31.76%), 156 inliers for the pairwise F baseline
(66.95%), mean PPP residual 5.2e-6, transfer error 13.73 px (RMS) and 3.21 px (median),
view-3 line distance 62.30 px versus 1.49 px, and all pose errors. Note that both $e_R$ and
$e_t$ are measured in degrees.

**Tables 5.13.1 and 5.13.2.** The rows $\sigma = 0.005$ and $\sigma = 0.01$ of Table 5.13.1 and
all of Table 5.13.2 agree with the paper to the printed precision. The row $\sigma = 0$ is
determined by round-off in the optimizer, so it depends on the PyTorch and BLAS build. With
PyTorch 2.14.1 on CPU we obtain 8.7e-15, 1.3e-4 and 7.1e-6, compared with 1.5e-14, 1.1e-4 and
9.9e-6 in the paper. The structured refinement still drifts about one order of magnitude less
than the unstructured one.

**Tests.** `python -m pytest tests` compares the output of the code with the numbers printed
in Tables 5.10.1, 5.13.1 (NDLT column) and 5.13.2, and runs the MATLAB listings in GNU Octave.
A test is skipped when its requirement is missing: the corridor data for Table 5.10.1, PyTorch
for Tables 5.13.1 and 5.13.2, and `octave` on the `PATH` for the MATLAB code. With all three
present the 8 tests take about 5 s.

**MATLAB code.** The listings of the paper are collected in `matlab/`. We refer to
[`matlab/README.md`](matlab/README.md) for the list of files and the corrections made to them.

## Layout

```
experiments/
  eval_real_images.py   real-image pipeline (NumPy only): Harris corners, patch matching,
                        RANSAC with normalized DLT, PPP residual, point transfer, epipoles, poses
  test_autodiff.py      PyTorch autodiff experiment (Tables 5.13.1 and 5.13.2)
matlab/                 MATLAB listings from the paper
data/                   empty, see data/README.md
results/                reference outputs produced by this code
tests/                  checks against the paper (pytest), see Tests above
```

## Remarks

1. `eval_real_images.py` is a NumPy version of our MATLAB pipeline. It contains a small PGM/PNG
   reader, so no image library is required.
2. The epipoles are extracted by a grid search on the unit sphere followed by a local refinement
   with step 0.002. On noise-free data they are therefore accurate to about 1e-6 in cosine,
   not to machine precision.
3. The `kitti` mode is exploratory and is not used in the paper. Its conversion of the OXTS
   ground truth to camera poses has not been validated yet, so the pose errors it prints
   should not be interpreted.

## Data and license

The datasets belong to third parties and are not included here. Their sources, terms of use
and citations are given in [`data/README.md`](data/README.md).

The code is released under the MIT license (see `LICENSE`). The license applies to the code
only and not to the datasets.

## Citation

If you use this code, please cite our paper:

```bibtex
@misc{xu2026trifocal,
  title         = {Trifocal Tensors in Three-View Geometry},
  author        = {Xu, Yiran and Xu, Changqing},
  year          = {2026},
  eprint        = {2609.24314},
  archivePrefix = {arXiv},
  primaryClass  = {math.AG},
  url           = {https://arxiv.org/abs/2609.24314}
}
```
