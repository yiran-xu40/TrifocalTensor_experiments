# MATLAB code of the paper

The MATLAB code of the paper is printed in Listings 1 to 9. The files in this folder were
taken from the manuscript (revision 3) and tested with GNU Octave 8.4. Results that depend on
the MATLAB random number generator (`rng`) differ in Octave, so only their order of magnitude
can be compared.

| File | Paper | Status |
|---|---|---|
| `estimateTrifocalTensor.m` | Listing 3, line-based estimator with LM refinement (Section 5.3) | runs; index order corrected (1 below) |
| `estimateTrifocalDLT.m` | Listing 4, normalized DLT from points (Algorithm 5.3.1) | runs; reshape and denormalization corrected (2, 3 below) |
| `trifocal_residual.m` | Listing 5, PPP residual for verification | runs as printed |
| `example1_perfect_lines.m` | Listing 6, Example 1 (Section 5.9.1) | runs; relative error 1.5e-15 |
| `example2_noisy_lines.m` | Listing 8, Example 2 (Section 5.9.2) | runs; see the remark on Listing 9 |
| `expected_output_from_paper/` | Listings 7 and 9 | printed output, kept for comparison |
| `incomplete/estimate_trifocal_tensor.m` | Listing 1 (Section 4.6.3) | does not run: `build_M` and `recover_tensor` are not given |
| `incomplete/example_4_6_4_points.m` | Listing 2 (Section 4.6.4) | does not run: needs Listing 1 and `trifocal_tensor` |

To run the examples, start MATLAB or Octave in this folder and type

```matlab
example1_perfect_lines
example2_noisy_lines
```

## Corrections with respect to the manuscript

Besides removing spacing artifacts of the PDF (blanks inside identifiers and strings), we
changed the following three places. Each one is marked `[repo fix]` in the source.

1. In `estimateTrifocalTensor` (Listing 3), the coefficient matrix `A` and the Jacobian `J`
   in `computeResidualJacobian` were filled column by column with index
   `9*(i-1)+3*(j-1)+k`, whereas `reshape(t,[3,3,3])` is column-major. Hence the estimate was
   returned as $T(k,j,i)$, and Example 1 gave a relative error of 1.14 on noise-free data
   instead of the 1.05e-15 of Listing 7. The loops now run over $k, j, i$, so that the column
   index is `i + 3*(j-1) + 9*(k-1)`.
2. In `estimateTrifocalDLT` (Listing 4), `kron(r, v)` and `kron(pt1.', I9)` order the
   unknowns with the last index running fastest, while the listing used `reshape` alone. We
   now use `permute(reshape(t_hat,[3,3,3]),[3,2,1])`.
3. In the denormalization step of the same function, $\hat{x} = T_1 x$ enters the first index
   covariantly, so the first factor is `T1(r,a)` and not `inv(T1)(a,r)`. With 2 and 3, the
   recovery error on noise-free data is 6e-15 and the PPP residual is 1e-15. Without them the
   error is of order 1.

## Open issues

1. Listing 9 cannot be the output of Listing 8. The diagnostic lines it shows are printed only
   when `estimateTrifocalTensor` is called without an output argument, and the refinement
   minimizes the same unconstrained algebraic cost, so it cannot produce rank-2 slices. In
   Octave the corrected Example 2 gives an improvement of 8.7%, with all slices of rank 3.
2. The paper prints the solver used for Table 5.9.1 (Listing 4) but not the script that
   generates the table, and Section 5.9.3 does not specify the cameras and the noise model in
   enough detail to rebuild it.
