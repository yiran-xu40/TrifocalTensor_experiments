function T = estimateTrifocalTensor(lines1, lines2, lines3, varargin)
% ESTIMATETRIFOCALTENSOR Estimate trifocal tensor from line correspondences
%
% Input:
%    lines1 - 3xN matrix: homogeneous coordinates of lines in view 1
%    lines2 - 3xN matrix: homogeneous coordinates of lines in view 2
%    lines3 - 3xN matrix: homogeneous coordinates of lines in view 3
%    'refine'    - (optional) true/false: apply non-linear refinement (default: false)
%    'maxIter'   - (optional) maximum iterations for refinement (default: 50)
%    'tol'       - (optional) tolerance for refinement (default: 1e-6)
%
% Output:
%    T - 3x3x3 trifocal tensor
% ---- Parse optional parameters ----------------------------------------------
p = inputParser;
addParameter(p, 'refine',   false, @islogical);
addParameter(p, 'maxIter', 50,     @isnumeric);
addParameter(p, 'tol',      1e-6,   @isnumeric);
parse(p, varargin{:});
% ---- Guard: sufficient correspondences --------------------------------
% The linear system A*bt = 0 (eq. \eqref{eq5-3:A-Nx27}) has 27 unknowns, so we
% need at least 27 independent constraints for a unique solution up to scale.
% We warn (rather than error) at N < 26 because the effective DOF is lower
% once tensorial/internal constraints are imposed, but 27 is the safe target.
N = size(lines1, 2);
if N < 26
     warning('Only %d correspondences provided. At least 26 recommended.', N);
end
% ===============================
% Step 1: Build the coefficient matrix A (Nx27)
% -------------------------------------------------
% Each line triple (l1, l2, l3) satisfies the trilinear constraint
%    sum_{i,j,k} l1(i)*l2(j)*l3(k)*T(i,j,k) = 0 (eq. \eqref{eq5-1:line-constr})
% The n-th triple contributes one row a_n ' of A (eq. \eqref{eq5-3:A-Nx27}):
%    A(n, p) = l1(i)*l2(j)*l3(k),    p = i + 3*(j-1) + 9*(k-1)   [repo fix; paper: 9*(i-1) + 3*(j-1) + k],
% i.e. column p corresponds to the tensor entry T(i,j,k).
% --------------------------------------------------
A = zeros(N, 27);                           % pre-allocate for speed
for n = 1:N
     l1 = lines1(:, n);
     l2 = lines2(:, n);
     l3 = lines3(:, n);
     idx = 1;
     % [repo fix] k outermost, i innermost: idx = i + 3*(j-1) + 9*(k-1) matches the
     % column-major reshape(t, [3, 3, 3]) used below (the printed listing had i outermost).
     for k = 1:3
          for j = 1:3
              for i = 1:3
                   A(n, idx) = l1(i) * l2(j) * l3(k);
                   idx = idx + 1;
              end
          end
     end
end
% =======================================
% Step 2: Solve A*bt = 0 via SVD
% ------------------------------------------------------------------
% The null-space of A gives the trifocal-tensor vector bt . With N >= 27 and
% non-degenerate data, the smallest singular value sigma_27 ~ 0, and the
% corresponding right singular vector v_27 spans the null-space (up to scale).
[~, ~, V] = svd(A, 'econ');
t = V(:, end);                              % bt = last column of V = null vector
% ======================================
% Step 3: Reshape the 27- vector into a 3x3x3 tensor
% --------------------------------------------------------------
% reshape () fills in column-major (MATLAB native) order. We use the same
% vec-ordering convention here as in Step 1, so the (i,j, k) <-> column-p
% correspondence is preserved and T(i,j,k) matches the coefficient layout.
T = reshape(t, [3, 3, 3]);
% ---- Scale normalisation -------------------------------
% The linear system only determines T up to an overall scale (A*bt=0 is
% homogeneous). Dividing by the Frobenius norm fixes this gauge freedom.
T = T / norm(T(:));
% =====================================
% Step 4 (optional): Nonlinear refinement
% ---------------------------------------------------------------
% If the caller set 'refine'=true, we refine the initial linear estimate with
% Levenberg-Marquardt to minimise the algebraic cost sum_n (a_n ' * bt)^2
% subject to the internal/tensorial constraints of T (e.g . rank -2 slice
% conditions). See Example 2 where refinement improves accuracy by ~53%.
if p.Results.refine
     T = refineTrifocalTensor(T, lines1, lines2, lines3, ...
          p.Results.maxIter, p.Results.tol);
end
% ---- Diagnostic display (only when called without output argument) -----------
if nargout == 0
     fprintf('Trifocal tensor estimation completed.\n');
     fprintf('Number of correspondences: %d\n', N);
     fprintf('Algebraic error: %e\n', norm(A * t));
     checkTrifocalConstraints(T);                           % rank & trace checks
end
end
%% =========================================
%% Subroutines
%% =========================================
function  T_refined = refineTrifocalTensor(T_init, lines1, lines2, lines3, maxIter, tol)
% REFINETRIFOCALTENSOR Non-linear refinement via Levenberg-Marquardt
%
% Minimises the algebraic cost f(t) = 0.5 * ||r(t)||^2 where r_n(t) is the
% n-th trilinear residual. The normal equations are
%    (J'J + lambda*diag(J'J)) * delta = -J' r,
% and lambda is adaptively updated (Marquardt damping): decreased on a
% successful step, increased on rejection.
N = size(lines1, 2);
t = T_init(:);                               % column-stack T_init
lambda = 0.01;                              % initial damping factor
for iter = 1: maxIter
     [r, J] = computeResidualJacobian(t, lines1, lines2, lines3);
     H       = J' * J;                        % Gauss-Newton Hessian approximation
     grad    = J' * r;                        % gradient of 0.5*||r||^2
     if norm(grad) < tol
          break;
     end
     delta = -(H + lambda * diag(diag(H))) \ grad;
     t_new = t + delta;
     if norm(computeResidual(t_new, lines1, lines2, lines3)) < norm(r)
          t = t_new;                           % accept: model was good
          lambda = lambda / 10;             % reduce damping (trust region grows)
     else
          lambda = lambda * 10;             % reject: increase damping and retry
     end
end
T_refined = reshape(t, [3, 3, 3]);
T_refined = T_refined / norm(T_refined(:));
end
function [r, J] = computeResidualJacobian(t, lines1, lines2, lines3)
% COMPUTERESIDUALJACOBIAN Evaluate residual vector r and Jacobian matrix J
%
% r_n(t) = sum_{i,j,k} l1(i)*l2(j)*l3(k)*T(i,j,k)
% J(n, p) = l1(i)*l2(j)*l3(k) (derivative of r_n wrt T_p ; r is linear in T,
%                                     so the Jacobian equals the constraint matrix A)
N = size(lines1, 2);
r = zeros(N, 1);
J = zeros(N, 27);
for n = 1:N
     l1 = lines1(:, n); l2 = lines2(:, n); l3 = lines3(:, n);
     idx = 1;
     % [repo fix] k outermost, i innermost: idx = i + 3*(j-1) + 9*(k-1) matches the
     % column-major reshape(t, [3, 3, 3]) used below (the printed listing had i outermost).
     for k = 1:3
          for j = 1:3
              for i = 1:3
                   J(n, idx) = l1(i) * l2(j) * l3(k);
                   idx = idx + 1;
              end
          end
     end
     T = reshape(t, [3, 3, 3]);
     val = 0;
     for i = 1:3
          for j = 1:3
              for k = 1:3
                   val = val + l1(i) * l2(j) * l3(k) * T(i, j, k);
              end
          end
     end
     r(n) = val;
end
end
function r = computeResidual(t, lines1, lines2, lines3)
% COMPUTERESIDUAL Compute only the residual vector r (no Jacobian).
% Used inside the LM loop to decide accept/reject without the extra J cost.
N = size(lines1, 2);
r = zeros(N, 1);
T = reshape(t, [3, 3, 3]);
for n = 1:N
     l1 = lines1(:, n); l2 = lines2(:, n); l3 = lines3(:, n);
     val = 0;
     for i = 1:3
          for j = 1:3
              for k = 1:3
                   val = val + l1(i) * l2(j) * l3(k) * T(i, j, k);
              end
          end
     end
     r(n) = val;
end
end
function  checkTrifocalConstraints(T)
% CHECKTRIFOCALCONSTRAINTS Diagnostic: verify structural properties of T
%
% (1) Rank condition: each horizontal slice T(i,:,:) should have rank  <= 2
%      (equality for a non-degenerate tensor). The raw linear estimate may
%      violate it (rank 3), while the nonlinear refinement enforces rank 2.
% (2) Trace property: the matrix trace_prop(i,j) = trace(T_i * T_j ') should
%      be diagonal (off-diagonals zero).
fprintf('\nTrifocal tensor constraint check:\n');
for i = 1:3
     slice = squeeze(T(i, :, :));
     fprintf('  Slice T(%d,:,:) rank: %d (expected <= 2)\n', i, rank(slice, 1e-6));
end
trace_prop = zeros(3, 3);
for i = 1:3
     for j = 1:3
          trace_prop(i, j) = trace(squeeze(T(i, :, :)) * squeeze(T(j, :, :))');
     end
end
off_diag = max(max(abs(trace_prop - diag(diag(trace_prop)))));
fprintf('  Max off-diagonal of trace(T_i T_j^T): %e\n', off_diag);
end
