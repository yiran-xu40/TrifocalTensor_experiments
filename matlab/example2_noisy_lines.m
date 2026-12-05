%% Example 2: Noisy trifocal tensor estimation from lines
% Goal: compare (a) linear estimation only vs (b) linear + nonlinear refinement
%         under Gaussian noise.
clear all; close all; clc;
rng(123);    % fixed seed for reproducibility
% Ground-truth tensor
T_true = randn(3, 3, 3);
T_true = T_true / norm(T_true(:));
fprintf('Example 2: Noisy Data with Refinement\n');
fprintf('====================================\n\n');
% Generate perfect correspondences (same procedure as Example 1), then corrupt.
N = 50;
lines1_true = randn(3, N);
lines2_true = zeros(3, N);
lines3_true = zeros(3, N);
for n = 1:N
     l1 = lines1_true(:, n);
     l2 = randn(3, 1);
     M = zeros(3, 3);
     for i = 1:3
          for j = 1:3
              for k = 1:3
                   M(k, :) = M(k, :) + l1(i) * l2(j) * squeeze(T_true(i, j, :)).';
              end
          end
     end
     [~, ~, V] = svd(M);
     lines2_true(:, n) = l2;
     lines3_true(:, n) = V(:, end);
end
% Add i.i.d. Gaussian noise to every line coordinate (sigma = 0.1).
noise_level = 0.1;
lines1_noisy = lines1_true + noise_level * randn(3, N);
lines2_noisy = lines2_true + noise_level * randn(3, N);
lines3_noisy = lines3_true + noise_level * randn(3, N);
% Normalize line vectors to unit norm (projective scale reset).
for n = 1:N
     lines1_noisy(:, n) = lines1_noisy(:, n) / norm(lines1_noisy(:, n));
     lines2_noisy(:, n) = lines2_noisy(:, n) / norm(lines2_noisy(:, n));
     lines3_noisy(:, n) = lines3_noisy(:, n) / norm(lines3_noisy(:, n));
end
% -------- Method 1: Linear estimation only --------------------------------
fprintf('Method 1: Linear Estimation\n');
fprintf('---------------------------\n');
T_linear = estimateTrifocalTensor(lines1_noisy, lines2_noisy, lines3_noisy, 'refine', false);
% -------- Method 2: Linear + nonlinear refinement -------------------------
fprintf('\nMethod 2: With Non-linear Refinement\n');
fprintf('------------------------------------\n');
T_refined = estimateTrifocalTensor(lines1_noisy, lines2_noisy, lines3_noisy, ...
     'refine', true, 'maxIter', 100, 'tol', 1e-8);
% Compare both estimates with ground truth, accounting for sign ambiguity:
% min (||T - T_true ||, ||T + T_true ||) because T and-T are equivalent.
err_lin   = min(norm(T_linear(:)   - T_true(:)), norm(T_linear(:)   + T_true(:)));
err_ref   = min(norm(T_refined(:) - T_true(:)), norm(T_refined(:) + T_true(:)));
fprintf('\nComparison with Ground Truth:\n');
fprintf('  Linear estimation error:  %.6e\n', err_lin);
fprintf('  Refined estimation error: %.6e\n', err_ref);
fprintf('  Improvement:              %.2f%%\n', 100 * (err_lin - err_ref) / err_lin);
