%% Example 1: Perfect trifocal tensor estimation from lines
% Goal: verify that the linear solver recovers a known (random) trifocal tensor
%         exactly when the line correspondences satisfy the trilinear constraints.
clear all; close all; clc;
rng(42);   % For reproducibility
% Generate a random trifocal tensor (unit Frobenius norm) as ground truth.
T_true = randn(3, 3, 3);
T_true = T_true / norm(T_true(:));
fprintf('Example 1: Perfect Synthetic Data\n');
fprintf('===============================\n\n');
fprintf('True trifocal tensor (first slice):\n');
disp(T_true(:, :, 1));
% Generate N perfect line correspondences that EXACTLY satisfy the trilinear
% constraint for T_true. We pick l1, l2 freely and solve for l3.
N = 30;
lines1 = randn(3, N);
lines2 = zeros(3, N);
lines3 = zeros(3, N);
for n = 1:N
     l1 = lines1(:, n);
     l2 = randn(3, 1);
     % Solve for l3: contracting the trilinear form over i,j with fixed l1,l2
     % gives a 3x3 linear system in l3; its null-vector is the valid l3.
     M = zeros(3, 3);
     for i = 1:3
          for j = 1:3
              for k = 1:3
                   M(k, :) = M(k, :) + l1(i) * l2(j) * squeeze(T_true(i, j, :)).';
              end
          end
     end
     [~, ~, V] = svd(M);
     l3 = V(:, end);
     lines2(:, n) = l2;
     lines3(:, n) = l3;
end
% Estimate trifocal tensor from the perfect correspondences (no refinement).
T_est = estimateTrifocalTensor(lines1, lines2, lines3);
fprintf('\nEstimated trifocal tensor (first slice):\n');
disp(T_est(:, :, 1));
% Account for the inherent sign ambiguity: T and-T define the same geometry.
scale = sign(sum(T_est(:) .* T_true(:)));
T_est_aligned = scale * T_est;
fprintf('\nEstimation Error:\n');
fprintf('  Relative error: %.6e\n', norm(T_est_aligned(:) - T_true(:)) / norm(T_true(:)));
% Verify constraints explicitly on every correspondence (sanity check).
max_violation = 0;
for n = 1:N
     l1 = lines1(:, n); l2 = lines2(:, n); l3 = lines3(:, n);
     val = 0;
     for i = 1:3
          for j = 1:3
              for k = 1:3
                   val = val + l1(i) * l2(j) * l3(k) * T_est(i, j, k);
              end
          end
     end
     max_violation = max(max_violation, abs(val));
end
fprintf('  Max constraint violation: %.6e\n', max_violation);
