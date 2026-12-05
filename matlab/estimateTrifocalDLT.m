function T = estimateTrifocalDLT(x1, x2, x3)
% ESTIMATE_TRIFOCAL_DLT Computes trifocal tensor from point correspondences .
% Inputs:
%    x1, x2, x3 - 3xN homogeneous coordinates in views 1, 2, and 3.
% Output:
%    T - 3x3x3 estimated trifocal tensor.
N = size(x1, 2);
if N < 7
     error('At least 7 point correspondences are required.');
end
% Step 1: Normalize points
[hat_x1, T1] = normalizePoints2D(x1);
[hat_x2, T2] = normalizePoints2D(x2);
[hat_x3, T3] = normalizePoints2D(x3);
% Step 2: Build 4N x 27 constraint matrix C
C = zeros(4 * N, 27);
I9 = eye(9);
for i = 1:N
     pt1 = hat_x1(:, i);
     pt2 = hat_x2(:, i);
     pt3 = hat_x3(:, i);
     % Two independent rows of the skew-symmetric matrices
     r1 = [0, -pt2(3), pt2(2)];
     r2 = [pt2(3), 0, -pt2(1)];
     v1 = [0, -pt3(3), pt3(2)];
     v2 = [pt3(3), 0, -pt3(1)];
     % Local 4x27 constraint block (eq. \eqref{eq5-3: local-block})
     kron_prod = [kron(r1, v1); kron(r1, v2); kron(r2, v1); kron(r2, v2)];
     C_i = kron_prod * kron(pt1.', I9);
     C(4*i-3 : 4*i, :) = C_i;
end
% Step 3: Solve via SVD
[~, ~, V] = svd(C, 0);
t_hat = V(:, end);
% [repo fix] kron() orders the 27 unknowns as 9*(r-1)+3*(s-1)+t (last index fastest),
% so undo MATLAB's column-major reshape (the printed listing used reshape alone).
T_hat = permute(reshape(t_hat, [3, 3, 3]), [3, 2, 1]);
% Step 4: Denormalize tensor
% [repo fix] x_hat = T1*x enters the first index covariantly, so the first factor is
% T1(r,a), not inv(T1)(a,r) as printed: T(a,b,c) = sum T1(r,a) inv(T2)(b,s) inv(T3)(c,t) T_hat(r,s,t).
invT1 = inv(T1); invT2 = inv(T2); invT3 = inv(T3);
T = zeros(3, 3, 3);
for a = 1:3
     for b = 1:3
          for c = 1:3
              val = 0;
              for r = 1:3
                   for s = 1:3
                        for t = 1:3
                             val = val + T1(r,a) * invT2(b, s) * invT3(c,t) * T_hat(r,s,t);
                        end
                   end
              end
              T(a, b, c) = val;
          end
     end
end
T = T / norm(T(:));   % Scale normalization
end
function [hat_x, T_norm] = normalizePoints2D(x)
% Isotropic normalization: centroid at origin, mean distance = sqrt (2)
x_euclid = x(1:2, :) ./ x(3, :);
centroid = mean(x_euclid, 2);
dist = mean(sqrt(sum((x_euclid - centroid).^2, 2)));
scale = sqrt(2) / dist;
T_norm = [scale, 0, -scale * centroid(1); ...
            0, scale, -scale * centroid(2); ...
            0, 0, 1];
hat_x = T_norm * x;
end
