% Noise-free checks of the MATLAB listings in matlab/. Called by tests/test_matlab.py.
% Prints one "name value" pair per line.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', '..', 'matlab'));
randn('seed', 1);
% canonical cameras P = [I|0], P' = [A|a4], P'' = [B|b4]; slice T_i is T(i,:,:)
A = randn(3); a4 = randn(3, 1); B = randn(3); b4 = randn(3, 1);
T = zeros(3, 3, 3);
for i = 1:3
  T(i, :, :) = A(:, i) * b4' - a4 * B(:, i)';
end
X = randn(3, 20) * 2;  X(3, :) = X(3, :) + 8;
x1 = X;  x2 = A * X + a4;  x3 = B * X + b4;
x1 = x1 ./ x1(3, :);  x2 = x2 ./ x2(3, :);  x3 = x3 ./ x3(3, :);
% Listing 4 (normalized DLT)
Te = estimateTrifocalDLT(x1, x2, x3);
Te = Te / norm(Te(:));  Tn = T / norm(T(:));
printf('dlt_error %.3e\n', min(norm(Te(:) - Tn(:)), norm(Te(:) + Tn(:))));
% Listing 5 (PPP residual) on the true tensor and on the estimate
printf('ppp_true %.3e\n', max(trifocal_residual(Tn, x1, x2, x3)));
printf('ppp_dlt %.3e\n', max(trifocal_residual(Te, x1, x2, x3)));
