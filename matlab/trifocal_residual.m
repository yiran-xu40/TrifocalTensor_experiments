function r = trifocal_residual(T, x1, x2, x3)
% TRIFOCAL_RESIDUAL : evaluate the point-point-point (PPP) residual for each
% correspondence triple (x1, x2, x3) under the trifocal tensor T.
%
%    T     : 3x3x3 trifocal tensor
%    x1,x2,x3 : corresponding points, each 3xN homogeneous coordinates
%    r     : 1xN vector of Frobenius-norm PPP residuals
%
% The PPP relation is   [x2]_x * (T1*x1(1) + T2*x1(2) + T3 *x1(3)) * [x3]_x = 0.
% NOTE: this is a 3x3 MATRIX equation  -- we must use skew-symmetric matrices,
% NOT the vector cross () function (which would compute a 3-vector instead).
% Extract the three frontal slices once (3x3 each)
T1 = squeeze(T(1, :, :));
T2 = squeeze(T(2, :, :));
T3 = squeeze(T(3, :, :));
N = size(x1, 2);
r = zeros(1, N);
for i = 1:N
     % Bilinear form X = T1*x1(1) + T2*x1(2) + T3*x1(3) (a 3x3 matrix)
     X = T1 * x1(1, i) + T2 * x1(2, i) + T3 * x1(3, i);
     % Correct 3x3 PPP matrix: [x2]_x * X * [x3]_x
     M = skew(x2(:, i)) * X * skew(x3(:, i));
     % Residual = Frobenius norm of the (ideally zero) 3x3 matrix
     r(i) = norm(M, 'fro');
end
end
% ----------------------------------------------------------------------
% Helper: 3x3 skew-symmetric matrix from a 3-vector.
%    skew ([a;b;c]) = [ 0 -c b; c   0 -a; -b a   0 ]
% ----------------------------------------------------------------------
function S = skew(v)
     S = [ 0,     -v(3),   v(2); ...
            v(3),   0,     -v(1); ...
           -v(2),   v(1),   0     ];
end
