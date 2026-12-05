function T = estimate_trifocal_tensor(X, Xp, Xpp)
% Estimate the trifocal tensor from N point - correspondence triplets.
%    X, Xp, Xpp : 3 x N matrices (columns are homogeneous image points)
%    T            : 3 x 3 x 3 estimated trifocal tensor
     N    = size(X, 2);
     C    = zeros(4*N, 27);            % 9 -> 4 independent equations per triplet
     for i = 1:N
          x    = X(:, i);    xp   = Xp(:, i);    xpp = Xpp(:, i);
          Sp   = skew(xp);                   % [x']_x    (3 x 3)
          Spp = skew(xpp);                  % [x'']_x (3 x 3)
          % Two independent row vectors of [x'']_x (rows 1 and 2)
          u = Spp(1, :).';                  % [0, -x''_3, x'' _2].'
          v = Spp(2, :).';                  % [x''_3, 0, -x'' _1].'
          % Two independent row vectors of [x']_x
          r1 = Sp(1, :);
          r2 = Sp(2, :);
          Ci = zeros(4, 27);
          idx = 0;
          for i0 = 1:3                   % tensor index (x- component)
              for k = 1:3                % column of [x']_x
                   for l = 1:3           % column of [x'']_x
                        idx = idx + 1;
                        Ci(1, idx) = x(i0) * r1(k) * u(l); % (1,1)
                        Ci(2, idx) = x(i0) * r1(k) * v(l); % (1,2)
                        Ci(3, idx) = x(i0) * r2(k) * u(l); % (2,1)
                        Ci(4, idx) = x(i0) * r2(k) * v(l); % (2,2)
                   end
              end
          end
          C((4*(i-1) +1) :(4*i), :) = Ci;
     end
     % --- reduce 27 -> 24 parameters via the bilinear map M ---
     M = build_M();                       % 27 x 24, see Lemma lem4 -6-1
     Ctil = C * M;                        % 4N x 24
     % Solve the homogeneous system via SVD
     [~, ~, V] = svd(Ctil, 'econ');
     w = V(:, end);                       % 24 x 1, smallest singular value
     T = recover_tensor(w);             % reshape w -> 3 x 3 x 3
end
function S = skew(v)
     S = [ 0, -v(3),   v(2);
           v(3),    0, -v(1);
          -v(2), v(1),    0 ];
end
