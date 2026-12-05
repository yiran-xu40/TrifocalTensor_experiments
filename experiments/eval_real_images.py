#!/usr/bin/env python3
"""
Real-image evaluation of trifocal tensor estimation for
"Trifocal Tensors in Three-View Geometry".

Python (numpy-only) implementation, equivalent to the MATLAB reference
evaluate_real_images.m (supplementary S3). Written because the local MATLAB
license has expired; the pipeline, solver and metric definitions are identical
(normalized DLT, PPP residual, point transfer, e_R / e_t).

Datasets:
  (1) Oxford VGG "corridor" sequence (11 frames, ground-truth cameras bt.NNN.P)
  (2) KITTI raw drive 2011_09_26_0117 (city) with OXTS GPS/INS ground truth.
      Only the required grayscale frames + oxts logs are fetched from the
      official S3 archive via HTTP range requests (no full 2.8 GB download).

Features: Harris corners + normalized 11x11 patch descriptors, matched by
nearest neighbor with a 0.8 ratio test (classical multi-view benchmark
practice, cf. the Oxford evaluations).
"""

import argparse
import io
import os
import struct
import sys
import zlib
import zipfile
from pathlib import Path

import numpy as np

# Data lives in <repo>/data by default, so the script works from any working
# directory. Override with --data-dir or the TRIFOCAL_DATA environment variable.
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("TRIFOCAL_DATA", REPO_ROOT / "data"))

rng = np.random.default_rng(42)

# ============================= image I/O =================================

def load_pgm(path):
    with open(path, "rb") as f:
        data = f.read()
    if not data.startswith(b"P5"):
        raise ValueError("not a binary PGM: %s" % path)
    # parse header tokens (width, height, maxval), skipping comments
    pos, vals = 2, []
    while len(vals) < 3:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while data[pos:pos + 1] not in (b"\n", b""):
                pos += 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        vals.append(int(data[start:pos]))
    pos += 1  # single whitespace after maxval
    w, h, _ = vals
    img = np.frombuffer(data, np.uint8, w * h, pos).reshape(h, w)
    return img.astype(np.float64) / 255.0


def load_png_bytes(raw):
    import tempfile, os
    # no external libs: decode via minimal PNG reader (8-bit grayscale/RGB)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w, h, bitd, ctype = 8, b"", 0, 0, 0, 0
    while pos < len(raw):
        ln = struct.unpack(">I", raw[pos:pos + 4])[0]
        typ = raw[pos + 4:pos + 8]
        chunk = raw[pos + 8:pos + 8 + ln]
        if typ == b"IHDR":
            w, h, bitd, ctype = struct.unpack(">IIBB", chunk[:10])
        elif typ == b"IDAT":
            idat += chunk
        elif typ == b"IEND":
            break
        pos += 12 + ln
    d = zlib.decompress(idat)
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    assert bitd == 8, "unsupported bit depth %d" % bitd
    stride = w * ch
    out = np.zeros((h, w * ch), np.uint8)
    prev = np.zeros(stride, np.uint8)
    p = 0
    for y in range(h):
        ft = d[p]; p += 1
        line = np.frombuffer(d, np.uint8, stride, p).copy(); p += stride
        if ft == 1:   # Sub
            for i in range(ch, stride):
                line[i] = (int(line[i]) + int(line[i - ch])) & 0xFF
        elif ft == 2: # Up
            line = (line + prev) & 0xFF
        elif ft == 3: # Average
            for i in range(stride):
                a = line[i - ch] if i >= ch else 0
                line[i] = (line[i] + ((int(a) + int(prev[i])) >> 1)) & 0xFF
        elif ft == 4: # Paeth
            for i in range(stride):
                a = int(line[i - ch]) if i >= ch else 0
                b = int(prev[i]); c = int(prev[i - ch]) if i >= ch else 0
                pp = a + b - c
                pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 0xFF
        out[y] = line
        prev = line
    img = out.reshape(h, w, ch)
    if ch == 1:
        img = img[..., 0]
    elif ch == 3:
        img = img[..., :3].mean(axis=2)
    elif ch == 4:
        img = img[..., :3].mean(axis=2)
    return img.astype(np.float64) / 255.0


# ============================= features ==================================

def gaussian_blur(img, sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = np.apply_along_axis(lambda m: np.convolve(m, k, "same"), 0, img)
    out = np.apply_along_axis(lambda m: np.convolve(m, k, "same"), 1, out)
    return out


def harris_corners(img, n_feats=2000):
    I = gaussian_blur(img, 1.0)
    Ix = np.zeros_like(I); Iy = np.zeros_like(I)
    Ix[:, 1:-1] = (I[:, 2:] - I[:, :-2]) * 0.5
    Iy[1:-1, :] = (I[2:, :] - I[:-2, :]) * 0.5
    sIxx = gaussian_blur(Ix * Ix, 1.5)
    sIyy = gaussian_blur(Iy * Iy, 1.5)
    sIxy = gaussian_blur(Ix * Iy, 1.5)
    R = (sIxx * sIyy - sIxy ** 2) - 0.04 * (sIxx + sIyy) ** 2
    # non-maximum suppression (3x3)
    nms = np.ones_like(R, bool)
    nms[1:-1, 1:-1] &= R[1:-1, 1:-1] >= R[:-2, 1:-1]
    nms[1:-1, 1:-1] &= R[1:-1, 1:-1] >= R[2:, 1:-1]
    nms[1:-1, 1:-1] &= R[1:-1, 1:-1] >= R[1:-1, :-2]
    nms[1:-1, 1:-1] &= R[1:-1, 1:-1] >= R[1:-1, 2:]
    Rm = np.where(nms, R, -np.inf)
    Rm[:12, :] = -np.inf; Rm[-12:, :] = -np.inf
    Rm[:, :12] = -np.inf; Rm[:, -12:] = -np.inf
    flat = Rm.ravel()
    idx = np.argpartition(flat, -n_feats)[-n_feats:]
    idx = idx[np.argsort(-flat[idx])]
    ys, xs = np.unravel_index(idx, R.shape)
    pts = np.stack([xs, ys]).astype(float)          # 2xN pixel coords
    return pts, I


def patch_descriptors(img, pts, half=5):
    """normalized 11x11 patches, N x 121"""
    n = pts.shape[1]
    d = np.zeros((n, (2 * half + 1) ** 2))
    H, W = img.shape
    for i in range(n):
        x, y = int(round(pts[0, i])), int(round(pts[1, i]))
        p = img[y - half:y + half + 1, x - half:x + half + 1].ravel()
        p = p - p.mean()
        nr = np.linalg.norm(p)
        d[i] = p / nr if nr > 1e-8 else 0
    return d


def match_ratio(d1, d2, ratio=0.8):
    """nearest-neighbor + ratio test; returns list of (i1, i2)"""
    d2t = d2.T
    sim = d1 @ d2t                       # cosine-like; descriptors are normalized
    out = []
    for i in range(d1.shape[0]):
        row = sim[i]
        j = int(np.argmax(row))
        v1 = row[j]
        row2 = row.copy(); row2[j] = -np.inf
        v2 = row2.max()
        # distance-based Lowe ratio: (1-sim_best) <= ratio * (1-sim_second)
        if v1 > 0.5 and (1.0 - v1) <= ratio * (1.0 - v2):
            out.append((i, j, v1))
    return out


# ======================= trifocal estimation (NDLT) =======================

def normalize_points(x):
    """x: 3xN homogeneous -> normalized, T such that hat_x = T x"""
    xe = x[:2] / x[2]
    c = xe.mean(axis=1)
    d = np.sqrt(((xe - c[:, None]) ** 2).sum(axis=0)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return T @ x, T


def estimate_trifocal_ndlt(x1, x2, x3):
    """Normalized DLT for the trifocal tensor from 3xN point triplets."""
    N = x1.shape[1]
    assert N >= 7
    h1, T1 = normalize_points(x1)
    h2, T2 = normalize_points(x2)
    h3, T3 = normalize_points(x3)
    C = np.zeros((4 * N, 27))
    for i in range(N):
        p1, p2, p3 = h1[:, i], h2[:, i], h3[:, i]
        sk2 = np.array([[0, -p2[2], p2[1]], [p2[2], 0, -p2[0]], [-p2[1], p2[0], 0]])
        sk3 = np.array([[0, -p3[2], p3[1]], [p3[2], 0, -p3[0]], [-p3[1], p3[0], 0]])
        # block[m1*2+m2, i*9 + j*3 + k] = x1_i * sk2[m1,j] * sk3[m2,k]
        blk = (p1[None, None, :, None, None] * sk2[:2][:, None, None, :, None]
               * sk3[:2][None, :, None, None, :]).reshape(4, 27)
        C[4 * i:4 * i + 4] = blk
    _, _, Vt = np.linalg.svd(C)
    That = Vt[-1].reshape(3, 3, 3)               # T(i, j, k), in normalized coords
    # Denormalization: h_a = T_a x_a transforms the tensor as
    #   That = Tt x_1 (T1^{-1})^T x_2 T2 x_3 T3,
    # so the inverse is  Tt = That x_1 T1 x_2 T2^{-1} x_3 T3^{-1}:
    #   Tt[a,b,c] = sum_ijk T1[i,a] T2inv[b,j] T3inv[c,k] That[i,j,k]
    iT2, iT3 = np.linalg.inv(T2), np.linalg.inv(T3)
    T = np.einsum("ia,bj,ck,ijk->abc", T1, iT2, iT3, That)
    return T / np.linalg.norm(T)


def ppp_residual(T, x1, x2, x3):
    """Frobenius-norm PPP residual per triplet: ||[x2]x * X * [x3]x||_F,
    X = sum_i x1_i T_i."""
    n = x1.shape[1]
    r = np.zeros(n)
    for i in range(n):
        X = np.einsum("i,ijk->jk", x1[:, i], T)
        sk2 = skew(x2[:, i]); sk3 = skew(x3[:, i])
        r[i] = np.linalg.norm(sk2 @ X @ sk3)
    return r


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def transfer_point(T, x1, x2):
    """transfer view-1 point to view 3 given x2. With X = sum_i x1_i T_i one has
    [x2]x X = w x3^T (rank-1, ROW space spanned by x3), so x3 is the principal
    RIGHT singular vector of [x2]x X."""
    X = np.einsum("i,ijk->jk", x1, T)
    M = skew(x2) @ X
    _, S, Vt = np.linalg.svd(M)
    v = Vt[0]
    return v / v[2] if abs(v[2]) > 1e-12 else v


def _unit(x):
    return x / np.linalg.norm(x, axis=0, keepdims=True)


def ransac_trifocal(x1, x2, x3, thr_res=3e-3, iters=500):
    """RANSAC on the PPP residual computed with unit-norm homogeneous points
    (threshold thr_res is in radians-equivalent angular units)."""
    N = x1.shape[1]
    u1, u2, u3 = _unit(x1), _unit(x2), _unit(x3)
    best_inl = None
    for _ in range(iters):
        idx = rng.choice(N, 10, replace=False)
        try:
            Ti = estimate_trifocal_ndlt(x1[:, idx], x2[:, idx], x3[:, idx])
        except Exception:
            continue
        r = ppp_residual(Ti, u1, u2, u3)
        inl = np.where(r < thr_res)[0]
        if best_inl is None or len(inl) > len(best_inl):
            best_inl = inl
    # refit twice on inliers
    T = estimate_trifocal_ndlt(x1[:, best_inl], x2[:, best_inl], x3[:, best_inl])
    for _ in range(2):
        r = ppp_residual(T, u1, u2, u3)
        inl = np.where(r < thr_res)[0]
        if len(inl) >= 10:
            T = estimate_trifocal_ndlt(x1[:, inl], x2[:, inl], x3[:, inl])
            best_inl = inl
    # iterative refinement: re-select inliers with a 3x-median adaptive threshold
    for _ in range(4):
        r = ppp_residual(T, u1, u2, u3)
        thr = max(3.0 * np.median(r[best_inl]), 1e-6)
        keep = np.where(r < thr)[0]
        if len(keep) < 10:
            break
        T = estimate_trifocal_ndlt(x1[:, keep], x2[:, keep], x3[:, keep])
        best_inl = keep
    return T, np.asarray(best_inl)


# ===================== poses from the trifocal tensor =====================

def epipoles_from_tensor(T):
    """e' minimizes the second singular value of [e']x T_i (rank-1 condition);
    grid search over the sphere + local refinement. Then e'' = null space of
    stacked [e']x T_i."""
    best, be = None, None
    # coarse grid
    for th in np.linspace(0, np.pi, 61):
        for ph in np.linspace(0, 2 * np.pi, 121):
            e = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
            s = _rank2_score(e, T)
            if best is None or s < best:
                best, be = s, e
    # refine
    for step in (0.05, 0.01, 0.002):
        improved = True
        while improved:
            improved = False
            for d in np.eye(3) * step:
                for sg in (1, -1):
                    e2 = be + sg * d
                    e2 /= np.linalg.norm(e2)
                    s = _rank2_score(e2, T)
                    if s < best - 1e-15:
                        best, be, improved = s, e2, True
    e1 = be / be[2] if abs(be[2]) > 1e-12 else be
    sk1 = skew(be)
    A = np.vstack([sk1 @ T[i] for i in range(3)])       # 9x3, rows all ~ e''^T
    _, _, Vt = np.linalg.svd(A)
    e2 = Vt[0]                                          # top right singular vector
    e2 = e2 / e2[2] if abs(e2[2]) > 1e-12 else e2
    return e1, e2


def _rank2_score(e, T):
    """sum of (sigma2/sigma1)^2 of [e]x T_i -- minimal (0) iff e is epipole"""
    sk = skew(e)
    s = 0.0
    for i in range(3):
        sv = np.linalg.svd(sk @ T[i], compute_uv=False)
        s += (sv[1] / max(sv[0], 1e-30)) ** 2
    return s


def F_from_tensor(T, e1, e2):
    """F21 = [e']x [T1 e'', T2 e'', T3 e'']/||e''||^2 ;
       F31 = -[e'']x [T1^T e', T2^T e', T3^T e']/||e'||^2"""
    n1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 0 else e1
    n2 = e2 / np.linalg.norm(e2) if np.linalg.norm(e2) > 0 else e2
    cols = np.stack([T[i] @ n2 for i in range(3)], axis=1)   # 3x3
    F21 = skew(n1) @ cols / max(np.linalg.norm(n2) ** 2, 1e-12)
    cols2 = np.stack([T[i].T @ n1 for i in range(3)], axis=1)
    F31 = -skew(n2) @ cols2 / max(np.linalg.norm(n1) ** 2, 1e-12)
    return F21 / np.linalg.norm(F21), F31 / np.linalg.norm(F31)


def rq3(A):
    """RQ decomposition of 3x3: A = R @ Q, R upper triangular, Q orthogonal."""
    Pm = np.flipud(np.eye(3))
    B = Pm @ A.T @ Pm
    Qb, Rb = np.linalg.qr(B)
    R = Pm @ Rb.T @ Pm
    Q = Pm @ Qb.T @ Pm
    d = np.sign(np.diag(R))
    d[d == 0] = 1.0                    # guard zero DIAGONAL entries only
    D = np.diag(d)
    R = R @ D
    Q = D @ Q
    return R, Q


def K_from_P(P):
    K, R = rq3(P[:, :3])
    if K[2, 2] < 0:
        K = -K; R = -R
    K /= K[2, 2]
    return K


def pose_from_E(E, x1, x2):
    """decompose essential matrix; cheirality via triangulated points"""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0: U = -U
    if np.linalg.det(Vt) < 0: Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    cands = []
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            cands.append((R, t / np.linalg.norm(t)))
    best, bs = None, -1
    for R, t in cands:
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([R, t[:, None]])
        cnt = 0
        for i in range(min(30, x1.shape[1])):
            X = triangulate(P1, P2, x1[:, i], x2[:, i])
            if X is not None and (R @ X[:3] + t)[2] > 0 and X[2] > 0:
                cnt += 1
        if cnt > bs:
            bs, best = cnt, (R, t)
    return best


def triangulate(P1, P2, x1, x2):
    A = np.vstack([
        x1[0] * P1[2] - P1[0],
        x1[1] * P1[2] - P1[1],
        x2[0] * P2[2] - P2[0],
        x2[1] * P2[2] - P2[1],
    ])
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X / X[3] if abs(X[3]) > 1e-12 else None


def pose_errors(R, t, Rg, tg):
    eR = np.degrees(np.arccos(np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1)))
    et = np.degrees(np.arccos(np.clip(t @ tg / (np.linalg.norm(t) * np.linalg.norm(tg) + 1e-12), -1, 1)))
    return eR, et


# ============================ F baseline =================================

def ransac_fundamental(x1, x2, thr=2.0, iters=1000):
    N = x1.shape[1]
    best_inl = None
    for _ in range(iters):
        idx = rng.choice(N, 8, replace=False)
        A = np.stack([x2[0, idx] * x1[0, idx], x2[0, idx] * x1[1, idx], x2[0, idx],
                      x2[1, idx] * x1[0, idx], x2[1, idx] * x1[1, idx], x2[1, idx],
                      x1[0, idx], x1[1, idx], np.ones(8)], axis=1)
        _, _, Vt = np.linalg.svd(A)
        F = Vt[-1].reshape(3, 3)
        d = sampson(F, x1, x2)
        inl = np.where(d < thr)[0]
        if best_inl is None or len(inl) > len(best_inl):
            best_inl = inl
    # normalized 8-point refit on inliers
    x1n, T1 = normalize_points(x1[:, best_inl])
    x2n, T2 = normalize_points(x2[:, best_inl])
    A = np.stack([x2n[0] * x1n[0], x2n[0] * x1n[1], x2n[0],
                  x2n[1] * x1n[0], x2n[1] * x1n[1], x2n[1],
                  x1n[0], x1n[1], np.ones(len(best_inl))], axis=1)
    _, _, Vt = np.linalg.svd(A)
    Fn = Vt[-1].reshape(3, 3)
    U, S, Vt2 = np.linalg.svd(Fn)
    S[2] = 0
    Fn = U @ np.diag(S) @ Vt2
    F = T2.T @ Fn @ T1
    return F / np.linalg.norm(F), np.asarray(best_inl)


def sampson(F, x1, x2):
    n1 = x1 / x1[2]; n2 = x2 / x2[2]
    Fx1 = F @ n1; Ftx2 = F.T @ n2
    num = np.sum(n2 * (F @ n1), axis=0) ** 2
    den = Fx1[0] ** 2 + Fx1[1] ** 2 + Ftx2[0] ** 2 + Ftx2[1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


# ====================== remote zip reader (KITTI) =========================

class RemoteZip:
    def __init__(self, url):
        import urllib.request
        self.url = url
        self.headers = {"User-Agent": "Mozilla/5.0"}

    def _fetch(self, start, length):
        import urllib.request
        req = urllib.request.Request(self.url, headers={**self.headers, "Range": f"bytes={start}-{start + length - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    def _size(self):
        import urllib.request
        req = urllib.request.Request(self.url, headers={**self.headers, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers["Content-Range"]
            return int(cr.split("/")[-1])

    def open(self):
        self.size = self._size()
        tail = self._fetch(max(0, self.size - 65536), 65536)
        eocd = tail.rfind(b"PK\x05\x06")
        assert eocd >= 0, "EOCD not found"
        cd_size, cd_off = struct.unpack("<II", tail[eocd + 12:eocd + 20])
        cd = self._fetch(cd_off, cd_size)
        self.entries = {}
        pos = 0
        while cd[pos:pos + 4] == b"PK\x01\x02":
            nlen, elen, clen = struct.unpack("<HHH", cd[pos + 28:pos + 34])
            csize, usize, method = struct.unpack("<IIH", cd[pos + 20:pos + 30])
            lho = struct.unpack("<I", cd[pos + 42:pos + 46])[0]
            name = cd[pos + 46:pos + 46 + nlen].decode()
            self.entries[name] = (lho, csize, usize, method)
            pos += 46 + nlen + elen + clen
        return self

    def read(self, name, retries=3):
        import time
        last = None
        for attempt in range(retries):
            try:
                lho = self.entries[name][0]
                hdr = self._fetch(lho, 30)
                assert hdr[:4] == b"PK\x03\x04", f"bad local header sig at {lho}"
                flags, method = struct.unpack("<HH", hdr[6:10])
                csize, usize = struct.unpack("<II", hdr[18:26])
                nlen, elen = struct.unpack("<HH", hdr[26:30])
                if 0xFFFFFFFF in (csize, usize):
                    # zip64: real sizes live in the local extra field
                    extra = self._fetch(lho + 30 + nlen, elen)
                    p = 0
                    while p + 4 <= len(extra):
                        hid, hsz = struct.unpack("<HH", extra[p:p + 4])
                        if hid == 0x0001:
                            q = p + 4
                            if usize == 0xFFFFFFFF:
                                usize = struct.unpack("<Q", extra[q:q + 8])[0]; q += 8
                            if csize == 0xFFFFFFFF:
                                csize = struct.unpack("<Q", extra[q:q + 8])[0]; q += 8
                            break
                        p += 4 + hsz
                data = self._fetch(lho + 30 + nlen + elen, csize)
                if len(data) != csize:
                    raise IOError(f"truncated fetch: got {len(data)} of {csize}")
                if method == 0:
                    return data
                out = zlib.decompress(data, -15)
                if len(out) != usize:
                    raise IOError(f"size mismatch: got {len(out)} expect {usize}")
                return out
            except Exception as ex:
                last = ex
                time.sleep(1.5 * (attempt + 1))
        raise IOError(f"read failed after {retries} tries for {name}: {last}")

    def names(self):
        return list(self.entries.keys())


KITTI_BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
KITTI_CALIB = ("calib_cam_to_cam.txt", "calib_imu_to_velo.txt", "calib_velo_to_cam.txt")


def fetch_kitti_calib():
    """fetch the three 2011_09_26 calibration files if they are not present"""
    calibdir = DATA_DIR / "kitti" / "2011_09_26"
    if all((calibdir / n).exists() for n in KITTI_CALIB):
        return calibdir
    calibdir.mkdir(parents=True, exist_ok=True)
    z = RemoteZip(KITTI_BASE + "2011_09_26_calib.zip").open()
    for n in KITTI_CALIB:
        (calibdir / n).write_bytes(z.read("2011_09_26/" + n))
    print(f"KITTI: fetched calibration -> {calibdir}")
    return calibdir


def fetch_kitti_subset():
    """fetch only needed image_00 frames and oxts logs from the remote archive"""
    import os
    zurl = KITTI_BASE + "2011_09_26_drive_0117/2011_09_26_drive_0117_sync.zip"
    outdir = str(DATA_DIR / "kitti" / "2011_09_26_2011_09_26_drive_0117_sync")
    prefix = "2011_09_26/2011_09_26_drive_0117_sync/"
    triplets = [(k, k + 5, k + 10) for k in range(1, 101, 10)]     # 10 triplets
    need = sorted({f for t in triplets for f in t})
    os.makedirs(outdir + "/image_00/data", exist_ok=True)
    os.makedirs(outdir + "/oxts/data", exist_ok=True)
    names_img = {f: prefix + f"image_00/data/{f:010d}.png" for f in need}
    names_oxt = {f: prefix + f"oxts/data/{f:010d}.txt" for f in need}
    missing = [f for f in need
               if not (os.path.exists(f"{outdir}/image_00/data/{f:010d}.png")
                       and os.path.exists(f"{outdir}/oxts/data/{f:010d}.txt"))]
    if not missing:
        return outdir, triplets
    z = RemoteZip(zurl).open()
    total = sum(z.entries[names_img[f]][1] for f in missing)
    print(f"KITTI: fetching {len(missing)} frames (~{total/1e6:.1f} MB compressed)")
    for i, f in enumerate(missing):
        raw = z.read(names_img[f])
        with open(f"{outdir}/image_00/data/{f:010d}.png", "wb") as fh:
            fh.write(raw)
        ox = z.read(names_oxt[f])
        with open(f"{outdir}/oxts/data/{f:010d}.txt", "wb") as fh:
            fh.write(ox)
        print(f"  frame {f} ({i + 1}/{len(missing)})", flush=True)
    return outdir, triplets


# ============================ datasets ===================================

def run_corridor():
    d = DATA_DIR / "corridor"
    if not (d / "bt.000.pgm").exists():
        sys.exit(f"corridor data not found in {d}; see data/README.md")
    imgs = [load_pgm(f"{d}/bt.{v:03d}.pgm") for v in (0, 4, 8)]
    Pgt = [np.loadtxt(f"{d}/bt.{v:03d}.P").reshape(3, 4) for v in (0, 4, 8)]
    K = K_from_P(Pgt[0])

    # features + triplets
    corners = [harris_corners(im, 2000) for im in imgs]
    pts = [c[0] for c in corners]
    desc = [patch_descriptors(im, p) for im, p in zip(imgs, pts)]
    m12 = match_ratio(desc[0], desc[1])
    m13 = match_ratio(desc[0], desc[2])
    map12 = {i: j for i, j, _ in m12}
    map13 = {i: j for i, j, _ in m13}
    common = sorted(set(map12) & set(map13))
    print(f"corridor: matches 1-2: {len(m12)}, 1-3: {len(m13)}, triplets: {len(common)}")
    x1 = np.vstack([pts[0][:, common], np.ones(len(common))])             # 3xN
    x2 = np.vstack([pts[1][:, [map12[i] for i in common]], np.ones(len(common))])
    x3 = np.vstack([pts[2][:, [map13[i] for i in common]], np.ones(len(common))])

    # baseline: independent pairwise F (also used for guided matching)
    F12, inl12 = ransac_fundamental(x1, x2, 2.0)
    F13, inl13 = ransac_fundamental(x1, x3, 2.0)

    # guided matching: keep triplets consistent with both pairwise models,
    # then estimate the tensor on this cleaned set (standard practice)
    guided = np.asarray(sorted(set(inl12.tolist()) & set(inl13.tolist())))
    xg1, xg2, xg3 = x1[:, guided], x2[:, guided], x3[:, guided]
    T, ginl = ransac_trifocal(xg1, xg2, xg3, thr_res=3e-4, iters=2000)
    inl = guided[ginl]                    # global indices of tensor inliers
    res = ppp_residual(T, _unit(xg1[:, ginl]), _unit(xg2[:, ginl]), _unit(xg3[:, ginl]))

    # metrics: point transfer
    terr = []
    for i in ginl:
        v = transfer_point(T, xg1[:, i], xg2[:, i])
        a = xg3[:, i] / xg3[2, i]
        terr.append(np.linalg.norm(v[:2] - a[:2]))
    terr = np.array(terr)

    # epipole/pose from tensor
    e1, e2 = epipoles_from_tensor(T)
    F21, F31 = F_from_tensor(T, e1, e2)
    R2, t2 = pose_from_E(K.T @ F21 @ K, xg1[:, ginl], xg2[:, ginl])
    R3, t3 = pose_from_E(K.T @ F31 @ K, xg1[:, ginl], xg3[:, ginl])

    # GT relative poses (fix improper-rotation convention: P ~ K[-R|-t] if det R < 0)
    def Rt_from_P(P):
        Kr, Rr = rq3(P[:, :3])
        t = np.linalg.solve(Kr, P[:, 3])
        if np.linalg.det(Rr) < 0:
            Rr, t = -Rr, -t
        Kr = Kr / Kr[2, 2]
        return Kr, Rr, t
    K1g, R1g, t1g = Rt_from_P(Pgt[0])
    K2g, R2g, t2g = Rt_from_P(Pgt[1])
    K3g, R3g, t3g = Rt_from_P(Pgt[2])
    R2_rel = R2g @ R1g.T; t2_rel = t2g - R2_rel @ t1g
    R3_rel = R3g @ R1g.T; t3_rel = t3g - R3_rel @ t1g
    eR2, et2 = pose_errors(R2, t2, R2_rel, t2_rel)
    eR3, et3 = pose_errors(R3, t3, R3_rel, t3_rel)

    # view-3 epipolar-line distance for both methods (F31 from tensor vs F13 baseline)
    def line_dist(lines, xs):
        return np.sqrt(np.mean((np.abs(np.sum(lines * xs / xs[2], axis=0)) /
                                np.maximum(np.hypot(lines[0], lines[1]), 1e-12)) ** 2))
    l3t = F31 @ (xg1[:, ginl] / xg1[2, ginl])
    l3f = F13 @ (x1[:, inl13] / x1[2, inl13])
    d_tensor = line_dist(l3t, xg3[:, ginl])
    d_f = line_dist(l3f, x3[:, inl13])

    # baseline poses from F12 / F13
    R2f, t2f = pose_from_E(K.T @ F12 @ K, x1[:, inl12], x2[:, inl12])
    R3f, t3f = pose_from_E(K.T @ F13 @ K, x1[:, inl13], x3[:, inl13])
    eR2f, et2f = pose_errors(R2f, t2f, R2_rel, t2_rel)
    eR3f, et3f = pose_errors(R3f, t3f, R3_rel, t3_rel)

    print("\n===== Oxford corridor (views 1-5-9 = bt.000/004/008) =====")
    print(f"Guided triplets           : {len(guided)}/{len(common)}")
    print(f"Inlier ratio (tensor)     : {100 * len(inl) / x1.shape[1]:6.2f} %  ({len(inl)}/{x1.shape[1]})")
    print(f"Inlier ratio (F baseline) : {100 * len(inl12) / x1.shape[1]:6.2f} %  ({len(inl12)}/{x1.shape[1]})")
    print(f"Mean PPP residual (unit)  : {np.mean(res):8.2e}")
    print(f"View-3 line distance (px) : tensor {d_tensor:8.3f} | F13-baseline {d_f:8.3f}")
    print(f"Point transfer RMS (px)   : {np.sqrt(np.mean(terr ** 2)):8.3f}  (median {np.median(terr):.3f})")
    print(f"Tensor  pose: eR2 {eR2:6.3f} eR3 {eR3:6.3f} | et2 {et2:6.3f} et3 {et3:6.3f} (deg)")
    print(f"Baseline pose: eR2 {eR2f:6.3f} eR3 {eR3f:6.3f} | et2 {et2f:6.3f} et3 {et3f:6.3f} (deg)")
    return dict(nTrips=len(common), guided=len(guided),
                inl_t=100 * len(inl) / x1.shape[1], inl_f=100 * len(inl12) / x1.shape[1],
                ppp=float(np.mean(res)), d_tensor=float(d_tensor), d_f=float(d_f),
                transfer=float(np.sqrt(np.mean(terr ** 2))),
                transfer_med=float(np.median(terr)),
                eR2=eR2, eR3=eR3, et2=et2, et3=et3,
                eR2f=eR2f, eR3f=eR3f, et2f=et2f, et3f=et3f)


def oxts_to_poses(oxts):
    """packet -> cam0 poses (pykitti convention)"""
    lat0 = oxts[0][0, 0]
    scale = np.cos(lat0 * np.pi / 180.0)
    er = 6378137.0
    poses = []
    for o in oxts:
        o = np.asarray(o, dtype=float).ravel()
        mx = scale * o[1] * np.pi * er / 180.0
        my = scale * er * np.log(np.tan((90 + o[0]) * np.pi / 360.0))
        roll, pitch, yaw = o[4], o[5], o[6]
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rz = np.array([[-sy, cy, 0], [-cy, -sy, 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [mx, my, o[2]]
        poses.append(T)
    return poses


def read_calib_file(path):
    d = {}
    for line in open(path):
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                d[k.strip()] = np.array([float(x) for x in v.split()])
            except ValueError:
                continue    # skip header lines like "calib_time: 09-Jan-2012"
    return d


def run_kitti():
    outdir, triplets = fetch_kitti_subset()
    calibdir = fetch_kitti_calib()
    calib = read_calib_file(calibdir / "calib_cam_to_cam.txt")
    K = calib["K_00"].reshape(3, 3)
    def _tr(fname):
        c = read_calib_file(fname)
        if "Tr" in c:
            return c["Tr"].reshape(3, 4)
        # older KITTI format: separate R (3x3) and T (3x1)
        return np.hstack([c["R"].reshape(3, 3), c["T"].reshape(3, 1)])
    imu2velo = _tr(calibdir / "calib_imu_to_velo.txt")
    velo2cam = _tr(calibdir / "calib_velo_to_cam.txt")
    T_imu_velo = np.vstack([imu2velo, [0, 0, 0, 1]])
    T_velo_cam = np.vstack([velo2cam, [0, 0, 0, 1]])
    # cam0 <- imu: imu->velo->cam0
    T_cam_imu = T_velo_cam @ T_imu_velo

    frames = sorted({f for t in triplets for f in t})
    oxts_raw = [np.loadtxt(f"{outdir}/oxts/data/{f:010d}.txt")[None] if True else None for f in frames]
    oxts = []
    for f in frames:
        vals = np.loadtxt(f"{outdir}/oxts/data/{f:010d}.txt")
        oxts.append(vals.reshape(1, -1))
    poses_imu = oxts_to_poses(oxts)

    def cam_pose(idx):
        f = frames[idx]
        T_w_imu = poses_imu[frames.index(f)]
        return T_cam_imu @ np.linalg.inv(T_w_imu)  # cam0 pose in world = T_cam_imu @ T_imu_w? see below
    # pose of cam0 in world: T_w_cam = T_w_imu @ inv(T_cam_imu)
    def T_w_cam(idx):
        return poses_imu[idx] @ np.linalg.inv(T_cam_imu)

    # feature pipeline on KITTI frames
    eRs2, eRs3, ets2, ets3, inlrs = [], [], [], [], []
    eRs2f, eRs3f, ets2f, ets3f = [], [], [], []
    for (a, b, c) in triplets:
        p = f"{outdir}/image_00/data"
        ia = load_png_bytes(open(f"{p}/{a:010d}.png", "rb").read())
        ib = load_png_bytes(open(f"{p}/{b:010d}.png", "rb").read())
        ic = load_png_bytes(open(f"{p}/{c:010d}.png", "rb").read())
        corners = [harris_corners(im, 2500) for im in (ia, ib, ic)]
        pts = [cn[0] for cn in corners]
        desc = [patch_descriptors(im, q) for im, q in zip((ia, ib, ic), pts)]
        m12 = match_ratio(desc[0], desc[1])
        m13 = match_ratio(desc[0], desc[2])
        map12 = {i: j for i, j, _ in m12}
        map13 = {i: j for i, j, _ in m13}
        common = sorted(set(map12) & set(map13))
        if len(common) < 30:
            print(f"  triplet {a}-{b}-{c}: only {len(common)} triplets, skipped")
            continue
        ia_, ib_, ic_ = frames.index(a), frames.index(b), frames.index(c)
        Pw1 = np.linalg.inv(T_w_cam(ia_))
        Pw2 = np.linalg.inv(T_w_cam(ib_))
        Pw3 = np.linalg.inv(T_w_cam(ic_))
        # relative poses (view1 as reference)
        T21 = np.linalg.inv(T_w_cam(ia_)) @ T_w_cam(ib_)   # cam2 pose in cam1 frame
        T31 = np.linalg.inv(T_w_cam(ia_)) @ T_w_cam(ic_)
        R2g, t2g = T21[:3, :3], T21[:3, 3]
        R3g, t3g = T31[:3, :3], T31[:3, 3]

        x1 = np.vstack([pts[0][:, common], np.ones(len(common))])
        x2 = np.vstack([pts[1][:, [map12[i] for i in common]], np.ones(len(common))])
        x3 = np.vstack([pts[2][:, [map13[i] for i in common]], np.ones(len(common))])
        try:
            Tt, inl = ransac_trifocal(x1, x2, x3, thr_res=3e-4, iters=2000)
        except Exception as ex:
            print(f"  triplet {a}: RANSAC failed ({ex})")
            continue
        inlrs.append(len(inl) / x1.shape[1])
        e1, e2 = epipoles_from_tensor(Tt)
        F21, F31 = F_from_tensor(Tt, e1, e2)
        try:
            R2, t2 = pose_from_E(K.T @ F21 @ K, x1[:, inl], x2[:, inl])
            R3, t3 = pose_from_E(K.T @ F31 @ K, x1[:, inl], x3[:, inl])
            eR2, et2 = pose_errors(R2, t2, R2g, t2g)
            eR3, et3 = pose_errors(R3, t3, R3g, t3g)
            eRs2.append(eR2); eRs3.append(eR3); ets2.append(et2); ets3.append(et3)
        except Exception as ex:
            print(f"  triplet {a}: pose decomposition failed ({ex})")
        # baseline
        F12, inl12 = ransac_fundamental(x1, x2, 2.0)
        F13, inl13 = ransac_fundamental(x1, x3, 2.0)
        try:
            R2f, t2f = pose_from_E(K.T @ F12 @ K, x1[:, inl12], x2[:, inl12])
            R3f, t3f = pose_from_E(K.T @ F13 @ K, x1[:, inl13], x3[:, inl13])
            eR2f, et2f = pose_errors(R2f, t2f, R2g, t2g)
            eR3f, et3f = pose_errors(R3f, t3f, R3g, t3g)
            eRs2f.append(eR2f); eRs3f.append(eR3f); ets2f.append(et2f); ets3f.append(et3f)
        except Exception as ex:
            print(f"  triplet {a}: baseline pose failed ({ex})")
        print(f"  triplet {a:03d}-{b:03d}-{c:03d}: {len(common)} triplets, {len(inl)} inliers", flush=True)

    print("\n===== KITTI raw drive 2011_09_26_0117 (city) =====")
    print(f"Triplets evaluated: {len(inlrs)}")
    if eRs2:
        print(f"Tensor   median eR: view2 {np.median(eRs2):6.3f}  view3 {np.median(eRs3):6.3f} deg")
        print(f"Tensor   median et: view2 {np.median(ets2):6.3f}  view3 {np.median(ets3):6.3f} deg")
    if eRs2f:
        print(f"Baseline median eR: view2 {np.median(eRs2f):6.3f}  view3 {np.median(eRs3f):6.3f} deg")
        print(f"Baseline median et: view2 {np.median(ets2f):6.3f}  view3 {np.median(ets3f):6.3f} deg")
    print(f"Median inlier ratio: {100 * np.median(inlrs):6.2f} %")
    return dict(nTrials=len(inlrs), inl=float(100 * np.median(inlrs)),
                eR2=float(np.median(eRs2)) if eRs2 else None, eR3=float(np.median(eRs3)) if eRs3 else None,
                et2=float(np.median(ets2)) if ets2 else None, et3=float(np.median(ets3)) if ets3 else None,
                eR2f=float(np.median(eRs2f)) if eRs2f else None, eR3f=float(np.median(eRs3f)) if eRs3f else None,
                et2f=float(np.median(ets2f)) if ets2f else None, et3f=float(np.median(ets3f)) if ets3f else None)


def main(argv=None):
    global DATA_DIR
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("dataset", nargs="?", default="corridor", choices=["corridor", "kitti"],
                    help="corridor reproduces Table 5.10.1; kitti is an extra check not in the paper")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help=f"data root (default: $TRIFOCAL_DATA or {REPO_ROOT / 'data'})")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional JSON file for the metrics")
    args = ap.parse_args(argv)
    if args.data_dir is not None:
        DATA_DIR = args.data_dir.resolve()
    out = run_corridor() if args.dataset == "corridor" else run_kitti()
    if args.out is not None:
        import json
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, default=float))
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
