"""Band-limited Fourier basis in a rectangular embedding box and the linear
redshift-space (Kaiser) design matrices evaluated at arbitrary points.

Field representation (Sec. II of the paper):
    delta_L(x) = sum_n W(k_n) [a_n cos(k_n.x) + b_n sin(k_n.x)],   c = [a, b] in R^{2M}

For points x with line of sight rhat(x) and alpha(r)/r:
    delta_L        = D c
    delta_g^s      = b * (D c) + f * (E c)
    E              = R - (alpha/r) * U
    R = [mu^2 C, mu^2 S]          (-(d_r u) in matrix form)
    U = [-G S, G C],  G = mu / k  (u = psi . rhat in matrix form)
with C = cos(k.x), S = sin(k.x), mu = khat . rhat. The smoothing W(k) is applied to the
coefficients, not to the matrices.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Embedding:
    origin: np.ndarray  # (3,)
    lengths: np.ndarray  # (3,)

    @property
    def volume(self):
        return float(np.prod(self.lengths))


def make_embedding(points, pad):
    lo = points.min(axis=0) - pad
    hi = points.max(axis=0) + pad
    return Embedding(origin=lo, lengths=hi - lo)


def build_modes(emb, k_max):
    """Half-space set of wavevectors with 0 < |k| < k_max for a rectangular box."""
    nmax = np.floor(k_max * emb.lengths / (2.0 * np.pi)).astype(int)
    rng_ = [np.arange(-m, m + 1) for m in nmax]
    nx, ny, nz = np.meshgrid(*rng_, indexing="ij")
    n = np.stack([nx.ravel(), ny.ravel(), nz.ravel()], axis=1)
    half = (n[:, 0] > 0) | ((n[:, 0] == 0) & (n[:, 1] > 0)) | ((n[:, 0] == 0) & (n[:, 1] == 0) & (n[:, 2] > 0))
    kvec = 2.0 * np.pi * n[half] / emb.lengths[None, :]
    kmag = np.linalg.norm(kvec, axis=1)
    keep = (kmag > 0) & (kmag < k_max)
    return kvec[keep], kmag[keep]


def _t2(u):
    """Symmetric rank-2 tensor basis (..., 6) such that t2(r) . t2(k) = (r . k)^2."""
    s2 = np.sqrt(2.0)
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    return np.stack([x * x, y * y, z * z, s2 * x * y, s2 * x * z, s2 * y * z], axis=1)


def _t4(t2):
    """Symmetric rank-4 tensor basis (..., 36) such that t4(r) . t4(k) = (r . k)^4."""
    return (t2[:, :, None] * t2[:, None, :]).reshape(len(t2), 36)


def variance_tensors(rhat, a_over_r, kvec, kmag, dtype=np.float32):
    """Precomputes low-rank direction tensors (T2, T4, ar2, K2, K4) for exact O(N + M)
    evaluation of the point-wise variance sum_n w_n [(b*s8 + f*s8 mu_n^2)^2 + (f*s8 (alpha/r) mu_n / k_n)^2].
    """
    khat = kvec / kmag[:, None]
    T2 = _t2(rhat).astype(dtype)
    T4 = _t4(T2).astype(dtype)
    K2 = _t2(khat).astype(dtype)
    K4 = _t4(K2).astype(dtype)
    ar2 = (a_over_r ** 2).astype(dtype)
    return T2, T4, ar2, K2, K4


def design_matrices(points, emb, kvec, kmag, rhat, a_over_r, dtype=np.float32, chunk=10000):
    """Returns (D, E), each of shape (N, 2M)."""
    N, M = points.shape[0], kvec.shape[0]
    D = np.empty((N, 2 * M), dtype=dtype)
    E = np.empty((N, 2 * M), dtype=dtype)
    kvec_f = kvec.astype(dtype, copy=False)
    kmag_f = kmag.astype(dtype, copy=False)
    khat = kvec_f / kmag_f[:, None]
    rhat_f = rhat.astype(dtype, copy=False)
    ar_all = a_over_r.astype(dtype, copy=False)
    orig_f = emb.origin.astype(dtype, copy=False)
    for s in range(0, N, chunk):
        x = points[s:s + chunk].astype(dtype, copy=False) - orig_f[None, :]
        ph = x @ kvec_f.T
        C, S = np.cos(ph), np.sin(ph)
        mu = rhat_f[s:s + chunk] @ khat.T
        mu2 = mu ** 2
        G = mu / kmag_f[None, :]
        ar = ar_all[s:s + chunk, None]
        D[s:s + chunk, :M] = C
        D[s:s + chunk, M:] = S
        # E = R - (alpha/r) U,  U = [-G S, G C]
        E[s:s + chunk, :M] = mu2 * C + ar * G * S
        E[s:s + chunk, M:] = mu2 * S - ar * G * C
    return D, E


def eval_kaiser_field(points, emb, kvec, kmag, rhat, a_over_r, c1, bs8, fs8, dtype=np.float32, chunk=10000):
    """Evaluates delta_g^s(x) = bs8 * (D c1) + fs8 * (E c1) in O(chunk * M) memory."""
    N = points.shape[0]
    out = np.empty(N, dtype=dtype)
    c1_f = np.asarray(c1, dtype=dtype)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        D_ch, E_ch = design_matrices(points[s:e], emb, kvec, kmag, rhat[s:e], a_over_r[s:e], dtype=dtype, chunk=chunk)
        out[s:e] = float(bs8) * (D_ch @ c1_f) + float(fs8) * (E_ch @ c1_f)
    return out


def accumulate_catalog_vectors(points, weights, emb, kvec, kmag, rhat, a_over_r, dtype=np.float32, chunk=4096):
    """Computes d_sum = D^T w and e_sum = E^T w in O(chunk * M) memory without allocating (N, 2M)."""
    N, M = points.shape[0], kvec.shape[0]
    d_sum = np.zeros(2 * M, dtype=np.float64)
    e_sum = np.zeros(2 * M, dtype=np.float64)
    w_f = np.asarray(weights, dtype=dtype)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        D_ch, E_ch = design_matrices(points[s:e], emb, kvec, kmag, rhat[s:e], a_over_r[s:e], dtype=dtype, chunk=chunk)
        w_ch = w_f[s:e]
        d_sum += D_ch.T @ w_ch
        e_sum += E_ch.T @ w_ch
    return d_sum.astype(dtype), e_sum.astype(dtype)


def accumulate_random_moments(points, weights, emb, kvec, kmag, rhat, a_over_r, dtype=np.float32, chunk=4096):
    """Accumulates d_r = D_r^T w_r, e_r = E_r^T w_r, and raw second-moment matrices
    M_DD = D_r^T diag(w_r) D_r, M_DE = D_r^T diag(w_r) E_r, M_EE = E_r^T diag(w_r) E_r
    plus B1 shot-noise diagonals in O(chunk * M + M^2) memory without allocating (N_r, 2M).
    """
    N, M = points.shape[0], kvec.shape[0]
    M2 = 2 * M
    d_sum = np.zeros(M2, dtype=np.float64)
    e_sum = np.zeros(M2, dtype=np.float64)
    M_DD = np.zeros((M2, M2), dtype=dtype)
    M_DE = np.zeros((M2, M2), dtype=dtype)
    M_EE = np.zeros((M2, M2), dtype=dtype)
    w_f = np.asarray(weights, dtype=dtype)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        D_ch, E_ch = design_matrices(points[s:e], emb, kvec, kmag, rhat[s:e], a_over_r[s:e], dtype=dtype, chunk=chunk)
        w_ch = w_f[s:e]
        d_sum += D_ch.T @ w_ch
        e_sum += E_ch.T @ w_ch
        sw = np.sqrt(w_ch)[:, None]
        Dw = D_ch * sw
        Ew = E_ch * sw
        M_DD += Dw.T @ Dw
        M_DE += Dw.T @ Ew
        M_EE += Ew.T @ Ew
    return d_sum.astype(dtype), e_sum.astype(dtype), M_DD, M_DE, M_EE


def eval_reconstructed_fields(points, rhat, emb, kvec, kmag, c_mean, dtype=np.float32, chunk=4096):
    """Evaluates reconstructed (delta_L, u_rad, psi_3d) at `points` in O(chunk * M) memory."""
    N, M = points.shape[0], kvec.shape[0]
    c_f = np.asarray(c_mean, dtype=dtype)
    delta = np.empty(N, dtype=dtype)
    u_rad = np.empty(N, dtype=dtype)
    psi_3d = np.empty((N, 3), dtype=dtype)

    orig_f = emb.origin.astype(dtype, copy=False)
    kvec_f = kvec.astype(dtype, copy=False)
    kmag_f = kmag.astype(dtype, copy=False)
    kmag2 = (kmag_f ** 2)[None, :]
    khat = kvec_f / kmag_f[:, None]
    rhat_f = rhat.astype(dtype, copy=False)

    c_cos, c_sin = c_f[:M], c_f[M:]
    # For psi_a(x) = sum_n (k_{n,a}/k_n^2) [-c_cos_n sin(k.x) + c_sin_n cos(k.x)]
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        x = points[s:e].astype(dtype, copy=False) - orig_f[None, :]
        ph = x @ kvec_f.T
        C, S = np.cos(ph), np.sin(ph)
        delta[s:e] = C @ c_cos + S @ c_sin
        q_mode = (-S * c_cos[None, :] + C * c_sin[None, :]) / kmag2  # (chunk, M)
        psi_ch = q_mode @ kvec_f  # (chunk, 3)
        psi_3d[s:e] = psi_ch
        u_rad[s:e] = np.sum(psi_ch * rhat_f[s:e], axis=1)
    return delta, u_rad, psi_3d


def los(points, mode, observer=None, fixed_dir=None):
    """Line of sight: 'radial' (rhat = (x - O)/|x - O|) or 'plane' (fixed direction)."""
    if mode == "radial":
        d = points - observer[None, :]
        r = np.linalg.norm(d, axis=1)
        return d / r[:, None], r
    if mode == "plane":
        u = fixed_dir / np.linalg.norm(fixed_dir)
        r = np.linalg.norm(points - observer[None, :], axis=1) if observer is not None else None
        return np.broadcast_to(u, points.shape).copy(), r
    raise ValueError(mode)


def bin_to_mesh(points, weights, emb, cell):
    """NGP assignment. Returns (cell_centers, summed_weights) for non-empty cells."""
    n = np.ceil(emb.lengths / cell).astype(int)
    idx = np.floor((points - emb.origin[None, :]) / cell).astype(int)
    idx = np.clip(idx, 0, n - 1)
    flat = np.ravel_multi_index(idx.T, n)
    uniq, inv = np.unique(flat, return_inverse=True)
    w = np.bincount(inv, weights=weights)
    ijk = np.stack(np.unravel_index(uniq, n), axis=1)
    centers = emb.origin[None, :] + (ijk + 0.5) * cell
    return centers, w, uniq


def bin_pair_to_mesh(data, randoms, emb, cell, wd=None, wr=None):
    """Bins data and randoms on the same mesh; returns centers/counts for both."""
    wd = np.ones(len(data)) if wd is None else wd
    wr = np.ones(len(randoms)) if wr is None else wr
    cd, nd, _ = bin_to_mesh(data, wd, emb, cell)
    cr, nr, _ = bin_to_mesh(randoms, wr, emb, cell)
    return cd, nd, cr, nr
