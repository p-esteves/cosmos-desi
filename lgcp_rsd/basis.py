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


def make_radial_shell_edges(r_randoms, n_shells, weights=None):
    """Computes `n_shells - 1` interior radial quantile edges partitioning `r_randoms`
    into `n_shells` equal-weight radial shells for the Radial Integral Constraint (RIC).

    Returns `None` when `n_shells <= 1` (standard rank-1 global integral constraint).
    """
    n_shells = int(n_shells)
    if n_shells <= 1:
        return None
    r = np.asarray(r_randoms, dtype=np.float64)
    probs = np.linspace(0.0, 1.0, n_shells + 1)[1:-1]
    if weights is None:
        return np.quantile(r, probs)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(r)
    r_s = r[order]
    cdf = np.cumsum(w[order])
    cdf /= max(float(cdf[-1]), 1e-12)
    return np.interp(probs, cdf, r_s)


def _shell_indices(r, shell_edges):
    """Maps radii `r` to integer shell indices in {0, ..., len(shell_edges)}."""
    return np.searchsorted(np.asarray(shell_edges, dtype=np.float64), np.asarray(r, dtype=np.float64), side="right")


def accumulate_catalog_vectors(
    points, weights, emb, kvec, kmag, rhat, a_over_r, dtype=np.float32, chunk=4096,
    r=None, shell_edges=None,
):
    """Computes d_sum = D^T w and e_sum = E^T w in O(chunk * M) memory without allocating (N, 2M).

    When `shell_edges` (shape `(B-1,)`) and radial distances `r` are provided, also accumulates
    per-shell vectors and returns `(d_sum, e_sum, shell_info)` for the Radial Integral Constraint.
    """
    N, M = points.shape[0], kvec.shape[0]
    d_sum = np.zeros(2 * M, dtype=np.float64)
    e_sum = np.zeros(2 * M, dtype=np.float64)
    w_f = np.asarray(weights, dtype=np.float64)
    use_shells = shell_edges is not None
    if use_shells:
        if r is None:
            raise ValueError("`r` is required when `shell_edges` is provided.")
        s_idx_all = _shell_indices(r, shell_edges)
        n_sh = len(shell_edges) + 1
        d_sh = np.zeros((n_sh, 2 * M), dtype=np.float64)
        e_sh = np.zeros((n_sh, 2 * M), dtype=np.float64)
        w_sh = np.zeros(n_sh, dtype=np.float64)

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        D_ch, E_ch = design_matrices(points[s:e], emb, kvec, kmag, rhat[s:e], a_over_r[s:e], dtype=dtype, chunk=chunk)
        w_ch = w_f[s:e]
        D64 = D_ch.astype(np.float64)
        E64 = E_ch.astype(np.float64)
        d_sum += D64.T @ w_ch
        e_sum += E64.T @ w_ch
        if use_shells:
            s_ch = s_idx_all[s:e]
            for b in range(n_sh):
                mb = s_ch == b
                if np.any(mb):
                    wb = w_ch[mb]
                    w_sh[b] += float(np.sum(wb))
                    d_sh[b] += D64[mb].T @ wb
                    e_sh[b] += E64[mb].T @ wb

    if not use_shells:
        return d_sum, e_sum
    shell_info = {
        "d_shells": d_sh,
        "e_shells": e_sh,
        "w_shells": w_sh,
        "shell_edges": np.asarray(shell_edges, dtype=np.float64),
    }
    return d_sum, e_sum, shell_info


def _accumulate_moments_core(points, weights, emb, kvec, kmag, rhat, a_over_r, dtype=np.float32, chunk=4096,
                             include_w2=False, r=None, shell_edges=None):
    """Shared float64 accumulator for weighted first and second Kaiser design moments."""
    N, M = points.shape[0], kvec.shape[0]
    M2 = 2 * M
    d_sum = np.zeros(M2, dtype=np.float64)
    e_sum = np.zeros(M2, dtype=np.float64)
    M_DD = np.zeros((M2, M2), dtype=np.float64)
    M_DE = np.zeros((M2, M2), dtype=np.float64)
    M_EE = np.zeros((M2, M2), dtype=np.float64)
    w_all = np.asarray(weights, dtype=np.float64)

    if include_w2:
        d_sum2 = np.zeros(M2, dtype=np.float64)
        e_sum2 = np.zeros(M2, dtype=np.float64)
        M_DD2 = np.zeros((M2, M2), dtype=np.float64)
        M_DE2 = np.zeros((M2, M2), dtype=np.float64)
        M_EE2 = np.zeros((M2, M2), dtype=np.float64)

    use_shells = shell_edges is not None
    if use_shells:
        if r is None:
            raise ValueError("`r` is required when `shell_edges` is provided.")
        s_idx_all = _shell_indices(r, shell_edges)
        n_sh = len(shell_edges) + 1
        d_r_sh = np.zeros((n_sh, M2), dtype=np.float64)
        e_r_sh = np.zeros((n_sh, M2), dtype=np.float64)
        nr_w_sh = np.zeros(n_sh, dtype=np.float64)
        if include_w2:
            d_r2_sh = np.zeros((n_sh, M2), dtype=np.float64)
            e_r2_sh = np.zeros((n_sh, M2), dtype=np.float64)
            w2_sh = np.zeros(n_sh, dtype=np.float64)

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        D_ch, E_ch = design_matrices(points[s:e], emb, kvec, kmag, rhat[s:e], a_over_r[s:e], dtype=dtype, chunk=chunk)
        w_ch = w_all[s:e]
        D64 = D_ch.astype(np.float64)
        E64 = E_ch.astype(np.float64)
        d_sum += D64.T @ w_ch
        e_sum += E64.T @ w_ch
        sw = np.sqrt(w_ch)[:, None]
        if dtype == np.float32:
            sw32 = sw.astype(np.float32)
            Dw = D_ch * sw32
            Ew = E_ch * sw32
            M_DD += (Dw.T @ Dw).astype(np.float64)
            M_DE += (Dw.T @ Ew).astype(np.float64)
            M_EE += (Ew.T @ Ew).astype(np.float64)
        else:
            Dw = D64 * sw
            Ew = E64 * sw
            M_DD += Dw.T @ Dw
            M_DE += Dw.T @ Ew
            M_EE += Ew.T @ Ew
        if include_w2:
            w2_ch = w_ch ** 2
            d_sum2 += D64.T @ w2_ch
            e_sum2 += E64.T @ w2_ch
            if dtype == np.float32:
                w32 = w_ch.astype(np.float32)[:, None]
                Dw2 = D_ch * w32
                Ew2 = E_ch * w32
                M_DD2 += (Dw2.T @ Dw2).astype(np.float64)
                M_DE2 += (Dw2.T @ Ew2).astype(np.float64)
                M_EE2 += (Ew2.T @ Ew2).astype(np.float64)
            else:
                Dw2 = D64 * w_ch[:, None]
                Ew2 = E64 * w_ch[:, None]
                M_DD2 += Dw2.T @ Dw2
                M_DE2 += Dw2.T @ Ew2
                M_EE2 += Ew2.T @ Ew2
        if use_shells:
            s_ch = s_idx_all[s:e]
            for b in range(n_sh):
                mb = s_ch == b
                if np.any(mb):
                    wb = w_ch[mb]
                    nr_w_sh[b] += float(np.sum(wb))
                    d_r_sh[b] += D64[mb].T @ wb
                    e_r_sh[b] += E64[mb].T @ wb
                    if include_w2:
                        w2b = wb ** 2
                        w2_sh[b] += float(np.sum(w2b))
                        d_r2_sh[b] += D64[mb].T @ w2b
                        e_r2_sh[b] += E64[mb].T @ w2b

    ric_info = None
    if use_shells:
        ric_info = {
            "d_r_shells": d_r_sh,
            "e_r_shells": e_r_sh,
            "nr_w_shells": nr_w_sh,
            "shell_edges": np.asarray(shell_edges, dtype=np.float64),
        }
        if include_w2:
            ric_info["d_r2_shells"] = d_r2_sh
            ric_info["e_r2_shells"] = e_r2_sh
            ric_info["w2_shells"] = w2_sh

    if not include_w2 and not use_shells:
        return d_sum, e_sum, M_DD, M_DE, M_EE
    if not include_w2 and use_shells:
        return d_sum, e_sum, M_DD, M_DE, M_EE, ric_info
    w2_info = {
        "d_r2": d_sum2,
        "e_r2": e_sum2,
        "M_DD2": M_DD2,
        "M_DE2": M_DE2,
        "M_EE2": M_EE2,
        "w2_sum": float(np.sum(w_all ** 2)),
    }
    if not use_shells:
        return d_sum, e_sum, M_DD, M_DE, M_EE, w2_info
    return d_sum, e_sum, M_DD, M_DE, M_EE, w2_info, ric_info


def accumulate_random_moments(points, weights, emb, kvec, kmag, rhat, a_over_r, dtype=np.float32, chunk=4096,
                              return_w2=False, r=None, shell_edges=None):
    """Accumulates d_r = D_r^T w_r, e_r = E_r^T w_r, and float64 second-moment matrices
    M_DD = D_r^T diag(w_r) D_r, M_DE = D_r^T diag(w_r) E_r, M_EE = E_r^T diag(w_r) E_r
    in O(chunk * M + M^2) memory. When `return_w2=True`, also returns the w_r^2 shot-noise
    moments. When `shell_edges` (and `r`) are provided, appends `ric_info` as the last return.
    """
    return _accumulate_moments_core(
        points, weights, emb, kvec, kmag, rhat, a_over_r,
        dtype=dtype, chunk=chunk, include_w2=return_w2, r=r, shell_edges=shell_edges,
    )


def accumulate_weighted_shot_moments(points, weights, emb, kvec, kmag, rhat, a_over_r, dtype=np.float32, chunk=4096):
    """Computes exact quadratic-weight moments D^T w^2, E^T w^2, D^T diag(w^2) D, etc.
    for inhomogeneous Poisson catalogs with non-unit weights.
    """
    w_sq = np.asarray(weights, dtype=np.float64) ** 2
    d_w2, e_w2, M_DD2, M_DE2, M_EE2 = _accumulate_moments_core(
        points, w_sq, emb, kvec, kmag, rhat, a_over_r,
        dtype=dtype, chunk=chunk, include_w2=False,
    )
    return {
        "d_r2": d_w2,
        "e_r2": e_w2,
        "M_DD2": M_DD2,
        "M_DE2": M_DE2,
        "M_EE2": M_EE2,
        "w2_sum": float(np.sum(w_sq)),
    }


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
    rhat_f = rhat.astype(dtype, copy=False)

    c_cos, c_sin = c_f[:M], c_f[M:]
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        x = points[s:e].astype(dtype, copy=False) - orig_f[None, :]
        ph = x @ kvec_f.T
        C, S = np.cos(ph), np.sin(ph)
        delta[s:e] = C @ c_cos + S @ c_sin
        q_mode = (-S * c_cos[None, :] + C * c_sin[None, :]) / kmag2
        psi_ch = q_mode @ kvec_f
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
    """NGP assignment. Returns (cell_centers, summed_weights, flat_idx) for non-empty cells."""
    n = np.ceil(emb.lengths / cell).astype(int)
    idx = np.floor((points - emb.origin[None, :]) / cell).astype(int)
    idx = np.clip(idx, 0, n - 1)
    flat = np.ravel_multi_index(idx.T, n)
    uniq, inv = np.unique(flat, return_inverse=True)
    w = np.bincount(inv, weights=weights)
    ijk = np.stack(np.unravel_index(uniq, n), axis=1)
    centers = emb.origin[None, :] + (ijk + 0.5) * cell
    return centers, w, uniq


def bin_to_mesh_cic(points, weights, emb, cell):
    """Trilinear Cloud-in-Cell (CIC) assignment onto cells centered at origin + (i+0.5)*cell."""
    n = np.ceil(emb.lengths / cell).astype(int)
    g = (points - emb.origin[None, :]) / cell - 0.5
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    weights_f = np.asarray(weights, dtype=np.float64)
    n_tot = int(np.prod(n))
    grid_w = np.zeros(n_tot, dtype=np.float64)
    for dx in (0, 1):
        wx = f[:, 0] if dx else (1.0 - f[:, 0])
        ix = np.clip(i0[:, 0] + dx, 0, n[0] - 1)
        for dy in (0, 1):
            wxy = wx * (f[:, 1] if dy else (1.0 - f[:, 1]))
            iy = np.clip(i0[:, 1] + dy, 0, n[1] - 1)
            for dz in (0, 1):
                wxyz = weights_f * wxy * (f[:, 2] if dz else (1.0 - f[:, 2]))
                iz = np.clip(i0[:, 2] + dz, 0, n[2] - 1)
                flat = np.ravel_multi_index((ix, iy, iz), n)
                grid_w += np.bincount(flat, weights=wxyz, minlength=n_tot)
    uniq = np.flatnonzero(grid_w > 0.0)
    w = grid_w[uniq]
    ijk = np.stack(np.unravel_index(uniq, n), axis=1)
    centers = emb.origin[None, :] + (ijk + 0.5) * cell
    return centers, w, uniq


def bin_pair_to_mesh(data, randoms, emb, cell, wd=None, wr=None, scheme="cic"):
    """Bins data and randoms on the same mesh (`scheme`: 'cic' or 'ngp')."""
    wd = np.ones(len(data), dtype=np.float64) if wd is None else wd
    wr = np.ones(len(randoms), dtype=np.float64) if wr is None else wr
    fn = bin_to_mesh_cic if scheme == "cic" else bin_to_mesh
    cd, nd, _ = fn(data, wd, emb, cell)
    cr, nr, _ = fn(randoms, wr, emb, cell)
    return cd, nd, cr, nr


def mas_window(kvec, cell, order=2):
    """Mass-assignment window function W_MAS(k) = prod_a sinc(k_a * cell / (2 pi))^order."""
    return np.prod(np.sinc(kvec * (cell / (2.0 * np.pi))) ** order, axis=1)
