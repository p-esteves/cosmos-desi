"""Astrostatistics validation diagnostics for field-level RSD inference.

Includes:
* Simulation-Based Calibration (SBC) ranks (Talts et al. 2018)
* Simultaneous graphical uniformity test & bands for ECDF differences
  (Sailynoja, Burkner & Vehtari 2022, Stat. Comput. 32, 32)
* Ensemble bias, r_sigma calibration, credible-interval coverage, CRPS & log-score
* Scale-dependent displacement cross-correlation r(k) and boundary-distance binning
* Multi-patch chi^2 consistency test for DESI sub-volumes
"""

import numpy as np
from scipy.stats import binom, chi2, norm


def sbc_ranks(posterior_samples, truth_values, seed=0):
    """Computes discrete SBC rank statistics r_i in {0, ..., L} with random tie-breaking."""
    samples = np.asarray(posterior_samples, dtype=np.float64)
    truth = np.asarray(truth_values, dtype=np.float64)
    if samples.ndim != 2 or len(truth) != samples.shape[0]:
        raise ValueError("Expected shapes (n_sims, n_draws) and (n_sims,).")
    n_sims, n_draws = samples.shape
    less = np.sum(samples < truth[:, None], axis=1)
    equal = np.sum(samples == truth[:, None], axis=1)
    if np.any(equal > 0):
        rng = np.random.default_rng(seed)
        tie_add = np.array([rng.integers(0, int(eq) + 1) if eq > 0 else 0 for eq in equal])
        ranks = less + tie_add
    else:
        ranks = less
    return {
        "ranks": ranks.astype(int),
        "n_sims": int(n_sims),
        "n_draws": int(n_draws),
        "u": (ranks + 0.5) / (n_draws + 1.0),
    }


def sailynoja_ecdf_bands(ranks, n_draws, alpha=0.05, n_mc=4000, max_eval=60, seed=0):
    """Simultaneous (1 - alpha) uniformity test on discrete SBC ranks
    (Sailynoja, Burkner & Vehtari 2022, Stat. Comput. 32, 32).

    Evaluates the ECDF at equispaced interior points z_j = j / (K_eval + 1) on [0, 1],
    calibrates the simultaneous pointwise binomial tail level gamma_alpha via Monte Carlo
    replicates of discrete uniform ranks on {0, ..., n_draws}, and returns the ECDF
    difference F_hat(z) - z, simultaneous confidence band, and exact MC p-value.
    """
    r = np.asarray(ranks, dtype=np.int64)
    n_sims = len(r)
    k_eval = min(int(n_draws), int(max_eval))
    # Map thresholds cleanly onto discrete rank cutoffs in {0, ..., n_draws}
    thresh = np.unique(np.round(np.linspace(0, n_draws - 1, k_eval)).astype(np.int64))
    z_grid = (thresh + 1.0) / (n_draws + 1.0)

    def _min_binom_pval(ecdf_counts):
        p_lo = binom.cdf(ecdf_counts, n_sims, z_grid)
        p_hi = binom.sf(ecdf_counts - 1, n_sims, z_grid)
        two_sided = np.minimum(1.0, 2.0 * np.minimum(p_lo, p_hi))
        return float(np.min(two_sided))

    obs_counts = np.sum(r[:, None] <= thresh[None, :], axis=0)
    p_min_obs = _min_binom_pval(obs_counts)

    rng = np.random.default_rng(seed)
    p_mins = np.empty(n_mc, dtype=np.float64)
    for m in range(n_mc):
        r_mc = rng.integers(0, n_draws + 1, size=n_sims)
        cnt_mc = np.sum(r_mc[:, None] <= thresh[None, :], axis=0)
        p_mins[m] = _min_binom_pval(cnt_mc)

    gamma_alpha = float(np.quantile(p_mins, alpha))
    p_value = float((1.0 + np.sum(p_mins <= p_min_obs)) / (1.0 + n_mc))

    ecdf_obs = obs_counts / float(n_sims)
    lo = binom.ppf(0.5 * gamma_alpha, n_sims, z_grid) / float(n_sims)
    hi = binom.ppf(1.0 - 0.5 * gamma_alpha, n_sims, z_grid) / float(n_sims)

    # Prepend (0, 0) and append (1, 0) for clean plotting
    z_full = np.concatenate([[0.0], z_grid, [1.0]])
    diff_full = np.concatenate([[0.0], ecdf_obs - z_grid, [0.0]])
    lo_full = np.concatenate([[0.0], lo - z_grid, [0.0]])
    hi_full = np.concatenate([[0.0], hi - z_grid, [0.0]])

    return {
        "z": z_full.tolist(),
        "ecdf_diff": diff_full.tolist(),
        "band_lo": lo_full.tolist(),
        "band_hi": hi_full.tolist(),
        "gamma_alpha": gamma_alpha,
        "p_value": p_value,
        "alpha": float(alpha),
        "n_sims": int(n_sims),
        "n_draws": int(n_draws),
    }


def empirical_crps(samples_1d, truth):
    """Exact O(M log M) empirical Continuous Ranked Probability Score for one forecast."""
    x = np.sort(np.asarray(samples_1d, dtype=np.float64))
    m = len(x)
    term1 = np.mean(np.abs(x - float(truth)))
    # E|X - X'| = (2 / M^2) sum_{i=0}^{M-1} (2*i - M + 1) * x_(i)
    idx = np.arange(m, dtype=np.float64)
    e_xx = 2.0 / (m * m) * np.sum((2.0 * idx - m + 1.0) * x)
    return float(term1 - 0.5 * e_xx)


def gaussian_crps(mu, sigma, truth):
    """Closed-form CRPS for N(mu, sigma^2) predictive distribution."""
    s = max(float(sigma), 1e-12)
    z = (float(truth) - float(mu)) / s
    return float(s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)))


def ensemble_metrics(means, stds, truths, samples_list=None, n_boot=1000, seed=0):
    """Computes astrostatistics calibration, proper scoring rules, and coverage metrics."""
    m = np.asarray(means, dtype=np.float64)
    s = np.asarray(stds, dtype=np.float64)
    t = np.asarray(truths, dtype=np.float64)
    n = len(m)
    err = m - t
    pull = err / np.maximum(s, 1e-12)

    mean_bias = float(np.mean(err))
    se_bias = float(np.std(err, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    mean_std = float(np.mean(s))
    emp_std = float(np.std(err, ddof=1)) if n > 1 else 0.0
    r_sigma = emp_std / max(mean_std, 1e-12)

    rng = np.random.default_rng(seed)
    if n > 2:
        boot_r = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_r[b] = np.std(err[idx], ddof=1) / max(np.mean(s[idx]), 1e-12)
        r_lo, r_hi = float(np.quantile(boot_r, 0.025)), float(np.quantile(boot_r, 0.975))
    else:
        r_lo, r_hi = r_sigma, r_sigma

    if samples_list is not None:
        arr = np.asarray(samples_list, dtype=np.float64)
        q16, q84 = np.quantile(arr, [0.158655, 0.841345], axis=1)
        q025, q975 = np.quantile(arr, [0.02275, 0.97725], axis=1)
        cov68 = float(np.mean((t >= q16) & (t <= q84)))
        cov95 = float(np.mean((t >= q025) & (t <= q975)))
        crps_vals = [empirical_crps(arr[i], t[i]) for i in range(n)]
    else:
        cov68 = float(np.mean(np.abs(pull) <= 1.0))
        cov95 = float(np.mean(np.abs(pull) <= 2.0))
        crps_vals = [gaussian_crps(m[i], s[i], t[i]) for i in range(n)]

    log_score = float(np.mean(-0.5 * (pull ** 2) - np.log(np.maximum(s, 1e-12)) - 0.5 * np.log(2.0 * np.pi)))

    return {
        "n": int(n),
        "bias": mean_bias,
        "bias_se": se_bias,
        "bias_over_sigma": mean_bias / max(mean_std, 1e-12),
        "pull_mean": float(np.mean(pull)),
        "pull_se": float(np.std(pull, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "emp_std": emp_std,
        "mean_std": mean_std,
        "r_sigma": float(r_sigma),
        "r_sigma_ci95": [r_lo, r_hi],
        "cov68": cov68,
        "cov95": cov95,
        "crps": float(np.mean(crps_vals)),
        "log_score": log_score,
    }


def displacement_rk(rec_grid, true_grid, box_lengths, mask_grid, k_edges):
    """Isotropic cross-correlation r(k) between reconstructed and true 3D displacement fields
    (shape Nx, Ny, Nz, 3) masked to the survey volume `mask_grid`.
    """
    nx, ny, nz, _ = rec_grid.shape
    lx, ly, lz = box_lengths
    w = mask_grid.astype(np.float64)
    w = w - np.mean(w) * 0.0  # pure binary survey window
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=lx / nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=ly / ny)
    kz = 2.0 * np.pi * np.fft.rfftfreq(nz, d=lz / nz)
    kxg, kyg, kzg = np.meshgrid(kx, ky, kz, indexing="ij")
    kmag = np.sqrt(kxg ** 2 + kyg ** 2 + kzg ** 2)

    p_cross = np.zeros_like(kmag)
    p_rec = np.zeros_like(kmag)
    p_tru = np.zeros_like(kmag)
    for a in range(3):
        rk = np.fft.rfftn(rec_grid[..., a] * w)
        tk = np.fft.rfftn(true_grid[..., a] * w)
        p_cross += (rk * np.conj(tk)).real
        p_rec += np.abs(rk) ** 2
        p_tru += np.abs(tk) ** 2

    k_cen, r_vals = [], []
    for lo, hi in zip(k_edges[:-1], k_edges[1:]):
        sel = (kmag >= lo) & (kmag < hi)
        if np.sum(sel) == 0:
            continue
        denom = np.sqrt(np.sum(p_rec[sel]) * np.sum(p_tru[sel]))
        k_cen.append(float(np.mean(kmag[sel])))
        r_vals.append(float(np.sum(p_cross[sel]) / max(denom, 1e-30)))
    return {"k": k_cen, "r": r_vals}


def boundary_recon_metrics(rec, tru, rec_std, dist, in_hole, bins=(0.0, 10.0, 20.0, 40.0, 80.0, 1e9)):
    """Computes Pearson correlation r, RMSE, and 68%/95% posterior coverage by boundary distance."""
    def _stats(m):
        if np.sum(m) < 30:
            return None
        r_val = float(np.corrcoef(rec[m].ravel(), tru[m].ravel())[0, 1])
        rmse = float(np.sqrt(np.mean((rec[m] - tru[m]) ** 2)))
        out = {"r": r_val, "rmse": rmse, "n": int(np.sum(m))}
        if rec_std is not None:
            z = np.abs(rec[m] - tru[m]) / np.maximum(rec_std[m], 1e-8)
            out["cov68"] = float(np.mean(z <= 1.0))
            out["cov95"] = float(np.mean(z <= 2.0))
            out["mean_std"] = float(np.mean(rec_std[m]))
        return out

    res = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        st = _stats((~in_hole) & (dist >= lo) & (dist < hi))
        if st is not None:
            res[f"{lo:.0f}-{hi:.0f}"] = st
    st_hole = _stats(in_hole)
    if st_hole is not None:
        res["in_hole"] = st_hole
    res["all_inside"] = _stats(~in_hole)
    return res


def interpatch_consistency(means, covs):
    """Generalized inverse-variance combination and chi^2 consistency test across independent patches."""
    means_arr = [np.asarray(m, dtype=np.float64) for m in means]
    prec_list = [np.linalg.inv(np.asarray(c, dtype=np.float64)) for c in covs]
    prec_sum = sum(prec_list)
    cov_comb = np.linalg.inv(prec_sum)
    mean_comb = cov_comb @ sum(P @ m for P, m in zip(prec_list, means_arr))

    chi2_val = float(sum((m - mean_comb) @ P @ (m - mean_comb) for m, P in zip(means_arr, prec_list)))
    dof = int(len(mean_comb) * (len(means_arr) - 1))
    pval = float(chi2.sf(chi2_val, dof)) if dof > 0 else 1.0
    return {
        "combined_mean": mean_comb.tolist(),
        "combined_std": np.sqrt(np.diag(cov_comb)).tolist(),
        "combined_cov": cov_comb.tolist(),
        "chi2": chi2_val,
        "dof": dof,
        "p_value": pval,
    }
