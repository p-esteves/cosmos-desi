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
from scipy.stats import binom, chi2, norm, ttest_rel, wilcoxon


def sbc_ranks(posterior_samples, truth_values, seed=0):
    """Computes discrete SBC rank statistics r_i in {0, ..., L} with random tie-breaking.

    Supports both rectangular 2D arrays (n_sims, n_draws) and sequences of 1D arrays with
    varying lengths (e.g. mixed IMH and NUTS-fallback ensembles), thinning each row evenly
    to the minimum draw count L_min so all ranks share the same discrete uniform null.
    """
    truth = np.asarray(truth_values, dtype=np.float64)
    if isinstance(posterior_samples, np.ndarray) and posterior_samples.ndim == 2:
        samples = np.asarray(posterior_samples, dtype=np.float64)
    else:
        rows = [np.asarray(x, dtype=np.float64).ravel() for x in posterior_samples]
        if len(rows) == 0:
            raise ValueError("Empty posterior_samples.")
        l_min = min(len(r) for r in rows)
        if l_min < 1:
            raise ValueError("Each posterior draw array must be non-empty.")
        samples = np.vstack([
            r if len(r) == l_min else r[np.floor(np.arange(l_min) * len(r) / l_min).astype(int)]
            for r in rows
        ])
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


def wilson_ci(k, n, z=1.959963984540054):
    """Two-sided Wilson score interval for binomial proportion k / n."""
    n = int(n)
    if n <= 0:
        return [0.0, 1.0]
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + 0.5 * z2 / n) / denom
    half = (z / denom) * np.sqrt(max(p * (1.0 - p) / n + 0.25 * z2 / (n * n), 0.0))
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def _gpdfit_zs(x, min_grid_pts=30):
    """Empirical-Bayes profile-likelihood GPD fit (Zhang & Stephens 2009; Vehtari et al. 2024).

    Parameters
    ----------
    x : 1D array of strictly positive sorted tail excesses (ascending).

    Returns
    -------
    k_hat : float
        Estimated GPD shape parameter (tail index).
    sigma : float
        Estimated GPD scale parameter.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 5 or x[-1] <= 0.0:
        return 0.0, 1.0
    m = int(min_grid_pts + np.floor(np.sqrt(n)))
    q25 = x[max(0, int(np.floor(0.25 * n + 0.5)) - 1)]
    if q25 <= 0.0:
        q25 = float(np.mean(x))
    j = np.arange(1, m + 1, dtype=np.float64)
    # Zhang & Stephens (2009) prior grid over theta = -k / sigma
    theta = 1.0 / x[-1] + (1.0 - np.sqrt(m / (j - 0.5))) / (3.0 * q25)
    # Vectorized profile log-likelihood over theta = -k / sigma (Vehtari et al. 2024 sign convention:
    # 1 - F(x) = (1 + k x / sigma)^{-1/k} = (1 - theta x)^{-1/k}, so k > 0 is heavy-tailed).
    prod = np.maximum(1.0 - theta[:, None] * x[None, :], 1e-15)
    k_grid = np.mean(np.log(prod), axis=1)
    sigma_grid = -k_grid / np.where(np.abs(theta) > 1e-15, theta, 1e-15)
    valid = (sigma_grid > 0.0) & np.isfinite(k_grid) & np.isfinite(sigma_grid)
    if not np.any(valid):
        return 0.0, float(np.mean(x))
    theta_v = theta[valid]
    k_v = k_grid[valid]
    sigma_v = sigma_grid[valid]
    # Profile log-likelihood: l(theta) = -n * (log(sigma) + k + 1)
    l_v = -n * (np.log(sigma_v) + k_v + 1.0)
    w = np.exp(l_v - np.max(l_v))
    w /= np.sum(w)
    theta_hat = float(np.sum(w * theta_v))
    k_hat = float(np.mean(np.log(np.maximum(1.0 - theta_hat * x, 1e-15))))
    sigma_hat = float(-k_hat / theta_hat) if abs(theta_hat) > 1e-15 else float(np.mean(x))
    # Weakly informative empirical prior shrinkage toward 0.5 (Vehtari et al. 2024, Sec. 3.2.4)
    k_shrunk = float((n * k_hat + 10.0 * 0.5) / (n + 10.0))
    return k_shrunk, max(sigma_hat, 1e-12)


def psis_khat(log_weights):
    """Pareto Smoothed Importance Sampling diagnostic k-hat (Vehtari et al. 2024, JMLR 25).

    Computes the generalized Pareto tail shape k-hat of importance weights, raw IS ESS,
    and Pareto-smoothed IS ESS. Values k-hat < 0.5 indicate reliable importance sampling;
    0.5 <= k-hat <= 0.7 is acceptable with caution; k-hat > 0.7 indicates unreliable IS.
    """
    lw = np.asarray(log_weights, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    s = len(lw)
    if s < 20:
        return {"khat": float("nan"), "ess_raw": 0.0, "ess_psis": 0.0, "n_tail": 0}

    lw_shift = lw - np.max(lw)
    w_raw = np.exp(lw_shift)
    p_raw = w_raw / np.sum(w_raw)
    ess_raw = float(1.0 / np.sum(p_raw ** 2))

    # Vehtari et al. (2024) tail size M = min(S / 5, 3 * sqrt(S))
    m_tail = int(min(s // 5, int(np.floor(3.0 * np.sqrt(s)))))
    m_tail = max(5, min(m_tail, s - 2))

    order = np.argsort(lw_shift)
    lw_sorted = lw_shift[order]
    cutoff = lw_sorted[s - m_tail - 1]
    tail_lw = lw_sorted[s - m_tail:]
    excess = np.expm1(np.maximum(tail_lw - cutoff, 0.0))

    if np.all(excess <= 1e-12):
        # Constant / nearly constant importance weights -> ideal proposal
        return {"khat": 0.0, "ess_raw": ess_raw, "ess_psis": ess_raw, "n_tail": m_tail}

    khat, sigma = _gpdfit_zs(excess)

    # Smooth tail weights with expected GPD order statistics (truncated at max weight)
    probs = (np.arange(1, m_tail + 1, dtype=np.float64) - 0.5) / float(m_tail)
    if abs(khat) < 1e-6:
        q_gpd = -sigma * np.log1p(-probs)
    else:
        q_gpd = (sigma / khat) * (np.power(1.0 - probs, -khat) - 1.0)
    lw_smooth = lw_sorted.copy()
    lw_tail_new = cutoff + np.log1p(np.maximum(q_gpd, 0.0))
    lw_smooth[s - m_tail:] = np.minimum(lw_tail_new, 0.0)
    w_s = np.exp(lw_smooth - np.max(lw_smooth))
    p_s = w_s / np.sum(w_s)
    ess_psis = float(1.0 / np.sum(p_s ** 2))
    return {
        "khat": float(khat),
        "ess_raw": ess_raw,
        "ess_psis": ess_psis,
        "n_tail": int(m_tail),
    }


def holm_bonferroni(p_values):
    """Holm-Bonferroni step-down adjusted p-values (preserving input order)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj_sorted[rank] = running_max
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj.tolist()


def paired_method_comparison(pm_a, pm_b, n_boot=10000, seed=0):
    """Paired statistical comparison of two methods evaluated on identical mocks.

    Parameters
    ----------
    pm_a, pm_b : dict
        `per_mock` dictionaries produced by `ensemble_metrics(..., return_per_mock=True)`
        with keys `mean`, `std`, `truth`, `crps`, `log_score`, `hit68`, `hit95`.
    """
    ma, sa, ta = np.asarray(pm_a["mean"], float), np.asarray(pm_a["std"], float), np.asarray(pm_a["truth"], float)
    mb, sb, tb = np.asarray(pm_b["mean"], float), np.asarray(pm_b["std"], float), np.asarray(pm_b["truth"], float)
    if len(ma) != len(mb):
        raise ValueError(f"Mismatched mock counts: {len(ma)} vs {len(mb)}")
    n = len(ma)
    ea, eb = ma - ta, mb - tb
    crps_a, crps_b = np.asarray(pm_a["crps"], float), np.asarray(pm_b["crps"], float)
    ls_a, ls_b = np.asarray(pm_a["log_score"], float), np.asarray(pm_b["log_score"], float)
    h68_a, h68_b = np.asarray(pm_a["hit68"], float), np.asarray(pm_b["hit68"], float)
    h95_a, h95_b = np.asarray(pm_a["hit95"], float), np.asarray(pm_b["hit95"], float)

    d_crps = crps_a - crps_b
    d_ls = ls_a - ls_b
    d_h68 = h68_a - h68_b
    d_h95 = h95_a - h95_b

    r_a = float(np.std(ea, ddof=1) / max(np.mean(sa), 1e-12)) if n > 1 else 1.0
    r_b = float(np.std(eb, ddof=1) / max(np.mean(sb), 1e-12)) if n > 1 else 1.0
    d_r = r_a - r_b

    rng = np.random.default_rng(seed)
    idx_boot = rng.integers(0, n, size=(n_boot, n))
    b_dcrps = np.mean(d_crps[idx_boot], axis=1)
    b_dls = np.mean(d_ls[idx_boot], axis=1)
    b_dh68 = np.mean(d_h68[idx_boot], axis=1)
    b_dh95 = np.mean(d_h95[idx_boot], axis=1)
    b_ra = np.std(ea[idx_boot], axis=1, ddof=1) / np.maximum(np.mean(sa[idx_boot], axis=1), 1e-12)
    b_rb = np.std(eb[idx_boot], axis=1, ddof=1) / np.maximum(np.mean(sb[idx_boot], axis=1), 1e-12)
    b_dr = b_ra - b_rb
    b_rel_crps = np.mean(d_crps[idx_boot], axis=1) / np.maximum(np.mean(crps_b[idx_boot], axis=1), 1e-12)

    def _wilcoxon_p(diff):
        if np.all(np.abs(diff) < 1e-15):
            return 1.0
        try:
            return float(wilcoxon(diff, alternative="two-sided").pvalue)
        except Exception:
            return 1.0

    def _ttest_p(diff):
        if np.std(diff) < 1e-15 or len(diff) < 2:
            return 1.0
        return float(ttest_rel(diff, np.zeros_like(diff)).pvalue)

    def _boot_pval(boot_arr):
        p_pos = float(np.mean(boot_arr >= 0.0))
        p_neg = float(np.mean(boot_arr <= 0.0))
        return float(min(1.0, 2.0 * min(p_pos, p_neg)))

    mean_dcrps = float(np.mean(d_crps))
    rel_crps = float(mean_dcrps / max(float(np.mean(crps_b)), 1e-12))

    return {
        "n": int(n),
        "delta_crps": mean_dcrps,
        "delta_crps_ci95": [float(np.quantile(b_dcrps, 0.025)), float(np.quantile(b_dcrps, 0.975))],
        "rel_crps": rel_crps,
        "rel_crps_ci95": [float(np.quantile(b_rel_crps, 0.025)), float(np.quantile(b_rel_crps, 0.975))],
        "p_wilcoxon_crps": _wilcoxon_p(d_crps),
        "p_ttest_crps": _ttest_p(d_crps),
        "delta_log_score": float(np.mean(d_ls)),
        "delta_log_score_ci95": [float(np.quantile(b_dls, 0.025)), float(np.quantile(b_dls, 0.975))],
        "p_wilcoxon_log_score": _wilcoxon_p(d_ls),
        "delta_r_sigma": float(d_r),
        "delta_r_sigma_ci95": [float(np.quantile(b_dr, 0.025)), float(np.quantile(b_dr, 0.975))],
        "p_boot_r_sigma": _boot_pval(b_dr),
        "delta_cov68": float(np.mean(d_h68)),
        "delta_cov68_ci95": [float(np.quantile(b_dh68, 0.025)), float(np.quantile(b_dh68, 0.975))],
        "delta_cov95": float(np.mean(d_h95)),
        "delta_cov95_ci95": [float(np.quantile(b_dh95, 0.025)), float(np.quantile(b_dh95, 0.975))],
    }


def ensemble_metrics(means, stds, truths, samples_list=None, n_boot=1000, seed=0, return_per_mock=False):
    """Computes astrostatistics calibration, proper scoring rules, coverage metrics, and 95% CIs."""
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

    if samples_list is not None:
        s_list = [np.asarray(x, dtype=np.float64).ravel() for x in samples_list]
        q16 = np.array([np.quantile(x, 0.158655) for x in s_list], dtype=np.float64)
        q84 = np.array([np.quantile(x, 0.841345) for x in s_list], dtype=np.float64)
        q025 = np.array([np.quantile(x, 0.02275) for x in s_list], dtype=np.float64)
        q975 = np.array([np.quantile(x, 0.97725) for x in s_list], dtype=np.float64)
        hit68 = ((t >= q16) & (t <= q84)).astype(np.float64)
        hit95 = ((t >= q025) & (t <= q975)).astype(np.float64)
        crps_vals = np.array([empirical_crps(s_list[i], t[i]) for i in range(n)], dtype=np.float64)
    else:
        hit68 = (np.abs(pull) <= 1.0).astype(np.float64)
        hit95 = (np.abs(pull) <= 2.0).astype(np.float64)
        crps_vals = np.array([gaussian_crps(m[i], s[i], t[i]) for i in range(n)], dtype=np.float64)

    cov68 = float(np.mean(hit68))
    cov95 = float(np.mean(hit95))
    ls_vals = -0.5 * (pull ** 2) - np.log(np.maximum(s, 1e-12)) - 0.5 * np.log(2.0 * np.pi)
    log_score = float(np.mean(ls_vals))

    rng = np.random.default_rng(seed)
    if n > 2:
        idx_b = rng.integers(0, n, size=(n_boot, n))
        boot_r = np.std(err[idx_b], axis=1, ddof=1) / np.maximum(np.mean(s[idx_b], axis=1), 1e-12)
        r_lo, r_hi = float(np.quantile(boot_r, 0.025)), float(np.quantile(boot_r, 0.975))
        boot_crps = np.mean(crps_vals[idx_b], axis=1)
        crps_lo, crps_hi = float(np.quantile(boot_crps, 0.025)), float(np.quantile(boot_crps, 0.975))
        boot_ls = np.mean(ls_vals[idx_b], axis=1)
        ls_lo, ls_hi = float(np.quantile(boot_ls, 0.025)), float(np.quantile(boot_ls, 0.975))
    else:
        r_lo, r_hi = r_sigma, r_sigma
        crps_lo = crps_hi = float(np.mean(crps_vals))
        ls_lo = ls_hi = log_score

    out = {
        "n": int(n),
        "bias": mean_bias,
        "bias_se": se_bias,
        "bias_over_sigma": mean_bias / max(mean_std, 1e-12),
        "bias_over_sigma_se": se_bias / max(mean_std, 1e-12),
        "pull_mean": float(np.mean(pull)),
        "pull_se": float(np.std(pull, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "emp_std": emp_std,
        "mean_std": mean_std,
        "r_sigma": float(r_sigma),
        "r_sigma_ci95": [r_lo, r_hi],
        "cov68": cov68,
        "cov68_ci95": wilson_ci(int(np.sum(hit68)), n),
        "cov95": cov95,
        "cov95_ci95": wilson_ci(int(np.sum(hit95)), n),
        "crps": float(np.mean(crps_vals)),
        "crps_se": float(np.std(crps_vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "crps_ci95": [crps_lo, crps_hi],
        "log_score": log_score,
        "log_score_se": float(np.std(ls_vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "log_score_ci95": [ls_lo, ls_hi],
    }
    if return_per_mock:
        out["per_mock"] = {
            "mean": m.tolist(),
            "std": s.tolist(),
            "truth": t.tolist(),
            "crps": crps_vals.tolist(),
            "log_score": ls_vals.tolist(),
            "hit68": hit68.astype(int).tolist(),
            "hit95": hit95.astype(int).tolist(),
        }
    return out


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
            h68 = z <= 1.0
            h95 = z <= 2.0
            n_m = int(np.sum(m))
            out["cov68"] = float(np.mean(h68))
            out["cov95"] = float(np.mean(h95))
            out["cov68_ci95"] = wilson_ci(int(np.sum(h68)), n_m)
            out["cov95_ci95"] = wilson_ci(int(np.sum(h95)), n_m)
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


def posterior_sample_consistency(draws_by_patch, keys, bounds=None, edge_frac=0.02, seed=0):
    """Non-Gaussian inter-patch consistency diagnostics from MCMC draws plus prior-boundary checks.

    For each pair of patches (i, j) and each parameter k, evaluates the empirical distribution
    of Delta_k = theta_i - theta_j from independent draw pairings, reporting the two-sided
    tail probability p_diff = 2 * min(P(Delta > 0), P(Delta < 0)) and equivalent Gaussian sigma.
    Also checks what fraction of draws in each patch sit within `edge_frac` of prior boundaries.
    """
    names = list(draws_by_patch.keys())
    rng = np.random.default_rng(seed)
    pairwise = {}
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            na, nb = names[a_i], names[b_i]
            pair_key = f"{na}_vs_{nb}"
            pairwise[pair_key] = {}
            for k in keys:
                da = np.asarray(draws_by_patch[na][k], dtype=np.float64)
                db = np.asarray(draws_by_patch[nb][k], dtype=np.float64)
                n_draw = min(len(da), len(db))
                diff = da[rng.permutation(len(da))[:n_draw]] - db[rng.permutation(len(db))[:n_draw]]
                p_pos = float(np.mean(diff > 0.0))
                p_neg = float(np.mean(diff < 0.0))
                p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
                eq_sig = float(norm.isf(max(0.5 * p_two, 1e-12))) if p_two < 1.0 else 0.0
                pairwise[pair_key][k] = {
                    "mean_diff": float(np.mean(diff)),
                    "std_diff": float(np.std(diff)),
                    "p_two_sided": p_two,
                    "equiv_sigma": eq_sig,
                }

    boundary = {}
    if bounds is not None:
        for nm in names:
            boundary[nm] = {}
            for k in keys:
                if k not in bounds:
                    continue
                lo, hi = float(bounds[k][0]), float(bounds[k][1])
                span = hi - lo
                d = np.asarray(draws_by_patch[nm][k], dtype=np.float64)
                boundary[nm][k] = {
                    "frac_near_lo": float(np.mean(d <= lo + edge_frac * span)),
                    "frac_near_hi": float(np.mean(d >= hi - edge_frac * span)),
                }

    # Restricted Gaussian chi^2 over `keys` (e.g. well-constrained (bs8, fs8) -> 4 dof for 3 patches)
    means = [[float(np.mean(draws_by_patch[nm][k])) for k in keys] for nm in names]
    covs = [np.cov(np.column_stack([draws_by_patch[nm][k] for k in keys]), rowvar=False) for nm in names]
    chi2_sub = interpatch_consistency(means, covs)
    return {
        "keys": list(keys),
        "chi2_restricted": chi2_sub,
        "pairwise": pairwise,
        "prior_boundary": boundary,
    }


def summarize_sampler_certification(draws_list, khat_thresh=0.7):
    """Summarizes PSIS-khat and NUTS fallback statistics across an ensemble of posteriors."""
    n = len(draws_list)
    khats = []
    n_lt05 = 0
    n_05_07 = 0
    n_gt07 = 0
    n_fallback = 0
    n_uncertified = 0
    for d in draws_list:
        samp = d.get("_sampler", "imh")
        kh = d.get("_imh_khat", d.get("_psis_khat", None))
        if kh is not None and np.isfinite(kh):
            khats.append(float(kh))
            if kh < 0.5:
                n_lt05 += 1
            elif kh <= khat_thresh:
                n_05_07 += 1
            else:
                n_gt07 += 1
        if samp == "nuts_fallback":
            n_fallback += 1
        # Uncertified if NUTS fallback still had divergences or Rhat > 1.05, or IMH had khat > thresh without fallback
        if samp in ("nuts", "nuts_fallback"):
            rhats = list(d.get("_rhat", {}).values())
            max_rhat = max(rhats) if rhats else 1.0
            if d.get("_diverging", 0) > 0 or max_rhat > 1.05:
                n_uncertified += 1
        elif kh is None or not np.isfinite(kh) or kh > khat_thresh:
            n_uncertified += 1
    return {
        "n_total": int(n),
        "n_khat_lt_05": int(n_lt05),
        "n_khat_05_07": int(n_05_07),
        "n_khat_gt_07": int(n_gt07),
        "frac_khat_lt_05": float(n_lt05 / max(n, 1)),
        "frac_khat_05_07": float(n_05_07 / max(n, 1)),
        "frac_khat_gt_07": float(n_gt07 / max(n, 1)),
        "n_fallback": int(n_fallback),
        "n_uncertified": int(n_uncertified),
        "khat_median": float(np.median(khats)) if khats else None,
        "khat_max": float(np.max(khats)) if khats else None,
    }
