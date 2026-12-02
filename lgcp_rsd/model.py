"""Unbinned field-level RSD inference via Rao-Blackwellized Slepian marginal likelihood and HMC/NUTS.

Model (Sec. II-III of paper_recon/main.tex):
    delta_g^s(s) = bs8 * (D c_1) + fs8 * (E c_1),   c_1 = a_1(om) * xi,  xi ~ N(0, I_{2M})
    a_1(k; om)   = sqrt(2 P_{L, s8=1}(k; om) / V_e)

Given unbinned galaxy positions {s_i}_{i=1}^{N_g} and random catalog {s_j^r}_{j=1}^{N_r},
the exact Kaiser sufficient statistics and window matrices (accumulated in O(chunk * M) memory)
project onto mu^2-stratified Slepian modes W_S in R^{2M x K} and whiten by the exact
shot-noise Cholesky factor L_Q, yielding z in R^K with exact marginal Gaussian likelihood:
    z | theta ~ N(0, I_K + B(theta) B(theta)^T).

For fast exact evaluation inside HMC/NUTS and L-BFGS-B, precomputing the K x K Gram blocks
(G_DD, G_DE, G_EE) on 16 Chebyshev-Lobatto nodes in Omega_m reproduces _marginal_loglik_exact
to < 1e-6 while eliminating the O(K^2 M) matrix product from every leapfrog step.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import gammaln
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import effective_sample_size, gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_value

from . import basis, cosmo, diagnostics

BOUNDS = {"om": (0.10, 0.60), "bs8": (0.30, 3.00), "fs8": (0.05, 1.40)}
GR_BOUNDS = {"om": (0.10, 0.60), "s8": (0.40, 1.25), "b": (0.50, 4.00)}

N_CHEB = 16
_CHEB_U = np.cos(np.pi * np.arange(N_CHEB) / (N_CHEB - 1))
_OM_MID = 0.5 * (BOUNDS["om"][0] + BOUNDS["om"][1])
_OM_HALF = 0.5 * (BOUNDS["om"][1] - BOUNDS["om"][0])
_CHEB_OM_NODES = _OM_MID + _OM_HALF * _CHEB_U


def unit_coeff_amplitude(kmag, om, volume, R_s=0.0):
    """Prior std of each cosine/sine mode at sigma_8(z) = 1: sqrt(2 P_{L,1}(k; om) / V_e) * W(k)."""
    pk1 = cosmo.plin(kmag, om, 1.0)
    if R_s > 0.0:
        return jnp.sqrt(2.0 * pk1 / volume) * jnp.exp(-0.5 * (kmag ** 2) * (R_s ** 2))
    return jnp.sqrt(2.0 * pk1 / volume)


def coeff_amplitude(kmag, om, s8, z, volume, R_s=0.0):
    """Prior std of each mode at (om, s8, z)."""
    return s8 * cosmo.growth_D(z, om) * unit_coeff_amplitude(kmag, om, volume, R_s)


def point_variance(w_mode, bs8, fs8, T2, T4, ar2, K2, K4, kmag):
    """Exact O(N + M) evaluation of sum_{n=1}^M w_n [(b*s8 + f*s8 mu_n^2)^2 + (f*s8 (alpha/r) mu_n / k_n)^2]."""
    w0 = jnp.sum(w_mode)
    v2 = T2 @ (K2.T @ w_mode)
    v4 = T4 @ (K4.T @ w_mode)
    vk = T2 @ (K2.T @ (w_mode / (kmag ** 2)))
    return (bs8 ** 2) * w0 + 2.0 * bs8 * fs8 * v2 + (fs8 ** 2) * (v4 + ar2 * vk)


def _build_cheb_gram(F_D, F_E, kmag, volume):
    """Precomputes Chebyshev-16 polynomial coefficients for (G_DD, G_DE, G_EE) in Omega_m."""
    K = F_D.shape[0]
    F_D64 = np.asarray(F_D, dtype=np.float64)
    F_E64 = np.asarray(F_E, dtype=np.float64)
    km_j = jnp.asarray(kmag, dtype=jnp.float32)

    g_dd, g_de, g_ee = [], [], []
    for om_val in _CHEB_OM_NODES:
        a1 = np.asarray(unit_coeff_amplitude(km_j, float(om_val), float(volume), 0.0), dtype=np.float64)
        a12 = np.concatenate([a1 ** 2, a1 ** 2])
        fdw = F_D64 * a12[None, :]
        few = F_E64 * a12[None, :]
        g_dd.append((fdw @ F_D64.T).ravel())
        fe_fd = few @ F_D64.T
        g_de.append((fdw @ F_E64.T + fe_fd).ravel())
        g_ee.append((few @ F_E64.T).ravel())

    c_dd = np.polynomial.chebyshev.chebfit(_CHEB_U, np.stack(g_dd), N_CHEB - 1).reshape(N_CHEB, K, K)
    c_de = np.polynomial.chebyshev.chebfit(_CHEB_U, np.stack(g_de), N_CHEB - 1).reshape(N_CHEB, K, K)
    c_ee = np.polynomial.chebyshev.chebfit(_CHEB_U, np.stack(g_ee), N_CHEB - 1).reshape(N_CHEB, K, K)
    return (
        jnp.asarray(c_dd, dtype=jnp.float32),
        jnp.asarray(c_de, dtype=jnp.float32),
        jnp.asarray(c_ee, dtype=jnp.float32),
    )


def _cheb_weights(om):
    u = jnp.clip((om - _OM_MID) / _OM_HALF, -1.0, 1.0)
    t0 = jnp.ones_like(u)
    t1 = u
    ts = [t0, t1]
    for _ in range(2, N_CHEB):
        t2 = 2.0 * u * t1 - t0
        ts.append(t2)
        t0, t1 = t1, t2
    return jnp.stack(ts)


def precompute_random_geometry(
    d_r,
    e_r,
    M_DD,
    M_DE,
    M_EE,
    nr_w,
    kvec,
    kmag,
    axis,
    volume,
    f_vol,
    k_max,
    k_min_fit=0.016,
    k_fit=None,
    beta_fid=0.35,
    R_s=10.0,
    k_min_rec=0.020,
    slepian_mode="f_vol",
    eig_thresh=None,
    precompute_cheb=True,
    w2_info=None,
    ric_info=None,
):
    """Precomputes unit-normalized survey window matrices, mu^2-stratified Slepian basis W_S,
    Cholesky whitening factor L_Q_unit, and Chebyshev-16 Gram blocks ONCE per survey/randoms.

    When `ric_info` (from `basis.accumulate_random_moments(..., shell_edges=...)`) is provided,
    applies the exact rank-B Radial Integral Constraint (RIC) across B radial shells;
    B = 1 reduces identically to the standard rank-1 global monopole integral constraint.
    """
    kmag64 = np.asarray(kmag, dtype=np.float64)
    M = len(kmag64)
    nr_w = float(nr_w)
    d_r = np.asarray(d_r, dtype=np.float64)
    e_r = np.asarray(e_r, dtype=np.float64)
    M_DD = np.asarray(M_DD, dtype=np.float64)
    M_DE = np.asarray(M_DE, dtype=np.float64)
    M_EE = np.asarray(M_EE, dtype=np.float64)

    d_bar = d_r / nr_w
    e_bar = e_r / nr_w
    if ric_info is not None:
        nr_b = np.maximum(np.asarray(ric_info["nr_w_shells"], dtype=np.float64), 1e-12)
        f_b = nr_b / nr_w
        d_bar_b = np.asarray(ric_info["d_r_shells"], dtype=np.float64) / nr_b[:, None]
        e_bar_b = np.asarray(ric_info["e_r_shells"], dtype=np.float64) / nr_b[:, None]
        C_DD_unit = M_DD / nr_w - (d_bar_b.T * f_b[None, :]) @ d_bar_b
        C_DE_unit = M_DE / nr_w - (d_bar_b.T * f_b[None, :]) @ e_bar_b
        C_EE_unit = M_EE / nr_w - (e_bar_b.T * f_b[None, :]) @ e_bar_b
        n_ric_shells = int(len(nr_b))
    else:
        C_DD_unit = M_DD / nr_w - np.outer(d_bar, d_bar)
        C_DE_unit = M_DE / nr_w - np.outer(d_bar, e_bar)
        C_EE_unit = M_EE / nr_w - np.outer(e_bar, e_bar)
        n_ric_shells = 1
    C_ED_unit = C_DE_unit.T
    C_DE_sym_unit = C_DE_unit + C_ED_unit

    # Per-mode diagonal average of M_XY / nr_w for fast Stein-lemma point variance sigma_delta(theta)
    diag_m_dd = np.diag(M_DD) / nr_w
    diag_m_de = np.diag(M_DE) / nr_w
    diag_m_ee = np.diag(M_EE) / nr_w

    k_fit = float(0.75 * k_max) if k_fit is None else float(k_fit)
    f_vol = float(f_vol)

    if kvec is not None and axis is not None:
        kv = np.asarray(kvec, dtype=np.float64)
        ax = np.asarray(axis, dtype=np.float64)
        ax = ax / np.linalg.norm(ax)
        mu2_fid = ((kv @ ax) / kmag64) ** 2
    else:
        diag_dd = np.diag(M_DD) / nr_w
        d_norm = diag_dd[:M] + diag_dd[M:] + 1e-12
        e_diag = np.diag(C_EE_unit)
        e_norm = e_diag[:M] + e_diag[M:]
        mu2_fid = np.clip(np.sqrt(np.maximum(e_norm, 0.0) / d_norm), 0.0, 1.0)

    kmag_vec = np.concatenate([kmag64, kmag64])
    mu2_vec = np.concatenate([mu2_fid, mu2_fid])

    w_edges = [0.0, 0.20, 0.45, 0.70, 1.01]
    W_blocks = []
    slepian_evals = []
    for wi in range(4):
        mask_w = (
            (kmag_vec >= k_min_fit)
            & (kmag_vec < k_fit)
            & (mu2_vec >= w_edges[wi])
            & (mu2_vec < w_edges[wi + 1])
        )
        idx_w = np.where(mask_w)[0]
        if len(idx_w) == 0:
            continue
        C_sub = 0.5 * (C_DD_unit[np.ix_(idx_w, idx_w)] + C_DD_unit[np.ix_(idx_w, idx_w)].T)
        ew, Vw = np.linalg.eigh(C_sub)
        order = np.argsort(ew)[::-1]
        ew_sorted = ew[order]
        slepian_evals.append(ew_sorted.tolist())
        if slepian_mode == "eig_thresh" and eig_thresh is not None:
            K_w = max(1, int(np.sum(ew_sorted >= eig_thresh * max(ew_sorted[0], 1e-12))))
        else:
            K_w = max(1, int(round(f_vol * len(idx_w))))
        Vw_top = Vw[:, order[:K_w]]
        W_full = np.zeros((2 * M, K_w), dtype=np.float64)
        W_full[idx_w, :] = Vw_top
        W_blocks.append(W_full)

    W_S = np.concatenate(W_blocks, axis=1)
    K_tot = W_S.shape[1]
    bf = float(beta_fid)

    C_QQ_unit = C_DD_unit + bf * C_DE_sym_unit + (bf ** 2) * C_EE_unit
    C_QD_unit = C_DD_unit + bf * C_ED_unit
    C_QE_unit = C_DE_unit + bf * C_EE_unit

    C_QQ_S_unit = W_S.T @ C_QQ_unit @ W_S
    C_QQ_S_unit = 0.5 * (C_QQ_S_unit + C_QQ_S_unit.T)
    ew_q = np.linalg.eigvalsh(C_QQ_S_unit)
    cond_Q = float(ew_q.max() / max(ew_q.min(), 1e-12))
    L_Q_unit = np.linalg.cholesky(C_QQ_S_unit + 1e-10 * np.eye(K_tot, dtype=np.float64))

    F_D_unit = solve_triangular(L_Q_unit, W_S.T @ C_QD_unit, lower=True)
    F_E_unit = solve_triangular(L_Q_unit, W_S.T @ C_QE_unit, lower=True)

    cheb_unit = _build_cheb_gram(F_D_unit, F_E_unit, kmag64, volume) if precompute_cheb else None

    C2_unit = None
    w2_sum = None
    if w2_info is not None:
        d_r2 = np.asarray(w2_info["d_r2"], dtype=np.float64)
        e_r2 = np.asarray(w2_info["e_r2"], dtype=np.float64)
        w2_sum = float(w2_info["w2_sum"])
        M_DD2 = np.asarray(w2_info["M_DD2"], dtype=np.float64)
        M_DE2 = np.asarray(w2_info["M_DE2"], dtype=np.float64)
        M_EE2 = np.asarray(w2_info["M_EE2"], dtype=np.float64)
        if ric_info is not None and "d_r2_shells" in ric_info:
            d2_b = np.asarray(ric_info["d_r2_shells"], dtype=np.float64)
            e2_b = np.asarray(ric_info["e_r2_shells"], dtype=np.float64)
            w2_b = np.asarray(ric_info["w2_shells"], dtype=np.float64)
            C2_DD = (M_DD2 - d2_b.T @ d_bar_b - d_bar_b.T @ d2_b + (d_bar_b.T * w2_b[None, :]) @ d_bar_b) / nr_w
            C2_DE = (M_DE2 - d2_b.T @ e_bar_b - d_bar_b.T @ e2_b + (d_bar_b.T * w2_b[None, :]) @ e_bar_b) / nr_w
            C2_EE = (M_EE2 - e2_b.T @ e_bar_b - e_bar_b.T @ e2_b + (e_bar_b.T * w2_b[None, :]) @ e_bar_b) / nr_w
        else:
            C2_DD = (M_DD2 - np.outer(d_r2, d_bar) - np.outer(d_bar, d_r2) + w2_sum * np.outer(d_bar, d_bar)) / nr_w
            C2_DE = (M_DE2 - np.outer(d_r2, e_bar) - np.outer(d_bar, e_r2) + w2_sum * np.outer(d_bar, e_bar)) / nr_w
            C2_EE = (M_EE2 - np.outer(e_r2, e_bar) - np.outer(e_bar, e_r2) + w2_sum * np.outer(e_bar, e_bar)) / nr_w
        C2_unit = {"DD": C2_DD, "DE": C2_DE, "EE": C2_EE, "w2_mean_ratio": w2_sum / nr_w}

    return {
        "_is_geom": True,
        "d_r": d_r,
        "e_r": e_r,
        "d_bar": d_bar,
        "e_bar": e_bar,
        "nr_w": nr_w,
        "C_DD_unit": C_DD_unit,
        "C_DE_unit": C_DE_unit,
        "C_DE_sym_unit": C_DE_sym_unit,
        "C_EE_unit": C_EE_unit,
        "C_QD_unit": C_QD_unit,
        "C_QE_unit": C_QE_unit,
        "W_S": W_S,
        "L_Q_unit": L_Q_unit,
        "F_D_unit": F_D_unit,
        "F_E_unit": F_E_unit,
        "cheb_unit": cheb_unit,
        "C2_unit": C2_unit,
        "w2_sum": w2_sum,
        "ric_info": ric_info,
        "n_ric_shells": n_ric_shells,
        "diag_m_dd": diag_m_dd,
        "diag_m_de": diag_m_de,
        "diag_m_ee": diag_m_ee,
        "slepian_evals": slepian_evals,
        "cond_Q": cond_Q,
        "beta_fid": bf,
        "kmag": kmag64,
        "volume": float(volume),
        "f_vol": f_vol,
        "R_s": float(R_s),
        "k_max": float(k_max),
        "k_min_fit": float(k_min_fit),
        "k_fit": float(k_fit),
        "k_min_rec": float(k_min_rec),
        "K_slepian": int(K_tot),
    }


def project_galaxies_to_sufficient(
    d_g,
    e_g,
    ng_w,
    geom,
    weight_mode="unit_or_counts",
    sum_wg2=None,
    gal_ric=None,
):
    """Projects a galaxy catalog (d_g, e_g, ng_w) onto precomputed random geometry `geom`
    in O(K * 2M) time (< 1 ms for unit/count weights).

    For catalogs with per-object weights (e.g. DESI WEIGHT * WEIGHT_FKP), set
    `weight_mode='per_object'` with `geom` built with `w2_info` and pass `sum_wg2 = sum(w_g^2)`.
    When both `gal_ric` and `geom['ric_info']` are present, subtracts per-shell random
    means (Radial Integral Constraint).
    """
    ng_w = float(ng_w)
    nr_w = geom["nr_w"]
    alpha_ran = ng_w / nr_w
    tau_shot = 1.0 + alpha_ran
    bf = geom["beta_fid"]

    if gal_ric is not None and geom.get("ric_info") is not None:
        r_ric = geom["ric_info"]
        nr_b = np.maximum(np.asarray(r_ric["nr_w_shells"], dtype=np.float64), 1e-12)
        alpha_b = np.asarray(gal_ric["w_shells"], dtype=np.float64) / nr_b
        d_net = np.sum(np.asarray(gal_ric["d_shells"], dtype=np.float64) - alpha_b[:, None] * np.asarray(r_ric["d_r_shells"], dtype=np.float64), axis=0)
        e_net = np.sum(np.asarray(gal_ric["e_shells"], dtype=np.float64) - alpha_b[:, None] * np.asarray(r_ric["e_r_shells"], dtype=np.float64), axis=0)
    else:
        d_net = np.asarray(d_g, dtype=np.float64) - alpha_ran * geom["d_r"]
        e_net = np.asarray(e_g, dtype=np.float64) - alpha_ran * geom["e_r"]
    q_S = geom["W_S"].T @ (d_net + bf * e_net)

    C_DD = ng_w * geom["C_DD_unit"]
    C_DE = ng_w * geom["C_DE_unit"]
    C_DE_sym = ng_w * geom["C_DE_sym_unit"]
    C_EE = ng_w * geom["C_EE_unit"]

    if weight_mode == "per_object":
        if geom["C2_unit"] is None:
            raise ValueError("weight_mode='per_object' requires geom built with w2_info.")
        c2 = geom["C2_unit"]
        w2_r_ratio = c2["w2_mean_ratio"]
        w2_g_ratio = (float(sum_wg2) / ng_w) if sum_wg2 is not None else w2_r_ratio
        rel_g = w2_g_ratio / max(w2_r_ratio, 1e-12)
        shot_scale = ng_w * (rel_g + alpha_ran)
        C_shot_DD = shot_scale * c2["DD"]
        C_shot_DE = shot_scale * c2["DE"]
        C_shot_EE = shot_scale * c2["EE"]
        C_shot_QQ = C_shot_DD + bf * (C_shot_DE + C_shot_DE.T) + (bf ** 2) * C_shot_EE
        C_shot_QQ_S = geom["W_S"].T @ C_shot_QQ @ geom["W_S"]
        C_shot_QQ_S = 0.5 * (C_shot_QQ_S + C_shot_QQ_S.T)
        L_Q = np.linalg.cholesky(C_shot_QQ_S + 1e-10 * np.eye(geom["K_slepian"]))
        z_vec = solve_triangular(L_Q, q_S, lower=True)
        F_D = solve_triangular(L_Q, geom["W_S"].T @ (ng_w * geom["C_QD_unit"]), lower=True)
        F_E = solve_triangular(L_Q, geom["W_S"].T @ (ng_w * geom["C_QE_unit"]), lower=True)
        cheb = _build_cheb_gram(F_D, F_E, geom["kmag"], geom["volume"])
        s_sig = 1.0
        tau_shot_field = w2_g_ratio + alpha_ran * w2_r_ratio
    else:
        s_sig = ng_w / tau_shot
        z_vec = solve_triangular(geom["L_Q_unit"], q_S, lower=True) / np.sqrt(tau_shot * ng_w)
        F_D = geom["F_D_unit"] * np.sqrt(s_sig)
        F_E = geom["F_E_unit"] * np.sqrt(s_sig)
        cheb = geom["cheb_unit"]
        C_shot_DD = tau_shot * C_DD
        C_shot_DE = tau_shot * C_DE
        C_shot_EE = tau_shot * C_EE
        tau_shot_field = tau_shot

    jax_suff = {
        "z_vec": jnp.asarray(z_vec, dtype=jnp.float32),
        "kmag": jnp.asarray(geom["kmag"], dtype=jnp.float32),
        "volume": float(geom["volume"]),
        "s_sig": float(s_sig),
        "diag_m_dd": jnp.asarray(geom["diag_m_dd"], dtype=jnp.float32),
        "diag_m_de": jnp.asarray(geom["diag_m_de"], dtype=jnp.float32),
        "diag_m_ee": jnp.asarray(geom["diag_m_ee"], dtype=jnp.float32),
    }
    if cheb is not None:
        jax_suff["C_DD_cheb"], jax_suff["C_DE_cheb"], jax_suff["C_EE_cheb"] = cheb
    else:
        jax_suff["F_D"] = jnp.asarray(F_D, dtype=jnp.float32)
        jax_suff["F_E"] = jnp.asarray(F_E, dtype=jnp.float32)

    return {
        "_is_suff": True,
        "jax_suff": jax_suff,
        "F_D": F_D,
        "F_E": F_E,
        "d_net": d_net,
        "e_net": e_net,
        "C_DD": C_DD,
        "C_DE": C_DE,
        "C_DE_sym": C_DE_sym,
        "C_EE": C_EE,
        "C_shot_DD": C_shot_DD,
        "C_shot_DE": C_shot_DE,
        "C_shot_EE": C_shot_EE,
        "ng_w": ng_w,
        "nr_w": nr_w,
        "alpha_ran": alpha_ran,
        "tau_shot": tau_shot,
        "tau_shot_field": tau_shot_field,
        "n_ric_shells": geom.get("n_ric_shells", 1),
        "kmag": geom["kmag"],
        "volume": geom["volume"],
        "R_s": geom["R_s"],
        "f_vol": geom["f_vol"],
        "k_max": geom["k_max"],
        "k_min_fit": geom["k_min_fit"],
        "k_fit": geom["k_fit"],
        "k_min_rec": geom["k_min_rec"],
        "K_slepian": geom["K_slepian"],
        "cond_Q": geom["cond_Q"],
    }


def precompute_sufficient_operators(data, beta_fid=0.35, precompute_cheb=True):
    """Builds the whitened Slepian operators and full-basis window matrices from `data`."""
    kmag = np.asarray(data["kmag"], dtype=np.float64)
    ng_w = float(data["ng_w"]) if "ng_w" in data else float(np.sum(data["wg"]))
    nr_w = float(data["nr_w"]) if "nr_w" in data else float(np.sum(data["wr"]))

    if "d_g" in data and "M_DD" in data:
        d_g = np.asarray(data["d_g"], dtype=np.float64)
        e_g = np.asarray(data["e_g"], dtype=np.float64)
        d_r = np.asarray(data["d_r"], dtype=np.float64)
        e_r = np.asarray(data["e_r"], dtype=np.float64)
        M_DD = np.asarray(data["M_DD"], dtype=np.float64)
        M_DE = np.asarray(data["M_DE"], dtype=np.float64)
        M_EE = np.asarray(data["M_EE"], dtype=np.float64)
    else:
        wg = np.asarray(data["wg"], dtype=np.float64)
        wr = np.asarray(data["wr"], dtype=np.float64)
        Dg = np.asarray(data["Dg"], dtype=np.float64)
        Eg = np.asarray(data["Eg"], dtype=np.float64)
        Dr = np.asarray(data["Dr"], dtype=np.float64)
        Er = np.asarray(data["Er"], dtype=np.float64)
        d_g, e_g = Dg.T @ wg, Eg.T @ wg
        d_r, e_r = Dr.T @ wr, Er.T @ wr
        sw = np.sqrt(wr)[:, None]
        Drw, Erw = Dr * sw, Er * sw
        M_DD = Drw.T @ Drw
        M_DE = Drw.T @ Erw
        M_EE = Erw.T @ Erw

    k_max = float(data.get("k_max", float(kmag.max()) * 1.001))
    geom = precompute_random_geometry(
        d_r=d_r,
        e_r=e_r,
        M_DD=M_DD,
        M_DE=M_DE,
        M_EE=M_EE,
        nr_w=nr_w,
        kvec=data.get("kvec", None),
        kmag=kmag,
        axis=data.get("axis", None),
        volume=float(data["volume"]),
        f_vol=float(data.get("f_vol", 0.28)),
        k_max=k_max,
        k_min_fit=float(data.get("k_min_fit", 0.016)),
        k_fit=float(data.get("k_fit", 0.75 * k_max)),
        beta_fid=beta_fid,
        R_s=float(data["R_s"]),
        k_min_rec=float(data.get("k_min_rec", 0.020)),
        precompute_cheb=precompute_cheb,
        w2_info=data.get("w2_info", None),
        ric_info=data.get("ric_info", None),
    )
    weight_mode = data.get("weight_mode", "per_object" if data.get("w2_info") is not None else "unit_or_counts")
    return project_galaxies_to_sufficient(
        d_g=d_g,
        e_g=e_g,
        ng_w=ng_w,
        geom=geom,
        weight_mode=weight_mode,
        sum_wg2=data.get("sum_wg2", None),
        gal_ric=data.get("gal_ric", None),
    )


def stein_attenuation_factor(om, bs8, fs8, jax_suff):
    """Exact Stein's lemma attenuation factor c_Stein = Phi(1/sig) / [Phi(1/sig) + sig * phi(1/sig)]
    for linear Gaussian intensity truncated at zero, lambda ~ max(1 + delta, 0).
    """
    a1 = unit_coeff_amplitude(jax_suff["kmag"], om, jax_suff["volume"], 0.0)
    a12 = jnp.concatenate([a1 ** 2, a1 ** 2])
    var_d = (
        (bs8 ** 2) * jnp.sum(a12 * jax_suff["diag_m_dd"])
        + 2.0 * bs8 * fs8 * jnp.sum(a12 * jax_suff["diag_m_de"])
        + (fs8 ** 2) * jnp.sum(a12 * jax_suff["diag_m_ee"])
    )
    sig = jnp.sqrt(jnp.maximum(var_d, 1e-8))
    u = 1.0 / sig
    Phi = jax.scipy.stats.norm.cdf(u)
    phi = jax.scipy.stats.norm.pdf(u)
    return Phi / jnp.maximum(Phi + sig * phi, 1e-8)


def _marginal_loglik_exact(om, bs8, fs8, jax_suff, stein_correct=False):
    """Whitened Slepian marginal log-likelihood directly from (F_D, F_E)."""
    if stein_correct:
        c_st = stein_attenuation_factor(om, bs8, fs8, jax_suff)
        bs8 = bs8 * c_st
        fs8 = fs8 * c_st
    a1 = unit_coeff_amplitude(jax_suff["kmag"], om, jax_suff["volume"], 0.0)
    a1_vec = jnp.concatenate([a1, a1])
    B = (bs8 * jax_suff["F_D"] + fs8 * jax_suff["F_E"]) * a1_vec[None, :]
    K = jax_suff["z_vec"].shape[0]
    Sigma = jnp.eye(K, dtype=jnp.float32) + (B @ B.T)
    L_chol = jnp.linalg.cholesky(Sigma)
    v_sol = jax.scipy.linalg.solve_triangular(L_chol, jax_suff["z_vec"], lower=True)
    return -0.5 * jnp.sum(v_sol ** 2) - jnp.sum(jnp.log(jnp.diag(L_chol)))


def _marginal_loglik(om, bs8, fs8, jax_suff, stein_correct=False):
    """Evaluates ln p(z | om, bs8, fs8) using Chebyshev Gram blocks when available."""
    if "C_DD_cheb" not in jax_suff:
        return _marginal_loglik_exact(om, bs8, fs8, jax_suff, stein_correct=stein_correct)
    if stein_correct:
        c_st = stein_attenuation_factor(om, bs8, fs8, jax_suff)
        bs8 = bs8 * c_st
        fs8 = fs8 * c_st
    w = _cheb_weights(om)
    G_dd = jnp.tensordot(w, jax_suff["C_DD_cheb"], axes=1)
    G_de = jnp.tensordot(w, jax_suff["C_DE_cheb"], axes=1)
    G_ee = jnp.tensordot(w, jax_suff["C_EE_cheb"], axes=1)
    s_sig = jax_suff["s_sig"]
    K = jax_suff["z_vec"].shape[0]
    Sigma = jnp.eye(K, dtype=jnp.float32) + s_sig * (
        (bs8 ** 2) * G_dd + (bs8 * fs8) * G_de + (fs8 ** 2) * G_ee
    )
    L_chol = jnp.linalg.cholesky(Sigma)
    v_sol = jax.scipy.linalg.solve_triangular(L_chol, jax_suff["z_vec"], lower=True)
    return -0.5 * jnp.sum(v_sol ** 2) - jnp.sum(jnp.log(jnp.diag(L_chol)))


def _neg_logpost_free(th_vec, js, stein_correct=False):
    return -_marginal_loglik(th_vec[0], th_vec[1], th_vec[2], js, stein_correct=stein_correct)


def _neg_logpost_gr(th_vec, js, z_eff, stein_correct=False):
    om, s8, b = th_vec[0], th_vec[1], th_vec[2]
    dz = cosmo.growth_D(z_eff, om)
    fz = cosmo.growth_f(z_eff, om)
    return -_marginal_loglik(om, b * s8 * dz, fz * s8 * dz, js, stein_correct=stein_correct)


_FREE_VG = jax.jit(jax.value_and_grad(_neg_logpost_free), static_argnums=(2,))
_FREE_HESS = jax.jit(jax.hessian(_neg_logpost_free), static_argnums=(2,))
_GR_VG = jax.jit(jax.value_and_grad(_neg_logpost_gr), static_argnums=(2, 3))
_GR_HESS = jax.jit(jax.hessian(_neg_logpost_gr), static_argnums=(2, 3))


def posterior_field_mode(om, bs8, fs8, suff, return_chol=False):
    """Exact conditional Wiener posterior mean of all 2M Fourier modes at (om, bs8, fs8)
    using float64 Cholesky factorization.
    """
    kmag = suff["kmag"]
    a1_0 = np.asarray(unit_coeff_amplitude(jnp.asarray(kmag), float(om), suff["volume"], 0.0), dtype=np.float64)
    a1_vec = np.concatenate([a1_0, a1_0])
    tau = float(suff.get("tau_shot_field", suff["tau_shot"]))
    b_f = float(bs8)
    f_f = float(fs8)

    g_vec = a1_vec * (b_f * suff["d_net"] + f_f * suff["e_net"])
    H_mat = (b_f ** 2) * suff["C_DD"] + (b_f * f_f) * suff["C_DE_sym"] + (f_f ** 2) * suff["C_EE"]

    M2 = len(a1_vec)
    Lambda = np.eye(M2, dtype=np.float64) + (1.0 / tau) * (a1_vec[:, None] * H_mat * a1_vec[None, :])
    Lambda = 0.5 * (Lambda + Lambda.T)
    L_chol = np.linalg.cholesky(Lambda)
    v_sol = solve_triangular(L_chol, g_vec, lower=True)
    mu_xi = solve_triangular(L_chol.T, v_sol, lower=False) / tau

    R_s = suff["R_s"]
    k_min_rec = suff.get("k_min_rec", 0.0)
    filt = np.exp(-0.5 * (kmag ** 2) * (R_s ** 2)) * (kmag >= k_min_rec).astype(np.float64)
    filt_vec = np.concatenate([filt, filt])
    c1_mean = a1_vec * filt_vec * mu_xi
    if return_chol:
        return mu_xi, c1_mean, L_chol, a1_vec, filt_vec
    return mu_xi.astype(np.float32), c1_mean.astype(np.float32)


def sample_posterior_field(theta_draws, suff, eval_points, rhat_eval, emb, kvec, rng, n_draws=32, n_theta=8):
    """Joint posterior draws of physical peculiar-velocity displacement f*psi = fs8 * psi_unit
    and unit-sigma8 density field delta_1 = delta_L / (s8*D), propagating both parameter
    uncertainty in (om, bs8, fs8) and conditional Wiener covariance Lambda(theta)^{-1}.
    """
    kmag = suff["kmag"]
    if isinstance(theta_draws, dict) and "om" in theta_draws and np.ndim(theta_draws["om"]) > 0:
        n_samp = len(theta_draws["om"])
        idx = np.linspace(0, n_samp - 1, min(n_theta, n_samp), dtype=int)
        om_list = np.asarray(theta_draws["om"])[idx]
        bs8_list = np.asarray(theta_draws["bs8"])[idx]
        fs8_list = np.asarray(theta_draws["fs8"])[idx]
    else:
        om_list = [float(theta_draws["om"]["mean"])]
        bs8_list = [float(theta_draws["bs8"]["mean"])]
        fs8_list = [float(theta_draws["fs8"]["mean"])]

    per_th = max(1, int(np.ceil(n_draws / len(om_list))))
    n_pts = len(eval_points)
    d_draws, u_draws, psi_draws = [], [], []
    for om_s, bs8_s, fs8_s in zip(om_list, bs8_list, fs8_list):
        mu_xi, _, L_chol, a1_vec, filt_vec = posterior_field_mode(om_s, bs8_s, fs8_s, suff, return_chol=True)
        for _ in range(per_th):
            eps = rng.standard_normal(len(mu_xi))
            fluct = solve_triangular(L_chol.T, eps, lower=False)
            c1_draw = a1_vec * filt_vec * (mu_xi + fluct)
            d1, u1, p1 = basis.eval_reconstructed_fields(eval_points, rhat_eval, emb, kvec, kmag, c1_draw)
            d_draws.append(float(bs8_s) * d1)
            u_draws.append(float(fs8_s) * u1)
            psi_draws.append(float(fs8_s) * p1)
            if len(u_draws) >= n_draws:
                break
        if len(u_draws) >= n_draws:
            break

    d_arr = np.stack(d_draws, axis=0)
    u_arr = np.stack(u_draws, axis=0)
    p_arr = np.stack(psi_draws, axis=0)
    return {
        "b_delta_mean": np.mean(d_arr, axis=0),
        "b_delta_std": np.std(d_arr, axis=0),
        "fu_mean": np.mean(u_arr, axis=0),
        "fu_std": np.std(u_arr, axis=0),
        "fpsi_mean": np.mean(p_arr, axis=0),
        "fpsi_std": np.std(p_arr, axis=0),
        "n_draws": int(len(u_arr)),
    }


def _marginal_loglik_and_mode(om, bs8, fs8, suff):
    ll = _marginal_loglik(om, bs8, fs8, suff["jax_suff"])
    mu_xi, c1_mean = posterior_field_mode(om, bs8, fs8, suff)
    return ll, mu_xi, c1_mean


def to_device(d):
    return d


def _resolve_bounds(gr_fixed=False, bounds=None):
    base = dict(GR_BOUNDS if gr_fixed else BOUNDS)
    if bounds is not None:
        base.update(bounds)
    keys = ("om", "s8", "b") if gr_fixed else ("om", "bs8", "fs8")
    return keys, [base[k] for k in keys]


def run_vi(data, init_theta=None, compute_mode=True, gr_fixed=False, z_eff=0.50, bounds=None, stein_correct=False):
    """Maximizes the collapsed marginal log-posterior via L-BFGS-B and extracts
    the 3x3 Hessian covariance via module-level JAX autodiff (zero recompilation).
    """
    suff = data if "_is_suff" in data else precompute_sufficient_operators(data)
    js = suff["jax_suff"]
    _, b_list = _resolve_bounds(gr_fixed=gr_fixed, bounds=bounds)

    if gr_fixed:
        x0 = np.array(
            [0.5 * (b_list[0][0] + b_list[0][1]), 0.5 * (b_list[1][0] + b_list[1][1]), 0.5 * (b_list[2][0] + b_list[2][1])]
            if init_theta is None else init_theta,
            dtype=np.float64,
        )

        def fun(x):
            v, g = _GR_VG(jnp.asarray(x, dtype=jnp.float32), js, float(z_eff), bool(stein_correct))
            return float(v), np.asarray(g, dtype=np.float64)

        res = minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=b_list,
                       options={"maxiter": 100, "ftol": 1e-12, "gtol": 1e-7})
        th_hat = res.x
        H = np.asarray(_GR_HESS(jnp.asarray(th_hat, dtype=jnp.float32), js, float(z_eff), bool(stein_correct)), dtype=np.float64)
        H = 0.5 * (H + H.T)
        ew, ev = np.linalg.eigh(H)
        cov_th = ev @ np.diag(1.0 / np.maximum(ew, 1.0)) @ ev.T
        std_th = np.sqrt(np.diag(cov_th))
        dz = float(cosmo.growth_D(z_eff, th_hat[0]))
        fz = float(cosmo.growth_f(z_eff, th_hat[0]))
        bs8_hat = float(th_hat[2] * th_hat[1] * dz)
        fs8_hat = float(fz * th_hat[1] * dz)
        ll_hat = float(_marginal_loglik(float(th_hat[0]), bs8_hat, fs8_hat, js, stein_correct=bool(stein_correct)))
        if compute_mode:
            mu_hat, c1_hat = posterior_field_mode(float(th_hat[0]), bs8_hat, fs8_hat, suff)
        else:
            mu_hat = np.zeros(2 * len(suff["kmag"]), dtype=np.float32)
            c1_hat = np.zeros(2 * len(suff["kmag"]), dtype=np.float32)
        return {
            "om": {"mean": float(th_hat[0]), "std": float(std_th[0])},
            "s8": {"mean": float(th_hat[1]), "std": float(std_th[1])},
            "b": {"mean": float(th_hat[2]), "std": float(std_th[2])},
            "bs8": {"mean": bs8_hat, "std": float(bs8_hat * std_th[1] / max(th_hat[1], 1e-6))},
            "fs8": {"mean": fs8_hat, "std": float(fs8_hat * std_th[1] / max(th_hat[1], 1e-6))},
            "cov": cov_th.tolist(),
            "mu_xi": np.asarray(mu_hat, dtype=np.float32),
            "c1_mean": np.asarray(c1_hat, dtype=np.float32),
            "elbo": ll_hat,
            "_suff": suff,
        }

    x0 = np.array([0.30, 1.35, 0.45] if init_theta is None else init_theta, dtype=np.float64)

    def fun(x):
        v, g = _FREE_VG(jnp.asarray(x, dtype=jnp.float32), js, bool(stein_correct))
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=b_list,
                   options={"maxiter": 100, "ftol": 1e-12, "gtol": 1e-7})
    th_hat = res.x
    H = np.asarray(_FREE_HESS(jnp.asarray(th_hat, dtype=jnp.float32), js, bool(stein_correct)), dtype=np.float64)
    H = 0.5 * (H + H.T)
    ew, ev = np.linalg.eigh(H)
    cov_th = ev @ np.diag(1.0 / np.maximum(ew, 1.0)) @ ev.T
    std_th = np.sqrt(np.diag(cov_th))

    ll_hat = float(_marginal_loglik(float(th_hat[0]), float(th_hat[1]), float(th_hat[2]), js, stein_correct=bool(stein_correct)))
    if compute_mode:
        mu_hat, c1_hat = posterior_field_mode(float(th_hat[0]), float(th_hat[1]), float(th_hat[2]), suff)
    else:
        mu_hat = np.zeros(2 * len(suff["kmag"]), dtype=np.float32)
        c1_hat = np.zeros(2 * len(suff["kmag"]), dtype=np.float32)

    return {
        "om": {"mean": float(th_hat[0]), "std": float(std_th[0])},
        "bs8": {"mean": float(th_hat[1]), "std": float(std_th[1])},
        "fs8": {"mean": float(th_hat[2]), "std": float(std_th[2])},
        "cov": cov_th.tolist(),
        "mu_xi": np.asarray(mu_hat, dtype=np.float32),
        "c1_mean": np.asarray(c1_hat, dtype=np.float32),
        "elbo": ll_hat,
        "_suff": suff,
    }


def marginal_numpyro_model(jax_suff, bounds=None, stein_correct=False):
    """Rao-Blackwellized 3D NumPyro model for NUTS sampling of (om, bs8, fs8)."""
    b = BOUNDS if bounds is None else bounds
    om = numpyro.sample("om", dist.Uniform(*b["om"]))
    bs8 = numpyro.sample("bs8", dist.Uniform(*b["bs8"]))
    fs8 = numpyro.sample("fs8", dist.Uniform(*b["fs8"]))
    ll = _marginal_loglik(om, bs8, fs8, jax_suff, stein_correct=stein_correct)
    numpyro.factor("marginal_point_process", ll)


def marginal_numpyro_model_gr(jax_suff, z_eff=0.50, bounds=None, stein_correct=False):
    """Rao-Blackwellized 3D NumPyro model with GR growth f = Omega_m(z)^0.55."""
    gb = GR_BOUNDS if bounds is None else bounds
    om = numpyro.sample("om", dist.Uniform(*gb["om"]))
    s8 = numpyro.sample("s8", dist.Uniform(*gb["s8"]))
    b = numpyro.sample("b", dist.Uniform(*gb["b"]))
    dz = cosmo.growth_D(z_eff, om)
    fz = cosmo.growth_f(z_eff, om)
    bs8 = numpyro.deterministic("bs8", b * s8 * dz)
    fs8 = numpyro.deterministic("fs8", fz * s8 * dz)
    ll = _marginal_loglik(om, bs8, fs8, jax_suff, stein_correct=stein_correct)
    numpyro.factor("marginal_point_process", ll)


def marginal_numpyro_model_joint(jax_suffs, bounds=None):
    """Joint multi-patch Rao-Blackwellized NumPyro model summing log-likelihoods under a single prior."""
    b = BOUNDS if bounds is None else bounds
    om = numpyro.sample("om", dist.Uniform(*b["om"]))
    bs8 = numpyro.sample("bs8", dist.Uniform(*b["bs8"]))
    fs8 = numpyro.sample("fs8", dist.Uniform(*b["fs8"]))
    ll = jnp.asarray(0.0, dtype=jnp.float32)
    for js in jax_suffs:
        ll = ll + _marginal_loglik(om, bs8, fs8, js)
    numpyro.factor("joint_marginal_point_process", ll)


def marginal_numpyro_model_joint_gr(jax_suffs, z_effs, z_eff_comb=None, bounds=None):
    """Joint multi-patch GR NumPyro model summing log-likelihoods under a single (om, s8, b) prior."""
    gb = GR_BOUNDS if bounds is None else bounds
    om = numpyro.sample("om", dist.Uniform(*gb["om"]))
    s8 = numpyro.sample("s8", dist.Uniform(*gb["s8"]))
    b = numpyro.sample("b", dist.Uniform(*gb["b"]))
    z_c = float(np.mean(z_effs)) if z_eff_comb is None else float(z_eff_comb)
    dz_c = cosmo.growth_D(z_c, om)
    fz_c = cosmo.growth_f(z_c, om)
    numpyro.deterministic("bs8", b * s8 * dz_c)
    numpyro.deterministic("fs8", fz_c * s8 * dz_c)
    ll = jnp.asarray(0.0, dtype=jnp.float32)
    for js, ze in zip(jax_suffs, z_effs):
        dz = cosmo.growth_D(float(ze), om)
        fz = cosmo.growth_f(float(ze), om)
        ll = ll + _marginal_loglik(om, b * s8 * dz, fz * s8 * dz, js)
    numpyro.factor("joint_marginal_point_process", ll)


def _mcmc_diagnostics(mcmc, keys):
    grouped = mcmc.get_samples(group_by_chain=True)
    rhat, ess = {}, {}
    for k in keys:
        if k in grouped:
            arr = np.asarray(grouped[k], dtype=np.float64)
            if arr.shape[0] > 1:
                rhat[k] = float(gelman_rubin(arr))
            ess[k] = float(effective_sample_size(arr))
    return rhat, ess


def run_nuts(
    data,
    vi_res=None,
    warmup=300,
    samples=300,
    seed=0,
    max_tree_depth=7,
    num_chains=1,
    gr_fixed=False,
    z_eff=0.50,
    bounds=None,
    compute_mode=True,
    stein_correct=False,
):
    """Runs NUTS on the collapsed marginal likelihood with multi-chain diagnostics."""
    suff = vi_res["_suff"] if (vi_res is not None and "_suff" in vi_res) else (
        data if "_is_suff" in data else precompute_sufficient_operators(data)
    )
    js = suff["jax_suff"]
    model_fn = marginal_numpyro_model_gr if gr_fixed else marginal_numpyro_model
    keys, b_list = _resolve_bounds(gr_fixed=gr_fixed, bounds=bounds)
    b_dict = dict(zip(keys, b_list))
    init = None
    if vi_res is not None:
        if all(k in vi_res for k in keys):
            init = {
                k: jnp.asarray(
                    np.clip(vi_res[k]["mean"], b_dict[k][0] + 0.02 * (b_dict[k][1] - b_dict[k][0]),
                            b_dict[k][1] - 0.02 * (b_dict[k][1] - b_dict[k][0])),
                    dtype=jnp.float32,
                )
                for k in keys
            }

    kern = NUTS(
        model_fn,
        init_strategy=init_to_value(values=init) if init else numpyro.infer.init_to_median,
        max_tree_depth=max_tree_depth,
        target_accept_prob=0.85,
    )
    chain_method = "sequential" if num_chains > 1 else "parallel"
    mcmc = MCMC(
        kern,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=False,
    )
    if gr_fixed:
        mcmc.run(jax.random.PRNGKey(seed), js, z_eff=float(z_eff), bounds=b_dict, stein_correct=bool(stein_correct))
    else:
        mcmc.run(jax.random.PRNGKey(seed), js, bounds=b_dict, stein_correct=bool(stein_correct))

    s = mcmc.get_samples()
    extra = mcmc.get_extra_fields()
    out = {k: np.asarray(v) for k, v in s.items()}
    out["_diverging"] = int(np.sum(np.asarray(extra["diverging"]))) if "diverging" in extra else -1
    diag_keys = ("om", "s8", "b", "bs8", "fs8") if gr_fixed else ("om", "bs8", "fs8")
    rhat, ess = _mcmc_diagnostics(mcmc, diag_keys)
    out["_rhat"] = rhat
    out["_ess"] = ess
    out["_sampler"] = "nuts"

    om_mean = float(np.mean(out["om"]))
    bs8_mean = float(np.mean(out["bs8"]))
    fs8_mean = float(np.mean(out["fs8"]))
    if compute_mode:
        _, c1_mean = posterior_field_mode(om_mean, bs8_mean, fs8_mean, suff)
        out["c1_mean"] = np.asarray(c1_mean, dtype=np.float32)
    return out


def run_nuts_joint(
    suffs,
    warmup=300,
    samples=400,
    seed=0,
    max_tree_depth=7,
    num_chains=4,
    gr_fixed=False,
    z_effs=None,
    z_eff_comb=None,
    bounds=None,
):
    """Runs multi-chain NUTS on the joint summed log-likelihood across disjoint patches (single prior)."""
    jax_suffs = [s["jax_suff"] if "_is_suff" in s else precompute_sufficient_operators(s)["jax_suff"] for s in suffs]
    keys, b_list = _resolve_bounds(gr_fixed=gr_fixed, bounds=bounds)
    b_dict = dict(zip(keys, b_list))
    model_fn = marginal_numpyro_model_joint_gr if gr_fixed else marginal_numpyro_model_joint
    kern = NUTS(
        model_fn,
        init_strategy=numpyro.infer.init_to_median,
        max_tree_depth=max_tree_depth,
        target_accept_prob=0.85,
    )
    mcmc = MCMC(
        kern,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=num_chains,
        chain_method="sequential" if num_chains > 1 else "parallel",
        progress_bar=False,
    )
    if gr_fixed:
        ze_list = [0.50] * len(jax_suffs) if z_effs is None else [float(z) for z in z_effs]
        mcmc.run(jax.random.PRNGKey(seed), jax_suffs, ze_list, z_eff_comb=z_eff_comb, bounds=b_dict)
    else:
        mcmc.run(jax.random.PRNGKey(seed), jax_suffs, bounds=b_dict)

    s = mcmc.get_samples()
    extra = mcmc.get_extra_fields()
    out = {k: np.asarray(v) for k, v in s.items()}
    out["_diverging"] = int(np.sum(np.asarray(extra["diverging"]))) if "diverging" in extra else -1
    diag_keys = ("om", "s8", "b", "bs8", "fs8") if gr_fixed else ("om", "bs8", "fs8")
    rhat, ess = _mcmc_diagnostics(mcmc, diag_keys)
    out["_rhat"] = rhat
    out["_ess"] = ess
    out["_sampler"] = "nuts_joint"
    return out


# ----------------------------------------------------------------------
# Batched forward-only Independence Metropolis-Hastings (Student-t_4)
# ----------------------------------------------------------------------

@jax.jit
def _batch_ll_free(th_batch, js):
    return jax.vmap(lambda t: _marginal_loglik(t[0], t[1], t[2], js, stein_correct=False))(th_batch)


@jax.jit
def _batch_ll_free_stein(th_batch, js):
    return jax.vmap(lambda t: _marginal_loglik(t[0], t[1], t[2], js, stein_correct=True))(th_batch)


@jax.jit
def _batch_ll_gr(th_batch, js, z_eff):
    def _one(t):
        om, s8, b = t[0], t[1], t[2]
        dz = cosmo.growth_D(z_eff, om)
        fz = cosmo.growth_f(z_eff, om)
        return _marginal_loglik(om, b * s8 * dz, fz * s8 * dz, js, stein_correct=False)
    return jax.vmap(_one)(th_batch)


@jax.jit
def _batch_ll_gr_stein(th_batch, js, z_eff):
    def _one(t):
        om, s8, b = t[0], t[1], t[2]
        dz = cosmo.growth_D(z_eff, om)
        fz = cosmo.growth_f(z_eff, om)
        return _marginal_loglik(om, b * s8 * dz, fz * s8 * dz, js, stein_correct=True)
    return jax.vmap(_one)(th_batch)


def run_imh(
    data,
    vi_res=None,
    n_proposals=1400,
    burn_in=200,
    seed=0,
    batch_size=128,
    gr_fixed=False,
    z_eff=0.50,
    bounds=None,
    compute_mode=False,
    stein_correct=False,
):
    """Laplace-preconditioned Student-t_4 Independence Metropolis-Hastings over
    the 3D collapsed posterior, certified with PSIS-khat (Vehtari et al. 2024).
    """
    suff = vi_res["_suff"] if (vi_res is not None and "_suff" in vi_res) else (
        data if "_is_suff" in data else precompute_sufficient_operators(data)
    )
    vi = vi_res if vi_res is not None else run_vi(
        suff, compute_mode=False, gr_fixed=gr_fixed, z_eff=z_eff, bounds=bounds, stein_correct=stein_correct
    )
    js = suff["jax_suff"]
    keys, b_list = _resolve_bounds(gr_fixed=gr_fixed, bounds=bounds)
    lo = np.array([b[0] for b in b_list], dtype=np.float64)
    hi = np.array([b[1] for b in b_list], dtype=np.float64)
    log_vol_box = float(np.sum(np.log(hi - lo)))

    loc = np.clip(np.array([vi[k]["mean"] for k in keys], dtype=np.float64), lo + 1e-4, hi - 1e-4)
    cov = np.asarray(vi["cov"], dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    S = (1.4 ** 2) * cov + 1e-5 * np.eye(3)
    L_scale = np.linalg.cholesky(S)

    rng = np.random.default_rng(seed)
    df = 4.0
    d = 3.0
    c_mvt = float(
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - np.sum(np.log(np.diag(L_scale)))
    )

    collected = []
    n_have = 0
    while n_have < n_proposals:
        n_batch = max(256, int(1.5 * (n_proposals - n_have)))
        is_unif = rng.uniform(size=n_batch) < 0.10
        cand = np.empty((n_batch, 3), dtype=np.float64)
        n_u = int(np.sum(is_unif))
        if n_u > 0:
            cand[is_unif] = rng.uniform(lo, hi, size=(n_u, 3))
        n_t = n_batch - n_u
        if n_t > 0:
            u_chi = rng.chisquare(df, size=n_t) / df
            z_norm = rng.standard_normal((n_t, 3))
            cand[~is_unif] = loc[None, :] + (z_norm @ L_scale.T) / np.sqrt(u_chi)[:, None]
        inside = np.all((cand > lo[None, :]) & (cand < hi[None, :]), axis=1)
        valid = cand[inside]
        if len(valid) > 0:
            collected.append(valid)
            n_have += len(valid)
    props = np.concatenate(collected, axis=0)[:n_proposals]

    z_maha = solve_triangular(L_scale, (props - loc[None, :]).T, lower=True)
    maha = np.sum(z_maha ** 2, axis=0)
    log_mvt = c_mvt - 0.5 * (df + d) * np.log1p(maha / df)
    log_q = np.logaddexp(np.log(0.90) + log_mvt, np.log(0.10) - log_vol_box)

    lls = np.empty(n_proposals, dtype=np.float64)
    for s in range(0, n_proposals, batch_size):
        e = min(n_proposals, s + batch_size)
        chunk = props[s:e]
        pad_len = batch_size - len(chunk)
        if pad_len > 0:
            pad_arr = np.repeat(loc[None, :], pad_len, axis=0)
            chunk_in = np.vstack([chunk, pad_arr]).astype(np.float32)
        else:
            chunk_in = chunk.astype(np.float32)
        if gr_fixed:
            fn = _batch_ll_gr_stein if stein_correct else _batch_ll_gr
            ll_b = np.asarray(fn(jnp.asarray(chunk_in), js, float(z_eff)), dtype=np.float64)
        else:
            fn = _batch_ll_free_stein if stein_correct else _batch_ll_free
            ll_b = np.asarray(fn(jnp.asarray(chunk_in), js), dtype=np.float64)
        lls[s:e] = ll_b[: e - s]

    log_w = lls - log_q
    log_w = np.where(np.isfinite(log_w), log_w, -1e30)
    psis = diagnostics.psis_khat(log_w)
    w_norm = np.exp(log_w - np.max(log_w))
    p_is = w_norm / np.sum(w_norm)
    is_ess = float(1.0 / np.sum(p_is ** 2))

    cur_idx = int(rng.choice(n_proposals, p=p_is))
    cur_theta = props[cur_idx].copy()
    cur_lw = float(log_w[cur_idx])

    chain = np.empty((n_proposals, 3), dtype=np.float64)
    u_mh = np.log(rng.uniform(size=n_proposals))
    n_acc = 0
    for i in range(n_proposals):
        if u_mh[i] < (log_w[i] - cur_lw):
            cur_theta = props[i]
            cur_lw = float(log_w[i])
            n_acc += 1
        chain[i] = cur_theta

    kept = chain[burn_in:]
    out = {k: kept[:, idx] for idx, k in enumerate(keys)}
    out["_accept_rate"] = float(n_acc / n_proposals)
    out["_is_ess"] = is_ess
    out["_psis_khat"] = psis["khat"]
    out["_psis_ess"] = psis["ess_psis"]
    out["_sampler"] = "imh"

    if gr_fixed:
        om_a, s8_a, b_a = out["om"], out["s8"], out["b"]
        dz_a = np.asarray(cosmo.growth_D(z_eff, jnp.asarray(om_a)), dtype=np.float64)
        fz_a = np.asarray(cosmo.growth_f(z_eff, jnp.asarray(om_a)), dtype=np.float64)
        out["bs8"] = b_a * s8_a * dz_a
        out["fs8"] = fz_a * s8_a * dz_a

    if compute_mode:
        _, c1_mean = posterior_field_mode(
            float(np.mean(out["om"])), float(np.mean(out["bs8"])), float(np.mean(out["fs8"])), suff
        )
        out["c1_mean"] = np.asarray(c1_mean, dtype=np.float32)
    return out


def run_posterior(
    data,
    vi_res=None,
    sampler="auto",
    khat_thresh=0.7,
    min_is_ess=50.0,
    seed=0,
    gr_fixed=False,
    z_eff=0.50,
    bounds=None,
    stein_correct=False,
    n_proposals=1400,
    burn_in=200,
    nuts_warmup=250,
    nuts_samples=300,
    nuts_chains=2,
):
    """Certified posterior sampler: runs IMH with PSIS-khat check and falls back automatically
    to multi-chain NUTS whenever `sampler=='auto'` and k-hat > `khat_thresh` (or IS ESS < `min_is_ess`).
    """
    suff = vi_res["_suff"] if (vi_res is not None and "_suff" in vi_res) else (
        data if "_is_suff" in data else precompute_sufficient_operators(data)
    )
    vi = vi_res if vi_res is not None else run_vi(
        suff, compute_mode=False, gr_fixed=gr_fixed, z_eff=z_eff, bounds=bounds, stein_correct=stein_correct
    )
    if sampler == "nuts":
        return run_nuts(
            suff, vi_res=vi, warmup=nuts_warmup, samples=nuts_samples, num_chains=nuts_chains,
            seed=seed, gr_fixed=gr_fixed, z_eff=z_eff, bounds=bounds, compute_mode=False,
            stein_correct=stein_correct,
        )
    imh = run_imh(
        suff, vi_res=vi, n_proposals=n_proposals, burn_in=burn_in, seed=seed,
        gr_fixed=gr_fixed, z_eff=z_eff, bounds=bounds, compute_mode=False,
        stein_correct=stein_correct,
    )
    if sampler == "imh":
        return imh
    khat = imh.get("_psis_khat", float("inf"))
    if (not np.isfinite(khat)) or (khat > khat_thresh) or (imh.get("_is_ess", 0.0) < min_is_ess):
        nuts = run_nuts(
            suff, vi_res=vi, warmup=nuts_warmup, samples=nuts_samples, num_chains=nuts_chains,
            seed=seed + 100000, gr_fixed=gr_fixed, z_eff=z_eff, bounds=bounds, compute_mode=False,
            stein_correct=stein_correct,
        )
        nuts["_sampler"] = "nuts_fallback"
        nuts["_imh_khat"] = float(khat) if np.isfinite(khat) else None
        nuts["_imh_is_ess"] = float(imh.get("_is_ess", 0.0))
        return nuts
    return imh


# ----------------------------------------------------------------------
# Baseline B1: Window-convolved Yamamoto P_0(k) and P_2(k) multipoles
# ----------------------------------------------------------------------

def prepare_b1_operators(suff, n_bins=6, fid_theta=(0.315, 1.25, 0.475), cov_override=None):
    """Builds exact window-convolved bandpower theory operators and analytical 4-point
    Wick covariance (or uses `cov_override`) for Baseline B1 (P_0, P_2).
    """
    kmag = np.asarray(suff["kmag"], dtype=np.float64)
    vol = float(suff["volume"])
    M = len(kmag)
    k_min_fit = float(suff["k_min_fit"])
    k_fit = float(suff["k_fit"])
    edges = np.linspace(k_min_fit, k_fit, n_bins + 1)

    A0 = np.asarray(suff["C_DD"], dtype=np.float64)
    A1 = np.asarray(suff["C_DE"], dtype=np.float64)
    B0 = 1.5 * A1.T - 0.5 * A0
    B1 = 1.5 * np.asarray(suff["C_EE"], dtype=np.float64) - 0.5 * A1

    Cs_DD = np.asarray(suff.get("C_shot_DD", suff["tau_shot"] * A0), dtype=np.float64)
    Cs_DE = np.asarray(suff.get("C_shot_DE", suff["tau_shot"] * A1), dtype=np.float64)
    Cs_EE = np.asarray(suff.get("C_shot_EE", suff["tau_shot"] * np.asarray(suff["C_EE"], dtype=np.float64)), dtype=np.float64)
    Cs_D2 = 1.5 * Cs_DE - 0.5 * Cs_DD
    Cs_22 = 2.25 * Cs_EE - 0.75 * (Cs_DE + Cs_DE.T) + 0.25 * Cs_DD

    diag_DD = np.diag(Cs_DD)
    diag_D2 = np.diag(Cs_D2)
    shot0 = diag_DD[:M] + diag_DD[M:]
    shot2 = 5.0 * (diag_D2[:M] + diag_D2[M:])

    bin_idx_list = []
    k_b = []
    for bi in range(n_bins):
        m = np.where((kmag >= edges[bi]) & (kmag < edges[bi + 1]))[0]
        if len(m) < 3:
            continue
        bin_idx_list.append(m)
        k_b.append(float(np.mean(kmag[m])))
    nb = len(bin_idx_list)

    W0_bb = np.zeros((nb, M), dtype=np.float64)
    W0_bf = np.zeros((nb, M), dtype=np.float64)
    W0_ff = np.zeros((nb, M), dtype=np.float64)
    W2_bb = np.zeros((nb, M), dtype=np.float64)
    W2_bf = np.zeros((nb, M), dtype=np.float64)
    W2_ff = np.zeros((nb, M), dtype=np.float64)

    for b, idx_m in enumerate(bin_idx_list):
        r_idx = np.concatenate([idx_m, idx_m + M])
        nm = float(len(idx_m))
        a0r, a1r = A0[r_idx, :], A1[r_idx, :]
        b0r, b1r = B0[r_idx, :], B1[r_idx, :]
        # Combine cos (m) and sin (M+m) columns since both share a_1(k_m)^2
        W0_bb[b] = (np.sum(a0r[:, :M] ** 2, axis=0) + np.sum(a0r[:, M:] ** 2, axis=0)) / nm
        W0_bf[b] = 2.0 * (np.sum(a0r[:, :M] * a1r[:, :M], axis=0) + np.sum(a0r[:, M:] * a1r[:, M:], axis=0)) / nm
        W0_ff[b] = (np.sum(a1r[:, :M] ** 2, axis=0) + np.sum(a1r[:, M:] ** 2, axis=0)) / nm

        W2_bb[b] = 5.0 * (np.sum(a0r[:, :M] * b0r[:, :M], axis=0) + np.sum(a0r[:, M:] * b0r[:, M:], axis=0)) / nm
        W2_bf[b] = 5.0 * (
            np.sum(a0r[:, :M] * b1r[:, :M] + a1r[:, :M] * b0r[:, :M], axis=0)
            + np.sum(a0r[:, M:] * b1r[:, M:] + a1r[:, M:] * b0r[:, M:], axis=0)
        ) / nm
        W2_ff[b] = 5.0 * (np.sum(a1r[:, :M] * b1r[:, :M], axis=0) + np.sum(a1r[:, M:] * b1r[:, M:], axis=0)) / nm

    if cov_override is not None:
        cov_b1 = np.asarray(cov_override, dtype=np.float64)
    else:
        # Exact Gaussian 4-point Wick covariance of [p0_bar, p2_bar] evaluated at fid_theta
        om_f, bs8_f, fs8_f = fid_theta
        a1_f = np.asarray(unit_coeff_amplitude(jnp.asarray(kmag), float(om_f), vol, 0.0), dtype=np.float64)
        a12_f = np.concatenate([a1_f ** 2, a1_f ** 2])
        all_m = np.concatenate(bin_idx_list)
        sub = np.concatenate([all_m, all_m + M])
        ns = len(sub)

        M0_sub = bs8_f * A0[sub, :] + fs8_f * A1[sub, :]
        M2_sub = bs8_f * B0[sub, :] + fs8_f * B1[sub, :]
        S00 = Cs_DD[np.ix_(sub, sub)] + (M0_sub * a12_f[None, :]) @ M0_sub.T
        S02 = Cs_D2[np.ix_(sub, sub)] + (M0_sub * a12_f[None, :]) @ M2_sub.T
        S22 = Cs_22[np.ix_(sub, sub)] + (M2_sub * a12_f[None, :]) @ M2_sub.T
        S = np.block([[S00, S02], [S02.T, S22]])

        # Precompute S @ Q_alpha for each of the 2 * nb quadratic estimators
        pos_map = np.empty(2 * M, dtype=int)
        pos_map[sub] = np.arange(ns)
        SQ = []
        for b, idx_m in enumerate(bin_idx_list):
            p = np.concatenate([pos_map[idx_m], pos_map[idx_m + M]])
            w = 1.0 / float(len(idx_m))
            mat = np.zeros((2 * ns, 2 * ns), dtype=np.float64)
            # Q_0 has w on f0-f0 diagonal
            SQ_0 = np.zeros_like(S)
            SQ_0[:, p] = w * S[:, p]
            SQ.append(SQ_0)
        for b, idx_m in enumerate(bin_idx_list):
            p = np.concatenate([pos_map[idx_m], pos_map[idx_m + M]])
            w = 2.5 / float(len(idx_m))
            # Q_2 couples f0 (p) and f2 (ns + p) symmetrically, total coeff 5 / n_m
            SQ_2 = np.zeros_like(S)
            SQ_2[:, p] = w * S[:, ns + p]
            SQ_2[:, ns + p] = w * S[:, p]
            SQ.append(SQ_2)

        cov_b1 = np.empty((2 * nb, 2 * nb), dtype=np.float64)
        for i in range(2 * nb):
            for j in range(i, 2 * nb):
                val = 2.0 * float(np.sum(SQ[i] * SQ[j].T))
                cov_b1[i, j] = cov_b1[j, i] = val

    cov_b1 = 0.5 * (cov_b1 + cov_b1.T)
    L_cov = np.linalg.cholesky(cov_b1 + 1e-10 * np.eye(2 * nb))

    # Build Chebyshev-16 stacks for W_bb, W_bf, W_ff of shape (N_CHEB, 2*nb)
    W_bb = np.vstack([W0_bb, W2_bb])
    W_bf = np.vstack([W0_bf, W2_bf])
    W_ff = np.vstack([W0_ff, W2_ff])

    km_j = jnp.asarray(kmag, dtype=jnp.float32)
    m_bb_n, m_bf_n, m_ff_n = [], [], []
    for om_val in _CHEB_OM_NODES:
        a1 = np.asarray(unit_coeff_amplitude(km_j, float(om_val), vol, 0.0), dtype=np.float64)
        a12 = a1 ** 2
        m_bb_n.append(W_bb @ a12)
        m_bf_n.append(W_bf @ a12)
        m_ff_n.append(W_ff @ a12)

    c_bb = np.polynomial.chebyshev.chebfit(_CHEB_U, np.stack(m_bb_n), N_CHEB - 1)
    c_bf = np.polynomial.chebyshev.chebfit(_CHEB_U, np.stack(m_bf_n), N_CHEB - 1)
    c_ff = np.polynomial.chebyshev.chebfit(_CHEB_U, np.stack(m_ff_n), N_CHEB - 1)

    return {
        "k_b": np.asarray(k_b, dtype=np.float64),
        "bin_idx_list": bin_idx_list,
        "shot0": shot0,
        "shot2": shot2,
        "cov": cov_b1,
        "L_cov": L_cov,
        "L_cov_j": jnp.asarray(L_cov, dtype=jnp.float32),
        "c_bb": jnp.asarray(c_bb, dtype=jnp.float32),
        "c_bf": jnp.asarray(c_bf, dtype=jnp.float32),
        "c_ff": jnp.asarray(c_ff, dtype=jnp.float32),
        "W_bb": W_bb,
        "W_bf": W_bf,
        "W_ff": W_ff,
        "kmag": kmag,
        "volume": vol,
    }


def extract_b1_data_vector(suff, b1_ops):
    """Extracts the shot-noise-subtracted binned (P0, P2) vector from `suff`."""
    M = len(suff["kmag"])
    d_net = np.asarray(suff["d_net"], dtype=np.float64)
    e_net = np.asarray(suff["e_net"], dtype=np.float64)
    f0_c, f0_s = d_net[:M], d_net[M:]
    f2_c = 1.5 * e_net[:M] - 0.5 * d_net[:M]
    f2_s = 1.5 * e_net[M:] - 0.5 * d_net[M:]
    p0_raw = f0_c ** 2 + f0_s ** 2 - b1_ops["shot0"]
    p2_raw = 5.0 * (f0_c * f2_c + f0_s * f2_s) - b1_ops["shot2"]
    p0_b = np.array([float(np.mean(p0_raw[m])) for m in b1_ops["bin_idx_list"]], dtype=np.float64)
    p2_b = np.array([float(np.mean(p2_raw[m])) for m in b1_ops["bin_idx_list"]], dtype=np.float64)
    return np.concatenate([p0_b, p2_b])


def _b1_loglik_cheb(om, bs8, fs8, y_obs_j, b1_j):
    w = _cheb_weights(om)
    mu = (
        (bs8 ** 2) * (w @ b1_j["c_bb"])
        + (bs8 * fs8) * (w @ b1_j["c_bf"])
        + (fs8 ** 2) * (w @ b1_j["c_ff"])
    )
    res = jax.scipy.linalg.solve_triangular(b1_j["L_cov"], y_obs_j - mu, lower=True)
    return -0.5 * jnp.sum(res ** 2)


def _neg_b1_free(th_vec, y_obs_j, b1_j):
    return -_b1_loglik_cheb(th_vec[0], th_vec[1], th_vec[2], y_obs_j, b1_j)


_B1_VG = jax.jit(jax.value_and_grad(_neg_b1_free))
_B1_HESS = jax.jit(jax.hessian(_neg_b1_free))


def run_b1_multipoles(data_or_suff, init_theta=(0.30, 1.35, 0.45), n_bins=6, b1_ops=None, return_ops=False):
    """Baseline B1 Laplace MAP fit using exact window-convolved (P0, P2) bandpowers."""
    suff = data_or_suff if "_is_suff" in data_or_suff else precompute_sufficient_operators(data_or_suff)
    if b1_ops is None:
        b1_ops = prepare_b1_operators(suff, n_bins=n_bins)
    y_obs = extract_b1_data_vector(suff, b1_ops)
    y_obs_j = jnp.asarray(y_obs, dtype=jnp.float32)
    b1_j = {"L_cov": b1_ops["L_cov_j"], "c_bb": b1_ops["c_bb"], "c_bf": b1_ops["c_bf"], "c_ff": b1_ops["c_ff"]}

    def fun(x):
        v, g = _B1_VG(jnp.asarray(x, dtype=jnp.float32), y_obs_j, b1_j)
        return float(v), np.asarray(g, dtype=np.float64)

    bounds = [BOUNDS["om"], BOUNDS["bs8"], BOUNDS["fs8"]]
    res = minimize(fun, np.array(init_theta, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds)
    th_hat = res.x
    H = np.asarray(_B1_HESS(jnp.asarray(th_hat, dtype=jnp.float32), y_obs_j, b1_j), dtype=np.float64)
    H = 0.5 * (H + H.T)
    ew, ev = np.linalg.eigh(H)
    cov_th = ev @ np.diag(1.0 / np.maximum(ew, 1.0)) @ ev.T
    std_th = np.sqrt(np.diag(cov_th))
    out = {
        "om": {"mean": float(th_hat[0]), "std": float(std_th[0])},
        "bs8": {"mean": float(th_hat[1]), "std": float(std_th[1])},
        "fs8": {"mean": float(th_hat[2]), "std": float(std_th[2])},
        "_y_obs": y_obs.tolist(),
    }
    if return_ops:
        out["_b1_ops"] = b1_ops
    return out


def _b1_numpyro_model(y_obs_j, b1_j):
    om = numpyro.sample("om", dist.Uniform(*BOUNDS["om"]))
    bs8 = numpyro.sample("bs8", dist.Uniform(*BOUNDS["bs8"]))
    fs8 = numpyro.sample("fs8", dist.Uniform(*BOUNDS["fs8"]))
    numpyro.factor("b1_gauss", _b1_loglik_cheb(om, bs8, fs8, y_obs_j, b1_j))


def _b1_numpyro_model_gr(y_obs_j, b1_j, z_eff=0.50):
    om = numpyro.sample("om", dist.Uniform(*GR_BOUNDS["om"]))
    s8 = numpyro.sample("s8", dist.Uniform(*GR_BOUNDS["s8"]))
    b = numpyro.sample("b", dist.Uniform(*GR_BOUNDS["b"]))
    dz = cosmo.growth_D(z_eff, om)
    fz = cosmo.growth_f(z_eff, om)
    bs8 = numpyro.deterministic("bs8", b * s8 * dz)
    fs8 = numpyro.deterministic("fs8", fz * s8 * dz)
    numpyro.factor("b1_gauss", _b1_loglik_cheb(om, bs8, fs8, y_obs_j, b1_j))


def run_b1_nuts(
    data_or_suff,
    n_bins=6,
    b1_ops=None,
    warmup=300,
    samples=400,
    seed=0,
    num_chains=1,
    gr_fixed=False,
    z_eff=0.50,
):
    """Runs NUTS on the exact window-convolved B1 multipole likelihood (same priors as U-rad)."""
    suff = data_or_suff if "_is_suff" in data_or_suff else precompute_sufficient_operators(data_or_suff)
    if b1_ops is None:
        b1_ops = prepare_b1_operators(suff, n_bins=n_bins)
    y_obs = extract_b1_data_vector(suff, b1_ops)
    y_obs_j = jnp.asarray(y_obs, dtype=jnp.float32)
    b1_j = {"L_cov": b1_ops["L_cov_j"], "c_bb": b1_ops["c_bb"], "c_bf": b1_ops["c_bf"], "c_ff": b1_ops["c_ff"]}

    model_fn = _b1_numpyro_model_gr if gr_fixed else _b1_numpyro_model
    kern = NUTS(model_fn, max_tree_depth=7, target_accept_prob=0.85)
    mcmc = MCMC(
        kern,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=num_chains,
        chain_method="sequential" if num_chains > 1 else "parallel",
        progress_bar=False,
    )
    if gr_fixed:
        mcmc.run(jax.random.PRNGKey(seed), y_obs_j, b1_j, z_eff=float(z_eff))
    else:
        mcmc.run(jax.random.PRNGKey(seed), y_obs_j, b1_j)

    s = mcmc.get_samples()
    extra = mcmc.get_extra_fields()
    out = {k: np.asarray(v) for k, v in s.items()}
    out["_diverging"] = int(np.sum(np.asarray(extra["diverging"]))) if "diverging" in extra else -1
    keys = ("om", "s8", "b", "bs8", "fs8") if gr_fixed else ("om", "bs8", "fs8")
    rhat, ess = _mcmc_diagnostics(mcmc, keys)
    out["_rhat"] = rhat
    out["_ess"] = ess
    return out


@jax.jit
def _batch_b1_free(th_batch, y_obs_j, b1_j):
    return jax.vmap(lambda t: _b1_loglik_cheb(t[0], t[1], t[2], y_obs_j, b1_j))(th_batch)


def run_b1_imh(
    data_or_suff,
    n_bins=6,
    b1_ops=None,
    n_proposals=1400,
    burn_in=200,
    seed=0,
    batch_size=128,
):
    """Laplace-preconditioned Student-t_4 IMH for B1 multipoles, certified with PSIS-khat."""
    suff = data_or_suff if "_is_suff" in data_or_suff else precompute_sufficient_operators(data_or_suff)
    if b1_ops is None:
        b1_ops = prepare_b1_operators(suff, n_bins=n_bins)
    y_obs = extract_b1_data_vector(suff, b1_ops)
    y_obs_j = jnp.asarray(y_obs, dtype=jnp.float32)
    b1_j = {"L_cov": b1_ops["L_cov_j"], "c_bb": b1_ops["c_bb"], "c_bf": b1_ops["c_bf"], "c_ff": b1_ops["c_ff"]}

    def fun(x):
        v, g = _B1_VG(jnp.asarray(x, dtype=jnp.float32), y_obs_j, b1_j)
        return float(v), np.asarray(g, dtype=np.float64)

    bounds_list = [BOUNDS["om"], BOUNDS["bs8"], BOUNDS["fs8"]]
    res = minimize(fun, np.array([0.30, 1.35, 0.45], dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds_list)
    th_hat = res.x
    H = np.asarray(_B1_HESS(jnp.asarray(th_hat, dtype=jnp.float32), y_obs_j, b1_j), dtype=np.float64)
    H = 0.5 * (H + H.T)
    ew, ev = np.linalg.eigh(H)
    cov = ev @ np.diag(1.0 / np.maximum(ew, 1.0)) @ ev.T

    lo = np.array([b[0] for b in bounds_list], dtype=np.float64)
    hi = np.array([b[1] for b in bounds_list], dtype=np.float64)
    log_vol_box = float(np.sum(np.log(hi - lo)))
    loc = np.clip(th_hat, lo + 1e-4, hi - 1e-4)
    S = (1.4 ** 2) * cov + 1e-5 * np.eye(3)
    L_scale = np.linalg.cholesky(S)

    rng = np.random.default_rng(seed)
    df, d = 4.0, 3.0
    c_mvt = float(
        gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * np.log(df * np.pi)
        - np.sum(np.log(np.diag(L_scale)))
    )

    collected, n_have = [], 0
    while n_have < n_proposals:
        n_batch = max(256, int(1.5 * (n_proposals - n_have)))
        is_unif = rng.uniform(size=n_batch) < 0.10
        cand = np.empty((n_batch, 3), dtype=np.float64)
        n_u = int(np.sum(is_unif))
        if n_u > 0:
            cand[is_unif] = rng.uniform(lo, hi, size=(n_u, 3))
        n_t = n_batch - n_u
        if n_t > 0:
            u_chi = rng.chisquare(df, size=n_t) / df
            cand[~is_unif] = loc[None, :] + (rng.standard_normal((n_t, 3)) @ L_scale.T) / np.sqrt(u_chi)[:, None]
        inside = np.all((cand > lo[None, :]) & (cand < hi[None, :]), axis=1)
        valid = cand[inside]
        if len(valid) > 0:
            collected.append(valid)
            n_have += len(valid)
    props = np.concatenate(collected, axis=0)[:n_proposals]

    z_maha = solve_triangular(L_scale, (props - loc[None, :]).T, lower=True)
    log_mvt = c_mvt - 0.5 * (df + d) * np.log1p(np.sum(z_maha ** 2, axis=0) / df)
    log_q = np.logaddexp(np.log(0.90) + log_mvt, np.log(0.10) - log_vol_box)

    lls = np.empty(n_proposals, dtype=np.float64)
    for s in range(0, n_proposals, batch_size):
        e = min(n_proposals, s + batch_size)
        chunk = props[s:e]
        pad_len = batch_size - len(chunk)
        chunk_in = np.vstack([chunk, np.repeat(loc[None, :], pad_len, axis=0)]).astype(np.float32) if pad_len > 0 else chunk.astype(np.float32)
        lls[s:e] = np.asarray(_batch_b1_free(jnp.asarray(chunk_in), y_obs_j, b1_j), dtype=np.float64)[: e - s]

    log_w = np.where(np.isfinite(lls - log_q), lls - log_q, -1e30)
    psis = diagnostics.psis_khat(log_w)
    w_norm = np.exp(log_w - np.max(log_w))
    p_is = w_norm / np.sum(w_norm)
    is_ess = float(1.0 / np.sum(p_is ** 2))

    cur_idx = int(rng.choice(n_proposals, p=p_is))
    cur_theta, cur_lw = props[cur_idx].copy(), float(log_w[cur_idx])
    chain = np.empty((n_proposals, 3), dtype=np.float64)
    u_mh = np.log(rng.uniform(size=n_proposals))
    n_acc = 0
    for i in range(n_proposals):
        if u_mh[i] < (log_w[i] - cur_lw):
            cur_theta, cur_lw = props[i], float(log_w[i])
            n_acc += 1
        chain[i] = cur_theta

    kept = chain[burn_in:]
    return {
        "om": kept[:, 0],
        "bs8": kept[:, 1],
        "fs8": kept[:, 2],
        "_accept_rate": float(n_acc / n_proposals),
        "_is_ess": is_ess,
        "_psis_khat": psis["khat"],
        "_psis_ess": psis["ess_psis"],
        "_sampler": "imh",
    }


def run_b1_posterior(
    data_or_suff,
    n_bins=6,
    b1_ops=None,
    sampler="auto",
    khat_thresh=0.7,
    min_is_ess=50.0,
    seed=0,
    n_proposals=1400,
    burn_in=200,
    nuts_warmup=250,
    nuts_samples=300,
):
    """Certified B1 posterior sampler: runs B1 IMH with PSIS-khat check and falls back to NUTS."""
    if sampler == "nuts":
        out = run_b1_nuts(data_or_suff, n_bins=n_bins, b1_ops=b1_ops, warmup=nuts_warmup, samples=nuts_samples, seed=seed)
        out["_sampler"] = "nuts"
        return out
    imh = run_b1_imh(data_or_suff, n_bins=n_bins, b1_ops=b1_ops, n_proposals=n_proposals, burn_in=burn_in, seed=seed)
    if sampler == "imh":
        return imh
    khat = imh.get("_psis_khat", float("inf"))
    if (not np.isfinite(khat)) or (khat > khat_thresh) or (imh.get("_is_ess", 0.0) < min_is_ess):
        nuts = run_b1_nuts(data_or_suff, n_bins=n_bins, b1_ops=b1_ops, warmup=nuts_warmup, samples=nuts_samples, seed=seed + 100000)
        nuts["_sampler"] = "nuts_fallback"
        nuts["_imh_khat"] = float(khat) if np.isfinite(khat) else None
        nuts["_imh_is_ess"] = float(imh.get("_is_ess", 0.0))
        return nuts
    return imh


def _b1_numpyro_model_joint(y_obs_list, b1_j_list):
    om = numpyro.sample("om", dist.Uniform(*BOUNDS["om"]))
    bs8 = numpyro.sample("bs8", dist.Uniform(*BOUNDS["bs8"]))
    fs8 = numpyro.sample("fs8", dist.Uniform(*BOUNDS["fs8"]))
    ll = jnp.asarray(0.0, dtype=jnp.float32)
    for y_obs_j, b1_j in zip(y_obs_list, b1_j_list):
        ll = ll + _b1_loglik_cheb(om, bs8, fs8, y_obs_j, b1_j)
    numpyro.factor("joint_b1_gauss", ll)


def _b1_numpyro_model_joint_gr(y_obs_list, b1_j_list, z_effs, z_eff_comb=None):
    om = numpyro.sample("om", dist.Uniform(*GR_BOUNDS["om"]))
    s8 = numpyro.sample("s8", dist.Uniform(*GR_BOUNDS["s8"]))
    b = numpyro.sample("b", dist.Uniform(*GR_BOUNDS["b"]))
    z_c = float(np.mean(z_effs)) if z_eff_comb is None else float(z_eff_comb)
    dz_c = cosmo.growth_D(z_c, om)
    fz_c = cosmo.growth_f(z_c, om)
    numpyro.deterministic("bs8", b * s8 * dz_c)
    numpyro.deterministic("fs8", fz_c * s8 * dz_c)
    ll = jnp.asarray(0.0, dtype=jnp.float32)
    for y_obs_j, b1_j, ze in zip(y_obs_list, b1_j_list, z_effs):
        dz = cosmo.growth_D(float(ze), om)
        fz = cosmo.growth_f(float(ze), om)
        ll = ll + _b1_loglik_cheb(om, b * s8 * dz, fz * s8 * dz, y_obs_j, b1_j)
    numpyro.factor("joint_b1_gauss", ll)


def run_b1_nuts_joint(
    suffs,
    b1_ops_list=None,
    n_bins=6,
    warmup=300,
    samples=400,
    seed=0,
    num_chains=4,
    gr_fixed=False,
    z_effs=None,
    z_eff_comb=None,
):
    """Runs multi-chain NUTS on the joint summed B1 multipole log-likelihood across patches."""
    s_list = [s if "_is_suff" in s else precompute_sufficient_operators(s) for s in suffs]
    if b1_ops_list is None:
        b1_ops_list = [prepare_b1_operators(s, n_bins=n_bins) for s in s_list]
    y_obs_list = [jnp.asarray(extract_b1_data_vector(s, ops), dtype=jnp.float32) for s, ops in zip(s_list, b1_ops_list)]
    b1_j_list = [
        {"L_cov": ops["L_cov_j"], "c_bb": ops["c_bb"], "c_bf": ops["c_bf"], "c_ff": ops["c_ff"]}
        for ops in b1_ops_list
    ]
    model_fn = _b1_numpyro_model_joint_gr if gr_fixed else _b1_numpyro_model_joint
    kern = NUTS(model_fn, max_tree_depth=7, target_accept_prob=0.85)
    mcmc = MCMC(
        kern,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=num_chains,
        chain_method="sequential" if num_chains > 1 else "parallel",
        progress_bar=False,
    )
    if gr_fixed:
        ze_list = [0.50] * len(s_list) if z_effs is None else [float(z) for z in z_effs]
        mcmc.run(jax.random.PRNGKey(seed), y_obs_list, b1_j_list, ze_list, z_eff_comb=z_eff_comb)
    else:
        mcmc.run(jax.random.PRNGKey(seed), y_obs_list, b1_j_list)

    s = mcmc.get_samples()
    extra = mcmc.get_extra_fields()
    out = {k: np.asarray(v) for k, v in s.items()}
    out["_diverging"] = int(np.sum(np.asarray(extra["diverging"]))) if "diverging" in extra else -1
    keys = ("om", "s8", "b", "bs8", "fs8") if gr_fixed else ("om", "bs8", "fs8")
    rhat, ess = _mcmc_diagnostics(mcmc, keys)
    out["_rhat"] = rhat
    out["_ess"] = ess
    out["_sampler"] = "b1_nuts_joint"
    return out


# ----------------------------------------------------------------------
# Baseline B3: Standard FFT Zel'dovich reconstruction
# ----------------------------------------------------------------------

def run_b3_zeldovich(gal, ran, ev, rhat_ev, N, L, R_s, b1s8_fid, fs8_fid, k_max, k_min=0.020):
    """Baseline B3: Standard FFT Zel'dovich reconstruction (Eisenstein et al. 2007; Padmanabhan et al. 2012)
    on an N^3 Cartesian grid with cloud-in-cell assignment and plane-parallel RSD removal.
    Returns (delta_rec_ev, psi_rec_ev, u_rec_ev) evaluated at `ev`.
    """
    from scipy.ndimage import map_coordinates

    def _cic_counts(pos):
        g = np.mod(pos, L) / (L / N)
        i0 = np.floor(g).astype(np.int64)
        f = g - i0
        rho = np.zeros(N ** 3, dtype=np.float64)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (
                        (f[:, 0] if dx else 1 - f[:, 0])
                        * (f[:, 1] if dy else 1 - f[:, 1])
                        * (f[:, 2] if dz else 1 - f[:, 2])
                    )
                    idx = np.ravel_multi_index(
                        ((i0[:, 0] + dx) % N, (i0[:, 1] + dy) % N, (i0[:, 2] + dz) % N),
                        (N, N, N),
                    )
                    rho += np.bincount(idx, weights=w, minlength=N ** 3)
        return rho.reshape(N, N, N).astype(np.float32)

    cg_grid = _cic_counts(gal)
    cr_grid = _cic_counts(ran)
    alpha_r = len(gal) / len(ran)

    k1 = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)
    kz = 2.0 * np.pi * np.fft.rfftfreq(N, d=L / N)
    kx, ky, kz_g = np.meshgrid(k1, k1, kz, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz_g ** 2
    k = np.sqrt(k2)
    k2_safe = np.where(k2 > 0, k2, 1.0)
    sm = np.exp(-0.5 * k2 * (R_s ** 2))

    ax = (0, 1, 2)
    cg_sm = np.fft.irfftn(np.fft.rfftn(cg_grid, axes=ax) * sm, s=(N, N, N), axes=ax)
    cr_sm = np.fft.irfftn(np.fft.rfftn(cr_grid, axes=ax) * sm, s=(N, N, N), axes=ax)
    mask_pos = cr_sm > 0.05 * cr_sm.max()
    delta_g = np.zeros_like(cg_sm)
    delta_g[mask_pos] = (cg_sm[mask_pos] - alpha_r * cr_sm[mask_pos]) / (alpha_r * cr_sm[mask_pos])

    mu_pp2 = (kz_g ** 2) / k2_safe
    beta_fid = fs8_fid / b1s8_fid
    filt = (k >= k_min) * (k < k_max)
    dk_rec = np.fft.rfftn(delta_g, axes=ax) * filt / (b1s8_fid * (1.0 + beta_fid * mu_pp2))
    dk_rec[0, 0, 0] = 0.0

    coords = (np.mod(ev, L) / (L / N)).T
    grid_d = np.fft.irfftn(dk_rec, s=(N, N, N), axes=ax)
    delta_ev = map_coordinates(grid_d, coords, order=1, mode="grid-wrap").astype(np.float32)

    phi_k = -dk_rec / k2_safe
    phi_k[0, 0, 0] = 0.0
    ks = (kx, ky, kz_g)
    psi_ev = np.empty((len(ev), 3), dtype=np.float32)
    for a in range(3):
        grid_a = np.fft.irfftn(-1j * ks[a] * phi_k, s=(N, N, N), axes=ax)
        psi_ev[:, a] = map_coordinates(grid_a, coords, order=1, mode="grid-wrap")
    u_ev = np.sum(psi_ev * rhat_ev.astype(np.float32), axis=1)
    return delta_ev, psi_ev, u_ev


def sample_lgcp_catalog(
    cand, D, E, c1, bs8, fs8, sig2, rng, n_target=None, emb=None, kvec=None, kmag=None, rhat=None, a_over_r=None,
    link="exp", normalize_mean=False,
):
    """Draws an inhomogeneous Poisson catalog of expected size ~n_target from the model
    (no probability clipping; uses Poisson multiplicity if p_acc > 1).
    """
    from . import mocks
    if n_target is None:
        n_target = len(cand) / 10.0
    if D is not None and E is not None:
        delta = bs8 * (D @ c1) + fs8 * (E @ c1)
    else:
        delta = basis.eval_kaiser_field(cand, emb, kvec, kmag, rhat, a_over_r, c1, bs8, fs8)
    return mocks.sample_cox_catalog(cand, delta, sig2, rng, n_target=n_target, link=link, normalize_mean=normalize_mean)
