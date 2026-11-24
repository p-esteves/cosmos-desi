"""Unbinned field-level RSD inference via Rao-Blackwellized Slepian marginal likelihood and HMC/NUTS.

Model (Sec. II-III of paper_recon/main.tex):
    delta_g^s(s) = bs8 * (D c_1) + fs8 * (E c_1),   c_1 = a_1(om) * xi,  xi ~ N(0, I_{2M})
    a_1(k; om)   = sqrt(2 P_{L, s8=1}(k; om) / V_e)

Given the unbinned galaxy positions {s_i}_{i=1}^{N_g} and random catalog {s_j^r}_{j=1}^{N_r}
(with ratio alpha_ran = N_g^w / N_r^w and shot-noise factor tau_shot = 1 + alpha_ran),
the unbinned Kaiser sufficient statistics are:
    d_net = D_g^T w_g - alpha_ran D_r^T w_r,    e_net = E_g^T w_g - alpha_ran E_r^T w_r,
and the 2M x 2M window-coupled random covariance matrices are C_DD, C_DE, C_EE, accumulated
in chunks of 4096 points without ever allocating (N, 2M) matrices in memory.

Projecting the Kaiser-weighted summary q_net = d_net + beta_fid * e_net onto mu^2-stratified
Slepian modes W_S in R^{2M x K} on the interior spectral shell k in [k_{min,fit}, k_{fit}]
and whitening by the exact random shot-noise Cholesky factor L_Q yields a theta-independent
data vector z in R^K with exact marginal distribution:
    z | theta ~ N(0,  I_K + B(theta) B(theta)^T),
    B(theta)  = (bs8 * F_D + fs8 * F_E) diag(a_1(om)) in R^{K x 2M}.

Conditioned on the inferred parameters theta_hat = (om, bs8, fs8), the posterior mean of all
2M Fourier coefficients c_1 is obtained analytically by the full-basis Wiener filter:
    hat{xi}(theta) = (1 / tau_shot) Lambda(theta)^{-1} g(theta),
    Lambda(theta)  = I_{2M} + (1 / tau_shot) diag(a_1) H(theta) diag(a_1).
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value

from . import basis, cosmo

BOUNDS = {"om": (0.10, 0.60), "bs8": (0.30, 3.00), "fs8": (0.05, 1.40)}


def unit_coeff_amplitude(kmag, om, volume, R_s=0.0):
    """Prior std of each cosine/sine mode at sigma_8(z) = 1: sqrt(2 P_{L,1}(k; om) / V_e) * W(k)."""
    pk1 = cosmo.plin(kmag, om, 1.0)
    if R_s > 0.0:
        return jnp.sqrt(2.0 * pk1 / volume) * jnp.exp(-0.5 * kmag ** 2 * R_s ** 2)
    return jnp.sqrt(2.0 * pk1 / volume)


def coeff_amplitude(kmag, om, s8, z, volume, R_s=0.0):
    """Prior std of each mode at (om, s8, z)."""
    return s8 * cosmo.growth_D(z, om) * unit_coeff_amplitude(kmag, om, volume, R_s)


def point_variance(w_mode, bs8, fs8, T2, T4, ar2, K2, K4, kmag):
    """Exact O(N + M) evaluation of sum_{n=1}^M w_n [(bs8 + fs8 mu_n^2)^2 + (fs8 (alpha/r) mu_n / k_n)^2]."""
    w0 = jnp.sum(w_mode)
    v2 = T2 @ (K2.T @ w_mode)
    v4 = T4 @ (K4.T @ w_mode)
    vk = T2 @ (K2.T @ (w_mode / (kmag ** 2)))
    return (bs8 ** 2) * w0 + 2.0 * bs8 * fs8 * v2 + (fs8 ** 2) * (v4 + ar2 * vk)


def precompute_sufficient_operators(data, beta_fid=0.35):
    """Builds the whitened Slepian operators (z_vec, F_D, F_E) and full-basis window matrices
    (C_DD, C_DE_sym, C_EE) from either pre-accumulated chunk moments or raw design matrices.
    """
    kmag = np.asarray(data["kmag"], dtype=np.float32)
    M = len(kmag)
    ng_w = float(data["ng_w"]) if "ng_w" in data else float(np.sum(data["wg"]))
    nr_w = float(data["nr_w"]) if "nr_w" in data else float(np.sum(data["wr"]))
    alpha_ran = ng_w / nr_w
    tau_shot = float(1.0 + alpha_ran)
    ar_f = np.float32(alpha_ran)

    if "d_g" in data and "M_DD" in data:
        d_g = np.asarray(data["d_g"], dtype=np.float32)
        e_g = np.asarray(data["e_g"], dtype=np.float32)
        d_r = np.asarray(data["d_r"], dtype=np.float32)
        e_r = np.asarray(data["e_r"], dtype=np.float32)
        d_net = d_g - ar_f * d_r
        e_net = e_g - ar_f * e_r
        inv_ng = np.float32((alpha_ran ** 2) / ng_w)
        M_DD_w = ar_f * np.asarray(data["M_DD"], dtype=np.float32)
        M_DE_w = ar_f * np.asarray(data["M_DE"], dtype=np.float32)
        M_EE_w = ar_f * np.asarray(data["M_EE"], dtype=np.float32)
        C_DD = M_DD_w - inv_ng * np.outer(d_r, d_r)
        C_DE = M_DE_w - inv_ng * np.outer(d_r, e_r)
        C_EE = M_EE_w - inv_ng * np.outer(e_r, e_r)
        diag_DD = np.diag(M_DD_w).copy()
        diag_DE = np.diag(M_DE_w).copy()
    else:
        wg = np.asarray(data["wg"], dtype=np.float32)
        wr = np.asarray(data["wr"], dtype=np.float32)
        Dg = np.asarray(data["Dg"], dtype=np.float32)
        Eg = np.asarray(data["Eg"], dtype=np.float32)
        Dr = np.asarray(data["Dr"], dtype=np.float32)
        Er = np.asarray(data["Er"], dtype=np.float32)
        wtilde = (alpha_ran * wr).astype(np.float32)
        sqrt_w = np.sqrt(wtilde)[:, None]
        d_net = (Dg.T @ wg) - (Dr.T @ wtilde)
        e_net = (Eg.T @ wg) - (Er.T @ wtilde)
        Dr_w = Dr * sqrt_w
        Er_w = Er * sqrt_w
        inv_sqrt_ng = np.float32(1.0 / np.sqrt(ng_w))
        d_bar = (Dr.T @ wtilde) * inv_sqrt_ng
        e_bar = (Er.T @ wtilde) * inv_sqrt_ng
        M_DD_w = Dr_w.T @ Dr_w
        M_DE_w = Dr_w.T @ Er_w
        C_DD = M_DD_w - np.outer(d_bar, d_bar)
        C_DE = M_DE_w - np.outer(d_bar, e_bar)
        C_EE = (Er_w.T @ Er_w) - np.outer(e_bar, e_bar)
        diag_DD = np.diag(M_DD_w).copy()
        diag_DE = np.diag(M_DE_w).copy()

    C_ED = C_DE.T
    C_DE_sym = C_DE + C_ED

    k_max = float(data.get("k_max", float(kmag.max()) * 1.001))
    k_min_fit = float(data.get("k_min_fit", 0.016))
    k_fit = float(data.get("k_fit", 0.75 * k_max))
    f_vol = float(data.get("f_vol", 0.28))

    if "kvec" in data and "axis" in data:
        kvec = np.asarray(data["kvec"], dtype=np.float32)
        axis = np.asarray(data["axis"], dtype=np.float32)
        axis = axis / np.linalg.norm(axis)
        mu2_fid = ((kvec @ axis) / kmag) ** 2
    else:
        d_norm = diag_DD[:M] + diag_DD[M:] + 1e-12
        e_diag = np.diag(C_EE)
        e_norm = e_diag[:M] + e_diag[M:]
        mu2_fid = np.clip(np.sqrt(np.maximum(e_norm, 0.0) / d_norm), 0.0, 1.0)

    kmag_vec = np.concatenate([kmag, kmag])
    mu2_vec = np.concatenate([mu2_fid, mu2_fid])

    w_edges = [0.0, 0.20, 0.45, 0.70, 1.01]
    W_blocks = []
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
        K_w = max(1, int(round(f_vol * len(idx_w))))
        C_sub = C_DD[np.ix_(idx_w, idx_w)]
        ew, Vw = np.linalg.eigh(C_sub)
        Vw_top = Vw[:, np.argsort(ew)[::-1][:K_w]].astype(np.float32)
        W_full = np.zeros((2 * M, K_w), dtype=np.float32)
        W_full[idx_w, :] = Vw_top
        W_blocks.append(W_full)

    W_S = np.concatenate(W_blocks, axis=1)
    K_tot = W_S.shape[1]
    bf = np.float32(beta_fid)

    q_S = W_S.T @ (d_net + bf * e_net)
    C_QQ = C_DD + bf * C_DE_sym + (bf ** 2) * C_EE
    C_QD = C_DD + bf * C_ED
    C_QE = C_DE + bf * C_EE

    C_QQ_S = tau_shot * (W_S.T @ C_QQ @ W_S)
    C_QQ_S = 0.5 * (C_QQ_S + C_QQ_S.T) + 1e-6 * np.eye(K_tot, dtype=np.float32)
    L_Q = np.linalg.cholesky(C_QQ_S)

    z_vec = jax.scipy.linalg.solve_triangular(jnp.asarray(L_Q), jnp.asarray(q_S), lower=True)
    F_D = jax.scipy.linalg.solve_triangular(jnp.asarray(L_Q), jnp.asarray(W_S.T @ C_QD), lower=True)
    F_E = jax.scipy.linalg.solve_triangular(jnp.asarray(L_Q), jnp.asarray(W_S.T @ C_QE), lower=True)

    # Lightweight dict (< 3 MB) safe to stage inside JAX JIT / NumPyro MCMC scan
    jax_suff = {
        "z_vec": z_vec,
        "F_D": F_D,
        "F_E": F_E,
        "kmag": jnp.asarray(kmag),
        "volume": float(data["volume"]),
    }

    return {
        "_is_suff": True,
        "jax_suff": jax_suff,
        "d_net": d_net,
        "e_net": e_net,
        "C_DD": C_DD,
        "C_DE_sym": C_DE_sym,
        "C_EE": C_EE,
        "diag_DD": diag_DD,
        "diag_DE": diag_DE,
        "ng_w": ng_w,
        "tau_shot": tau_shot,
        "kmag": kmag,
        "volume": float(data["volume"]),
        "R_s": float(data["R_s"]),
        "f_vol": f_vol,
        "k_max": k_max,
        "k_min_fit": k_min_fit,
        "k_fit": k_fit,
        "k_min_rec": float(data.get("k_min_rec", 0.020)),
        "K_slepian": int(K_tot),
    }


def _marginal_loglik(om, bs8, fs8, jax_suff):
    """Evaluates the exact whitened Slepian marginal log-likelihood ln p(z | om, bs8, fs8)."""
    a1 = unit_coeff_amplitude(jax_suff["kmag"], om, jax_suff["volume"], 0.0)
    a1_vec = jnp.concatenate([a1, a1])
    B = (bs8 * jax_suff["F_D"] + fs8 * jax_suff["F_E"]) * a1_vec[None, :]
    K = jax_suff["z_vec"].shape[0]
    Sigma = jnp.eye(K, dtype=jnp.float32) + (B @ B.T)
    L_chol = jnp.linalg.cholesky(Sigma)
    v_sol = jax.scipy.linalg.solve_triangular(L_chol, jax_suff["z_vec"], lower=True)
    return -0.5 * jnp.sum(v_sol ** 2) - jnp.sum(jnp.log(jnp.diag(L_chol)))


def posterior_field_mode(om, bs8, fs8, suff):
    """Computes the exact conditional Wiener posterior mean of all 2M Fourier modes at (om, bs8, fs8)
    from the pre-accumulated 2M x 2M window matrices (C_DD, C_DE_sym, C_EE).
    """
    kmag = suff["kmag"]
    a1_0 = np.asarray(unit_coeff_amplitude(jnp.asarray(kmag), float(om), suff["volume"], 0.0), dtype=np.float32)
    a1_vec = np.concatenate([a1_0, a1_0])
    tau = float(suff["tau_shot"])
    b_f = np.float32(bs8)
    f_f = np.float32(fs8)

    g_vec = a1_vec * (b_f * suff["d_net"] + f_f * suff["e_net"])
    H_mat = (b_f ** 2) * suff["C_DD"] + (b_f * f_f) * suff["C_DE_sym"] + (f_f ** 2) * suff["C_EE"]

    M2 = len(a1_vec)
    Lambda = np.eye(M2, dtype=np.float32) + (1.0 / tau) * (a1_vec[:, None] * H_mat * a1_vec[None, :])
    Lambda = 0.5 * (Lambda + Lambda.T)
    L_chol = np.linalg.cholesky(Lambda)
    v_sol = jax.scipy.linalg.solve_triangular(jnp.asarray(L_chol), jnp.asarray(g_vec), lower=True)
    mu_xi = np.asarray(
        jax.scipy.linalg.solve_triangular(jnp.asarray(L_chol.T), v_sol, lower=False), dtype=np.float32
    ) / tau

    R_s = suff["R_s"]
    k_min_rec = suff.get("k_min_rec", 0.0)
    filt = np.exp(-0.5 * (kmag ** 2) * (R_s ** 2)) * (kmag >= k_min_rec).astype(np.float32)
    filt_vec = np.concatenate([filt, filt])
    c1_mean = a1_vec * filt_vec * mu_xi
    return mu_xi, c1_mean


def _marginal_loglik_and_mode(om, bs8, fs8, suff):
    ll = _marginal_loglik(om, bs8, fs8, suff["jax_suff"])
    mu_xi, c1_mean = posterior_field_mode(om, bs8, fs8, suff)
    return ll, mu_xi, c1_mean


def to_device(d):
    return d


def run_vi(data, init_theta=(0.30, 1.35, 0.45), compute_mode=True):
    """Maximizes the exact collapsed marginal log-posterior ln p(om, bs8, fs8 | data)
    via L-BFGS-B and extracts the exact 3x3 Hessian covariance via JAX autodiff.
    """
    suff = data if "_is_suff" in data else precompute_sufficient_operators(data)
    js = suff["jax_suff"]

    @jax.jit
    def neg_logpost(th_vec):
        return -_marginal_loglik(th_vec[0], th_vec[1], th_vec[2], js)

    vg_fn = jax.jit(jax.value_and_grad(neg_logpost))
    hess_fn = jax.jit(jax.hessian(neg_logpost))

    def fun(x):
        v, g = vg_fn(jnp.asarray(x, dtype=jnp.float32))
        return float(v), np.asarray(g, dtype=np.float64)

    bounds = [BOUNDS["om"], BOUNDS["bs8"], BOUNDS["fs8"]]
    res = minimize(
        fun,
        np.array(init_theta, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 100, "ftol": 1e-12, "gtol": 1e-7},
    )
    th_hat = res.x
    H = np.asarray(hess_fn(jnp.asarray(th_hat, dtype=jnp.float32)), dtype=np.float64)
    H = 0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(H)
    eigvals_pos = np.maximum(eigvals, 1.0)
    cov_th = eigvecs @ np.diag(1.0 / eigvals_pos) @ eigvecs.T
    std_th = np.sqrt(np.diag(cov_th))

    ll_hat = float(_marginal_loglik(float(th_hat[0]), float(th_hat[1]), float(th_hat[2]), js))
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


def marginal_numpyro_model(jax_suff):
    """Rao-Blackwellized 3D NumPyro model for exact NUTS sampling of (om, bs8, fs8)
    operating solely on the lightweight (< 3 MB) whitened Slepian operators `jax_suff`.
    """
    om = numpyro.sample("om", dist.Uniform(*BOUNDS["om"]))
    bs8 = numpyro.sample("bs8", dist.Uniform(*BOUNDS["bs8"]))
    fs8 = numpyro.sample("fs8", dist.Uniform(*BOUNDS["fs8"]))

    ll = _marginal_loglik(om, bs8, fs8, jax_suff)
    numpyro.factor("marginal_point_process", ll)


def run_nuts(data, vi_res=None, warmup=300, samples=300, seed=0, max_tree_depth=7, compute_mode=True):
    suff = vi_res["_suff"] if (vi_res is not None and "_suff" in vi_res) else (
        data if "_is_suff" in data else precompute_sufficient_operators(data)
    )
    js = suff["jax_suff"]
    init = None
    if vi_res is not None:
        init = {
            "om": jnp.asarray(np.clip(vi_res["om"]["mean"], 0.12, 0.58), dtype=jnp.float32),
            "bs8": jnp.asarray(np.clip(vi_res["bs8"]["mean"], 0.35, 2.95), dtype=jnp.float32),
            "fs8": jnp.asarray(np.clip(vi_res["fs8"]["mean"], 0.08, 1.35), dtype=jnp.float32),
        }
    kern = NUTS(
        marginal_numpyro_model,
        init_strategy=init_to_value(values=init) if init else numpyro.infer.init_to_median,
        max_tree_depth=max_tree_depth,
        target_accept_prob=0.85,
    )
    mcmc = MCMC(kern, num_warmup=warmup, num_samples=samples, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), js)
    s = mcmc.get_samples()
    extra = mcmc.get_extra_fields()
    out = {k: np.asarray(v) for k, v in s.items()}
    out["_diverging"] = int(np.sum(np.asarray(extra["diverging"]))) if "diverging" in extra else -1

    om_mean = float(np.mean(out["om"]))
    bs8_mean = float(np.mean(out["bs8"]))
    fs8_mean = float(np.mean(out["fs8"]))
    if compute_mode:
        _, c1_mean = posterior_field_mode(om_mean, bs8_mean, fs8_mean, suff)
        out["c1_mean"] = np.asarray(c1_mean, dtype=np.float32)
    return out


def run_b1_multipoles(data_or_suff, init_theta=(0.30, 1.35, 0.45), n_bins=8):
    """Baseline B1: Yamamoto power-spectrum multipoles P_0(k) and P_2(k) on the mesh."""
    suff = data_or_suff if "_is_suff" in data_or_suff else precompute_sufficient_operators(data_or_suff)
    kmag = suff["kmag"]
    vol = suff["volume"]
    M = len(kmag)
    ng_w = suff["ng_w"]
    tau_shot = suff["tau_shot"]
    d_net = suff["d_net"]
    e_net = suff["e_net"]

    f0_c, f0_s = d_net[:M], d_net[M:]
    f2_c = 1.5 * e_net[:M] - 0.5 * d_net[:M]
    f2_s = 1.5 * e_net[M:] - 0.5 * d_net[M:]

    p0_raw = f0_c ** 2 + f0_s ** 2
    p2_raw = 5.0 * (f0_c * f2_c + f0_s * f2_s)

    diag_DD = suff["diag_DD"]
    diag_DE = suff["diag_DE"]
    shot0 = tau_shot * (diag_DD[:M] + diag_DD[M:])
    shot2 = 5.0 * tau_shot * (1.5 * (diag_DE[:M] + diag_DE[M:]) - 0.5 * (diag_DD[:M] + diag_DD[M:]))

    f_vol = suff["f_vol"]
    win_norm = (2.0 / vol) * f_vol * ((0.5 * ng_w) ** 2) * 2.0

    k_min_fit = suff["k_min_fit"]
    k_fit = suff["k_fit"]
    edges = np.linspace(k_min_fit, k_fit, n_bins + 1)

    k_b, p0_b, p2_b, n_modes_b, shot_eff_b = [], [], [], [], []
    for bi in range(n_bins):
        m = (kmag >= edges[bi]) & (kmag < edges[bi + 1])
        if np.sum(m) < 3:
            continue
        k_b.append(float(np.mean(kmag[m])))
        p0_b.append(float(np.mean((p0_raw[m] - shot0[m]) / win_norm)))
        p2_b.append(float(np.mean((p2_raw[m] - shot2[m]) / win_norm)))
        n_eff = max(1.5, float(f_vol * np.sum(m)))
        n_modes_b.append(n_eff)
        shot_eff_b.append(float(np.mean(shot0[m]) / win_norm))

    k_b = jnp.asarray(k_b, dtype=jnp.float32)
    p0_b = jnp.asarray(p0_b, dtype=jnp.float32)
    p2_b = jnp.asarray(p2_b, dtype=jnp.float32)
    n_modes_b = jnp.asarray(n_modes_b, dtype=jnp.float32)
    shot_eff_b = jnp.asarray(shot_eff_b, dtype=jnp.float32)

    @jax.jit
    def neg_loglik_b1(th_vec):
        om, bs8, fs8 = th_vec[0], th_vec[1], th_vec[2]
        pk1 = cosmo.plin(k_b, om, 1.0)
        p0_th = ((bs8 ** 2) + (2.0 / 3.0) * bs8 * fs8 + (1.0 / 5.0) * (fs8 ** 2)) * pk1
        p2_th = ((4.0 / 3.0) * bs8 * fs8 + (4.0 / 7.0) * (fs8 ** 2)) * pk1
        p_tot = p0_th + shot_eff_b
        var0 = (p_tot ** 2) / n_modes_b
        var2 = 5.0 * (p_tot ** 2) / n_modes_b
        ll0 = -0.5 * jnp.sum(((p0_b - p0_th) ** 2) / var0 + jnp.log(var0))
        ll2 = -0.5 * jnp.sum(((p2_b - p2_th) ** 2) / var2 + jnp.log(var2))
        return -(ll0 + ll2)

    vg_fn = jax.jit(jax.value_and_grad(neg_loglik_b1))
    hess_fn = jax.jit(jax.hessian(neg_loglik_b1))

    def fun(x):
        v, g = vg_fn(jnp.asarray(x, dtype=jnp.float32))
        return float(v), np.asarray(g, dtype=np.float64)

    bounds = [BOUNDS["om"], BOUNDS["bs8"], BOUNDS["fs8"]]
    res = minimize(fun, np.array(init_theta, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds)
    th_hat = res.x
    H = np.asarray(hess_fn(jnp.asarray(th_hat, dtype=jnp.float32)), dtype=np.float64)
    H = 0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(H)
    cov_th = eigvecs @ np.diag(1.0 / np.maximum(eigvals, 1.0)) @ eigvecs.T
    std_th = np.sqrt(np.diag(cov_th))
    return {
        "om": {"mean": float(th_hat[0]), "std": float(std_th[0])},
        "bs8": {"mean": float(th_hat[1]), "std": float(std_th[1])},
        "fs8": {"mean": float(th_hat[2]), "std": float(std_th[2])},
    }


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

    cg_sm = np.fft.irfftn(np.fft.rfftn(cg_grid) * sm, s=(N, N, N))
    cr_sm = np.fft.irfftn(np.fft.rfftn(cr_grid) * sm, s=(N, N, N))
    mask_pos = cr_sm > 0.05 * cr_sm.max()
    delta_g = np.zeros_like(cg_sm)
    delta_g[mask_pos] = (cg_sm[mask_pos] - alpha_r * cr_sm[mask_pos]) / (alpha_r * cr_sm[mask_pos])

    mu_pp2 = (kz_g ** 2) / k2_safe
    beta_fid = fs8_fid / b1s8_fid
    filt = (k >= k_min) * (k < k_max)
    dk_rec = np.fft.rfftn(delta_g) * filt / (b1s8_fid * (1.0 + beta_fid * mu_pp2))
    dk_rec[0, 0, 0] = 0.0

    coords = (np.mod(ev, L) / (L / N)).T
    grid_d = np.fft.irfftn(dk_rec, s=(N, N, N))
    delta_ev = map_coordinates(grid_d, coords, order=1, mode="grid-wrap").astype(np.float32)

    phi_k = -dk_rec / k2_safe
    phi_k[0, 0, 0] = 0.0
    ks = (kx, ky, kz_g)
    psi_ev = np.empty((len(ev), 3), dtype=np.float32)
    for a in range(3):
        grid_a = np.fft.irfftn(-1j * ks[a] * phi_k, s=(N, N, N))
        psi_ev[:, a] = map_coordinates(grid_a, coords, order=1, mode="grid-wrap")
    u_ev = np.sum(psi_ev * rhat_ev.astype(np.float32), axis=1)
    return delta_ev, psi_ev, u_ev


def sample_lgcp_catalog(
    cand, D, E, c1, bs8, fs8, sig2, rng, n_target=None, emb=None, kvec=None, kmag=None, rhat=None, a_over_r=None
):
    """Draws an exact inhomogeneous Poisson catalog of expected size ~n_target from the model
    by rejection thinning of uniform-selection candidates.
    """
    if n_target is None:
        n_target = len(cand) / 10.0
    if D is not None and E is not None:
        delta = bs8 * (D @ c1) + fs8 * (E @ c1)
    else:
        delta = basis.eval_kaiser_field(cand, emb, kvec, kmag, rhat, a_over_r, c1, bs8, fs8)
    lam_rel = np.exp(np.clip(delta - 0.5 * sig2, -6.0, 4.0))
    p_acc = np.clip((n_target / len(cand)) * (lam_rel / np.mean(lam_rel)), 0.0, 1.0)
    return cand[rng.uniform(size=len(cand)) < p_acc]
