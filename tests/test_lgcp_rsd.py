"""Automated mathematical & statistical verification suite for `lgcp_rsd`."""

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from scipy.integrate import solve_ivp
from scipy.stats import ks_2samp, multivariate_normal

jax.config.update("jax_enable_x64", False)

from lgcp_rsd import basis, cosmo, diagnostics, geometry, mocks, model


# ----------------------------------------------------------------------
# 1. Cosmology checks
# ----------------------------------------------------------------------

def _ode_growth(z_eval, om):
    """Direct numerical integration of linear growth ODE D'' + (2 + H'/H) D' - 1.5 Om(a) D = 0 in ln a."""
    a_init = 1e-3
    lna_init = np.log(a_init)
    lna_target = np.log(1.0 / (1.0 + z_eval))

    def rhs(lna, y):
        a = np.exp(lna)
        om_a = om / (om + (1.0 - om) * a ** 3)
        dlnH = -1.5 * om_a
        return [y[1], -(2.0 + dlnH) * y[1] + 1.5 * om_a * y[0]]

    sol0 = solve_ivp(rhs, (lna_init, 0.0), [a_init, a_init], rtol=1e-8, atol=1e-10)
    d0 = sol0.y[0, -1]
    if z_eval == 0.0:
        return 1.0, sol0.y[1, -1] / d0
    sol_z = solve_ivp(rhs, (lna_init, lna_target), [a_init, a_init], rtol=1e-8, atol=1e-10)
    dz = sol_z.y[0, -1] / d0
    fz = sol_z.y[1, -1] / sol_z.y[0, -1]
    return dz, fz


def test_growth_against_ode():
    assert float(cosmo.growth_D(0.0, 0.315)) == pytest.approx(1.0, abs=1e-6)
    for om in [0.20, 0.315, 0.45]:
        for z in [0.5, 1.0, 1.5]:
            d_ode, f_ode = _ode_growth(z, om)
            d_fit = float(cosmo.growth_D(z, om))
            f_fit = float(cosmo.growth_f(z, om))
            assert abs(d_fit - d_ode) / d_ode < 0.01
            assert abs(f_fit - f_ode) / f_ode < 0.015


def test_plin_normalization_and_bao_wiggles():
    k_grid = np.logspace(-4, np.log10(30.0), 4096)
    dlnk = np.log(k_grid[1] / k_grid[0])

    for fn in (cosmo.plin, cosmo.plin_wiggle):
        pk = np.asarray(fn(jnp.asarray(k_grid), 0.315, 0.811))
        kr = 8.0 * k_grid
        w = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / (kr ** 3)
        sig2 = np.trapezoid((k_grid ** 3) * pk * (w ** 2), dx=dlnk) / (2.0 * np.pi ** 2)
        assert np.sqrt(sig2) == pytest.approx(0.811, rel=2e-3)

    # Low-baryon limit matches smooth EH transfer closely, while physical ob=0.049 shows BAO oscillations
    k_test = jnp.array([0.02, 0.05, 0.065, 0.08, 0.11, 0.14])
    t_nw_low = np.asarray(cosmo.eh_transfer(k_test, 0.315, ob=1e-4))
    t_w_low = np.asarray(cosmo.eh_transfer_wiggle(k_test, 0.315, ob=1e-4))
    assert np.max(np.abs(t_w_low / t_nw_low - 1.0)) < 0.015

    t_nw = np.asarray(cosmo.eh_transfer(k_test, 0.315, ob=0.049))
    t_w = np.asarray(cosmo.eh_transfer_wiggle(k_test, 0.315, ob=0.049))
    ratio = t_w / t_nw
    assert np.ptp(ratio) > 0.04  # clear BAO modulation across [0.02, 0.14] h/Mpc


def test_radec_to_comoving_matches_astropy():
    from astropy.cosmology import FlatLambdaCDM
    import astropy.units as u

    ast_c = FlatLambdaCDM(H0=67.4, Om0=0.315)
    ra = np.array([150.0, 210.5])
    dec = np.array([5.0, 25.0])
    z = np.array([0.45, 0.75])
    xyz = cosmo.radec_to_comoving(ra, dec, z, om=0.315)
    r_num = np.linalg.norm(xyz, axis=1)
    r_ast = ast_c.comoving_distance(z).to(u.Mpc).value * 0.674
    assert np.allclose(r_num, r_ast, rtol=1e-5)


# ----------------------------------------------------------------------
# 2. Kaiser operators, derivatives, and accumulation
# ----------------------------------------------------------------------

def test_radial_kaiser_plane_parallel_limit_and_derivatives():
    rng = np.random.default_rng(7)
    emb = basis.Embedding(origin=np.array([0.0, 0.0, 0.0]), lengths=np.array([400.0, 400.0, 400.0]))
    kvec, kmag = basis.build_modes(emb, k_max=0.05)
    M = len(kmag)
    pts = rng.uniform(50.0, 350.0, size=(32, 3))

    # Distant observer along +z with alpha/r = 0 -> E must converge to mu_z^2 D
    obs_far = np.array([200.0, 200.0, -1.0e7])
    rhat, _ = basis.los(pts, "radial", observer=obs_far)
    ar = np.zeros(len(pts))
    D, E = basis.design_matrices(pts, emb, kvec, kmag, rhat, ar, dtype=np.float64)
    mu_z = kvec[:, 2] / kmag
    mu_z2 = np.concatenate([mu_z ** 2, mu_z ** 2])
    assert np.max(np.abs(E - D * mu_z2[None, :])) < 1e-4

    # Finite-difference check of div(psi) = -delta_L and -d_r u = R c
    c = rng.standard_normal(2 * M) * 0.1
    obs = np.array([200.0, 200.0, -600.0])
    rhat_loc, _ = basis.los(pts, "radial", observer=obs)
    eps = 1e-3
    div_psi = np.zeros(len(pts))
    for a in range(3):
        shift = np.zeros(3)
        shift[a] = eps
        _, _, p_p = basis.eval_reconstructed_fields(pts + shift, rhat_loc, emb, kvec, kmag, c, dtype=np.float64)
        _, _, p_m = basis.eval_reconstructed_fields(pts - shift, rhat_loc, emb, kvec, kmag, c, dtype=np.float64)
        div_psi += (p_p[:, a] - p_m[:, a]) / (2.0 * eps)
    delta, _, _ = basis.eval_reconstructed_fields(pts, rhat_loc, emb, kvec, kmag, c, dtype=np.float64)
    assert np.max(np.abs(div_psi + delta)) < 1e-4

    # Check E c = -(d_r u + (alpha/r) u) via directional radial finite difference
    _, u_p, _ = basis.eval_reconstructed_fields(pts + eps * rhat_loc, rhat_loc, emb, kvec, kmag, c, dtype=np.float64)
    _, u_m, _ = basis.eval_reconstructed_fields(pts - eps * rhat_loc, rhat_loc, emb, kvec, kmag, c, dtype=np.float64)
    _, u_0, _ = basis.eval_reconstructed_fields(pts, rhat_loc, emb, kvec, kmag, c, dtype=np.float64)
    ar_loc = 2.0 / np.linalg.norm(pts - obs, axis=1)
    kaiser_fd = delta - (u_p - u_m) / (2.0 * eps) - ar_loc * u_0
    kaiser_mat = basis.eval_kaiser_field(pts, emb, kvec, kmag, rhat_loc, ar_loc, c, 1.0, 1.0, dtype=np.float64)
    assert np.max(np.abs(kaiser_fd - kaiser_mat)) < 1e-4


def test_chunked_accumulators_and_point_variance():
    rng = np.random.default_rng(11)
    emb = basis.Embedding(origin=np.zeros(3), lengths=np.array([300.0, 300.0, 300.0]))
    kvec, kmag = basis.build_modes(emb, k_max=0.05)
    M = len(kmag)
    pts = rng.uniform(20.0, 280.0, size=(250, 3))
    w = rng.uniform(0.5, 2.0, size=len(pts))
    obs = np.array([150.0, 150.0, -500.0])
    rhat, r = basis.los(pts, "radial", observer=obs)
    ar = 2.0 / r

    D, E = basis.design_matrices(pts, emb, kvec, kmag, rhat, ar, dtype=np.float64, chunk=64)
    d_sum, e_sum = basis.accumulate_catalog_vectors(pts, w, emb, kvec, kmag, rhat, ar, dtype=np.float64, chunk=64)
    assert np.allclose(d_sum, D.T @ w, rtol=1e-6, atol=1e-6)
    assert np.allclose(e_sum, E.T @ w, rtol=1e-6, atol=1e-6)

    dr, er, MDD, MDE, MEE, w2_info = basis.accumulate_random_moments(
        pts, w, emb, kvec, kmag, rhat, ar, dtype=np.float64, chunk=64, return_w2=True
    )
    assert np.allclose(MDD, D.T @ (w[:, None] * D), rtol=1e-6, atol=1e-6)
    assert np.allclose(MDE, D.T @ (w[:, None] * E), rtol=1e-6, atol=1e-6)
    assert np.allclose(MEE, E.T @ (w[:, None] * E), rtol=1e-6, atol=1e-6)
    assert np.allclose(w2_info["M_DD2"], D.T @ ((w ** 2)[:, None] * D), rtol=1e-6, atol=1e-6)

    # point_variance low-rank tensor check
    T2, T4, ar2, K2, K4 = basis.variance_tensors(rhat, ar, kvec, kmag, dtype=np.float64)
    w_mode = rng.uniform(0.1, 1.0, size=M)
    bs8, fs8 = 1.4, 0.55
    pv_fast = np.asarray(model.point_variance(jnp.asarray(w_mode), bs8, fs8, T2, T4, ar2, K2, K4, jnp.asarray(kmag)))
    mu = rhat @ (kvec / kmag[:, None]).T
    pv_exact = np.sum(
        w_mode[None, :] * ((bs8 + fs8 * mu ** 2) ** 2 + (fs8 * ar[:, None] * mu / kmag[None, :]) ** 2),
        axis=1,
    )
    assert np.allclose(pv_fast, pv_exact, rtol=1e-5)


def test_cic_binning_mass_conservation():
    rng = np.random.default_rng(13)
    emb = basis.Embedding(origin=np.zeros(3), lengths=np.array([120.0, 120.0, 120.0]))
    pts = rng.uniform(20.0, 100.0, size=(500, 3))
    w = rng.uniform(0.4, 1.8, size=500)
    _, w_cic, _ = basis.bin_to_mesh_cic(pts, w, emb, cell=12.0)
    assert np.sum(w_cic) == pytest.approx(np.sum(w), rel=1e-10)


# ----------------------------------------------------------------------
# 3. Marginal likelihood, Chebyshev acceleration, Wiener covariance, weights
# ----------------------------------------------------------------------

def test_marginal_loglik_matches_exact_gaussian_and_mc():
    rng = np.random.default_rng(21)
    K, M = 6, 4
    kmag = np.linspace(0.02, 0.06, M).astype(np.float32)
    F_D = rng.standard_normal((K, 2 * M)).astype(np.float32) * 0.4
    F_E = rng.standard_normal((K, 2 * M)).astype(np.float32) * 0.4
    z_vec = rng.standard_normal(K).astype(np.float32)
    vol = 1.0e6
    om, bs8, fs8 = 0.315, 1.35, 0.48
    js = {
        "z_vec": jnp.asarray(z_vec),
        "F_D": jnp.asarray(F_D),
        "F_E": jnp.asarray(F_E),
        "kmag": jnp.asarray(kmag),
        "volume": vol,
    }
    ll_model = float(model._marginal_loglik_exact(om, bs8, fs8, js))
    a1 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), om, vol, 0.0))
    a1v = np.concatenate([a1, a1])
    B = (bs8 * F_D + fs8 * F_E) * a1v[None, :]
    cov = np.eye(K) + B @ B.T
    ll_mv = float(multivariate_normal.logpdf(z_vec, mean=np.zeros(K), cov=cov))
    ll_mv_no2pi = ll_mv + 0.5 * K * np.log(2.0 * np.pi)
    assert ll_model == pytest.approx(ll_mv_no2pi, abs=1e-4)

    # Check direct Monte Carlo marginalization int p(z | xi) p(xi) dxi for M=4
    xi_mc = rng.standard_normal((25000, 2 * M))
    means = xi_mc @ B.T
    logp = -0.5 * np.sum((z_vec[None, :] - means) ** 2, axis=1)
    m_max = np.max(logp)
    ll_mc = m_max + np.log(np.mean(np.exp(logp - m_max)))
    assert ll_model == pytest.approx(ll_mc, abs=0.05)


def test_chebyshev_and_reusable_geometry_and_wiener():
    rng = np.random.default_rng(31)
    sv = geometry.Survey(
        observer=np.array([250.0, 250.0, -400.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=450.0,
        r_max=750.0,
        theta_max=np.deg2rad(25.0),
        sel_center=600.0,
        sel_width=100.0,
    )
    ran = sv.make_randoms(4000, rng)
    gal = sv.make_randoms(1200, rng)
    emb = basis.make_embedding(ran, pad=40.0)
    kvec, kmag = basis.build_modes(emb, k_max=0.045)

    rhat_r, r_r = basis.los(ran, "radial", observer=sv.observer)
    ar_r = geometry.alpha_over_r(r_r, r_r)
    rhat_g, r_g = basis.los(gal, "radial", observer=sv.observer)
    ar_g = geometry.alpha_over_r(r_r, r_g)

    d_g, e_g = basis.accumulate_catalog_vectors(gal, np.ones(len(gal)), emb, kvec, kmag, rhat_g, ar_g)
    d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(ran, np.ones(len(ran)), emb, kvec, kmag, rhat_r, ar_r)

    data = {
        "d_g": d_g, "e_g": e_g, "d_r": d_r, "e_r": e_r,
        "M_DD": M_DD, "M_DE": M_DE, "M_EE": M_EE,
        "ng_w": float(len(gal)), "nr_w": float(len(ran)),
        "kvec": kvec, "kmag": kmag, "axis": sv.axis,
        "f_vol": sv.volume() / emb.volume, "k_max": 0.045, "k_min_fit": 0.015,
        "k_fit": 0.036, "volume": emb.volume, "R_s": 10.0,
    }
    suff_direct = model.precompute_sufficient_operators(data, precompute_cheb=False)
    geom = model.precompute_random_geometry(
        d_r, e_r, M_DD, M_DE, M_EE, len(ran), kvec, kmag, sv.axis,
        emb.volume, sv.volume() / emb.volume, k_max=0.045, k_min_fit=0.015, k_fit=0.036, R_s=10.0,
    )
    suff_fast = model.project_galaxies_to_sufficient(d_g, e_g, len(gal), geom)

    for om_t in [0.15, 0.315, 0.52]:
        ll_ex = float(model._marginal_loglik_exact(om_t, 1.3, 0.5, suff_direct["jax_suff"]))
        ll_ch = float(model._marginal_loglik(om_t, 1.3, 0.5, suff_fast["jax_suff"]))
        assert abs(ll_ex - ll_ch) < 5e-3

    # Check posterior_field_mode matches direct matrix solve and sample_posterior_field variance
    om, bs8, fs8 = 0.315, 1.35, 0.48
    mu_xi, _, L_chol, _, _ = model.posterior_field_mode(om, bs8, fs8, suff_fast, return_chol=True)
    tau = suff_fast["tau_shot"]
    a1 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), om, emb.volume, 0.0))
    a1v = np.concatenate([a1, a1])
    H = (bs8 ** 2) * suff_fast["C_DD"] + (bs8 * fs8) * suff_fast["C_DE_sym"] + (fs8 ** 2) * suff_fast["C_EE"]
    Lam = np.eye(2 * len(kmag)) + (1.0 / tau) * (a1v[:, None] * H * a1v[None, :])
    g_vec = a1v * (bs8 * suff_fast["d_net"] + fs8 * suff_fast["e_net"])
    assert np.allclose(mu_xi, np.linalg.solve(Lam, g_vec) / tau, atol=1e-6)

    # Check sample_posterior_field covariance matches theoretical Lambda^{-1}
    ev_pts = sv.sample_uniform_cone(40, rng)
    rhat_ev, _ = basis.los(ev_pts, "radial", observer=sv.observer)
    pf = model.sample_posterior_field(
        {"om": {"mean": om}, "bs8": {"mean": bs8}, "fs8": {"mean": fs8}},
        suff_fast, ev_pts, rhat_ev, emb, kvec, rng, n_draws=250, n_theta=1,
    )
    # Also check analytical field variance from Sigma_c = diag(a1*filt) Lambda^{-1} diag(a1*filt)
    filt = np.exp(-0.5 * (kmag ** 2) * (suff_fast["R_s"] ** 2)) * (kmag >= suff_fast["k_min_rec"])
    af = a1v * np.concatenate([filt, filt])
    cov_c1 = (af[:, None] * np.linalg.inv(Lam)) * af[None, :]
    D_ev, _ = basis.design_matrices(ev_pts, emb, kvec, kmag, rhat_ev, np.zeros(len(ev_pts)), dtype=np.float64)
    theo_std_bd = bs8 * np.sqrt(np.diag(D_ev @ cov_c1 @ D_ev.T))
    assert np.mean(np.abs(pf["b_delta_std"] - theo_std_bd) / theo_std_bd) < 0.08


def test_weighted_shot_noise_covariance():
    rng = np.random.default_rng(41)
    emb = basis.Embedding(origin=np.zeros(3), lengths=np.array([200.0, 200.0, 200.0]))
    kvec, kmag = basis.build_modes(emb, k_max=0.04)
    M = len(kmag)
    # Pool of uniform points in sub-box with smooth radial-like varying weights
    def draw_weighted(n_mean):
        n = rng.poisson(n_mean)
        pts = rng.uniform(30.0, 170.0, size=(n, 3))
        # Position-dependent deterministic weight field w(x) in [0.2, 1.8]
        w = 0.2 + 1.6 * (pts[:, 2] - 30.0) / 140.0
        return pts, w

    ran, wr = draw_weighted(6000)
    obs = np.array([100.0, 100.0, -300.0])
    rhat_r, r_r = basis.los(ran, "radial", observer=obs)
    ar_r = np.zeros(len(ran))
    d_r, e_r, M_DD, M_DE, M_EE, w2_info = basis.accumulate_random_moments(
        ran, wr, emb, kvec, kmag, rhat_r, ar_r, return_w2=True
    )
    axis = np.array([0.0, 0.0, 1.0])
    geom = model.precompute_random_geometry(
        d_r, e_r, M_DD, M_DE, M_EE, float(np.sum(wr)), kvec, kmag, axis,
        emb.volume, 0.5, k_max=0.04, k_min_fit=0.015, k_fit=0.039, w2_info=w2_info,
    )

    n_mc = 300
    d_nets = np.empty((n_mc, 2 * M))
    ng_list, wg2_list = [], []
    for i in range(n_mc):
        gal, wg = draw_weighted(1000)
        rhat_g, _ = basis.los(gal, "radial", observer=obs)
        d_g, e_g = basis.accumulate_catalog_vectors(gal, wg, emb, kvec, kmag, rhat_g, np.zeros(len(gal)))
        ng_w = float(np.sum(wg))
        ng_list.append(ng_w)
        wg2_list.append(float(np.sum(wg ** 2)))
        d_nets[i] = d_g - (ng_w / geom["nr_w"]) * d_r

    emp_cov = np.cov(d_nets, rowvar=False)
    suff = model.project_galaxies_to_sufficient(
        d_g, e_g, float(np.mean(ng_list)), geom, weight_mode="per_object", sum_wg2=float(np.mean(wg2_list))
    )
    ratio_diag = np.median(np.diag(emp_cov) / np.diag(suff["C_shot_DD"]))
    assert 0.85 < ratio_diag < 1.15


# ----------------------------------------------------------------------
# 4. Independent 2LPT mocks (no clipping, selection matching, bias)
# ----------------------------------------------------------------------

def test_mocks_no_clipping_and_selection_consistency():
    rng = np.random.default_rng(51)
    sv = geometry.Survey(
        observer=np.array([300.0, 300.0, -350.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=420.0,
        r_max=720.0,
        theta_max=np.deg2rad(28.0),
        sel_center=570.0,
        sel_width=90.0,
    )
    cfg = dict(
        N=64, L=600.0, om=0.315, s8=0.811, z=0.50,
        b1=1.0, b2=0.0, nbar=8e-4, R_bias=8.0, sigma_fog=0.0, use_wiggle=True,
    )
    mk = mocks.make_mock(cfg, sv, rng)
    assert len(mk["s"]) > 1000
    b_eff = mocks.effective_bias(mk["x_all"], mk["dk"], cfg["N"], cfg["L"])
    assert 0.85 < b_eff < 1.25

    ran = sv.make_randoms(20000, rng)
    r_gal = np.linalg.norm(mk["s"] - sv.observer[None, :], axis=1)
    r_ran = np.linalg.norm(ran - sv.observer[None, :], axis=1)
    # With b1=1, b2=0 and large box modes, radial distributions should be consistent
    stat, pval = ks_2samp(r_gal, r_ran)
    assert stat < 0.06  # no gross radial distortion from probability clipping


# ----------------------------------------------------------------------
# 5. B1 window-convolved multipoles & Wick covariance
# ----------------------------------------------------------------------

def test_b1_exact_window_recovery_and_wick_cov():
    rng = np.random.default_rng(61)
    sv = geometry.Survey(
        observer=np.array([250.0, 250.0, -400.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=450.0, r_max=750.0, theta_max=np.deg2rad(25.0),
        sel_center=600.0, sel_width=100.0,
    )
    ran = sv.make_randoms(5000, rng)
    emb = basis.make_embedding(ran, pad=40.0)
    kvec, kmag = basis.build_modes(emb, k_max=0.045)
    M = len(kmag)
    rhat_r, r_r = basis.los(ran, "radial", observer=sv.observer)
    ar_r = geometry.alpha_over_r(r_r, r_r)
    d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(ran, np.ones(len(ran)), emb, kvec, kmag, rhat_r, ar_r)
    geom = model.precompute_random_geometry(
        d_r, e_r, M_DD, M_DE, M_EE, len(ran), kvec, kmag, sv.axis,
        emb.volume, sv.volume() / emb.volume, k_max=0.045, k_min_fit=0.015, k_fit=0.044, R_s=10.0,
    )
    # Build dummy suff at ng=50000 (high signal) to prepare B1 operators
    suff = model.project_galaxies_to_sufficient(d_r * 10.0, e_r * 10.0, 50000.0, geom)
    om_t, bs8_t, fs8_t = 0.315, 1.35, 0.50
    b1_ops = model.prepare_b1_operators(suff, n_bins=4, fid_theta=(om_t, bs8_t, fs8_t))

    # 1) Check Wick covariance against 400 Gaussian realizations of (d_net, e_net)
    a1 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), om_t, emb.volume, 0.0))
    a1v = np.concatenate([a1, a1])
    A0, A1 = suff["C_DD"], suff["C_DE"]
    shot_blk = np.block([
        [suff["C_shot_DD"], suff["C_shot_DE"]],
        [suff["C_shot_DE"].T, suff["C_shot_EE"]],
    ])
    shot_blk = 0.5 * (shot_blk + shot_blk.T)
    ew_s, ev_s = np.linalg.eigh(shot_blk)
    L_shot = ev_s * np.sqrt(np.maximum(ew_s, 0.0))[None, :]
    ys = np.empty((400, len(b1_ops["k_b"]) * 2))
    for i in range(400):
        c1 = rng.standard_normal(2 * M) * a1v
        noise = L_shot @ rng.standard_normal(4 * M)
        d_mc = (bs8_t * A0 + fs8_t * A1) @ c1 + noise[:2 * M]
        e_mc = (bs8_t * A1.T + fs8_t * suff["C_EE"]) @ c1 + noise[2 * M:]
        suff_mc = dict(suff, d_net=d_mc, e_net=e_mc)
        ys[i] = model.extract_b1_data_vector(suff_mc, b1_ops)

    # Check mean matches theoretical expectation from Chebyshev model
    mean_mc = np.mean(ys, axis=0)
    w = np.asarray(model._cheb_weights(jnp.asarray(om_t)))
    mu_th = np.asarray(
        (bs8_t ** 2) * (w @ b1_ops["c_bb"])
        + (bs8_t * fs8_t) * (w @ b1_ops["c_bf"])
        + (fs8_t ** 2) * (w @ b1_ops["c_ff"])
    )
    assert np.allclose(mean_mc, mu_th, rtol=0.15)
    emp_diag = np.diag(np.cov(ys, rowvar=False))
    wick_diag = np.diag(b1_ops["cov"])
    assert np.all((emp_diag / wick_diag > 0.70) & (emp_diag / wick_diag < 1.35))

    # 2) Noiseless inversion: plug exact expected y_obs back into B1 fit and check parameter recovery!
    # Reconstruct exact p0_raw, p2_raw per bin to test run_b1_multipoles
    y_j = jnp.asarray(mu_th, dtype=jnp.float32)
    b1_j = {"L_cov": b1_ops["L_cov_j"], "c_bb": b1_ops["c_bb"], "c_bf": b1_ops["c_bf"], "c_ff": b1_ops["c_ff"]}
    ll_true = float(model._b1_loglik_cheb(om_t, bs8_t, fs8_t, y_j, b1_j))
    assert ll_true == pytest.approx(0.0, abs=1e-4)


# ----------------------------------------------------------------------
# 6. Diagnostics checks (Sailynoja ECDF & interpatch chi^2)
# ----------------------------------------------------------------------

def test_sailynoja_ecdf_and_interpatch():
    rng = np.random.default_rng(71)
    n_sims, n_draws = 200, 100
    r_unif = rng.integers(0, n_draws + 1, size=n_sims)
    res_ok = diagnostics.sailynoja_ecdf_bands(r_unif, n_draws, n_mc=1000, seed=1)
    assert res_ok["p_value"] > 0.05

    # Biased ranks (centered low) must be rejected decisively
    r_bias = np.clip(rng.normal(0.35 * n_draws, 0.15 * n_draws, size=n_sims).astype(int), 0, n_draws)
    res_bad = diagnostics.sailynoja_ecdf_bands(r_bias, n_draws, n_mc=1000, seed=2)
    assert res_bad["p_value"] < 0.01

    means = [[0.30, 1.30, 0.45], [0.32, 1.25, 0.48], [0.31, 1.28, 0.46]]
    covs = [np.diag([0.03 ** 2, 0.08 ** 2, 0.06 ** 2]) for _ in range(3)]
    ic = diagnostics.interpatch_consistency(means, covs)
    assert ic["dof"] == 6
    assert ic["p_value"] > 0.5


def test_imh_matches_nuts():
    rng = np.random.default_rng(81)
    sv = geometry.Survey(
        observer=np.array([250.0, 250.0, -400.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=450.0, r_max=750.0, theta_max=np.deg2rad(25.0),
        sel_center=600.0, sel_width=100.0,
    )
    ran = sv.make_randoms(6000, rng)
    emb = basis.make_embedding(ran, pad=40.0)
    kvec, kmag = basis.build_modes(emb, k_max=0.048)
    rhat_r, r_r = basis.los(ran, "radial", observer=sv.observer)
    ar_r = geometry.alpha_over_r(r_r, r_r)
    d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(ran, np.ones(len(ran)), emb, kvec, kmag, rhat_r, ar_r)
    geom = model.precompute_random_geometry(
        d_r, e_r, M_DD, M_DE, M_EE, len(ran), kvec, kmag, sv.axis,
        emb.volume, sv.volume() / emb.volume, k_max=0.048, k_min_fit=0.015, k_fit=0.045, R_s=10.0,
    )
    # Draw a synthetic linear-Cox catalog
    cand = sv.make_randoms(20000, rng)
    rhat_c, r_c = basis.los(cand, "radial", observer=sv.observer)
    ar_c = geometry.alpha_over_r(r_r, r_c)
    a1 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), 0.315, emb.volume, 0.0))
    c1 = rng.standard_normal(2 * len(kmag)) * np.concatenate([a1, a1])
    delta = basis.eval_kaiser_field(cand, emb, kvec, kmag, rhat_c, ar_c, c1, 1.35, 0.48)
    gal = mocks.sample_cox_catalog(cand, delta, np.zeros(len(cand)), rng, n_target=2500, link="linear")
    rhat_g, r_g = basis.los(gal, "radial", observer=sv.observer)
    ar_g = geometry.alpha_over_r(r_r, r_g)
    d_g, e_g = basis.accumulate_catalog_vectors(gal, np.ones(len(gal)), emb, kvec, kmag, rhat_g, ar_g)
    suff = model.project_galaxies_to_sufficient(d_g, e_g, len(gal), geom)

    vi = model.run_vi(suff, compute_mode=False)
    s_nuts = model.run_nuts(suff, vi_res=vi, warmup=200, samples=300, num_chains=2, seed=1, compute_mode=False)
    s_imh = model.run_imh(suff, vi_res=vi, n_proposals=1200, burn_in=200, seed=2, compute_mode=False)
    assert s_imh["_is_ess"] > 50.0
    assert s_imh["_accept_rate"] > 0.15
    for k in ("om", "bs8", "fs8"):
        # Thin autocorrelated chains to approximately independent draws before KS test
        nuts_th = s_nuts[k][::3]
        imh_th = s_imh[k][::5]
        _, pval = ks_2samp(nuts_th, imh_th)
        assert pval > 0.005
        assert abs(np.mean(s_nuts[k]) - np.mean(s_imh[k])) < 0.25 * np.std(s_nuts[k])
        assert abs(np.std(s_nuts[k]) - np.std(s_imh[k])) < 0.25 * np.std(s_nuts[k])


# ----------------------------------------------------------------------
# 7. Protocol v2 upgrades (Phase 0 items 0.1 - 0.8)
# ----------------------------------------------------------------------

def test_per_mock_and_paired_holm():
    rng = np.random.default_rng(101)
    n = 40
    truth = np.full(n, 0.48)
    samps_a = truth[:, None] + rng.normal(0.0, 0.15, size=(n, 200))
    samps_b = truth[:, None] + rng.normal(0.08, 0.22, size=(n, 200))
    res_a = diagnostics.ensemble_metrics(
        np.mean(samps_a, axis=1), np.std(samps_a, axis=1), truth, samples_list=samps_a, return_per_mock=True
    )
    res_b = diagnostics.ensemble_metrics(
        np.mean(samps_b, axis=1), np.std(samps_b, axis=1), truth, samples_list=samps_b, return_per_mock=True
    )
    assert "per_mock" in res_a
    for field in ("mean", "std", "truth", "crps", "log_score", "hit68", "hit95"):
        assert len(res_a["per_mock"][field]) == n

    cmp_ab = diagnostics.paired_method_comparison(res_a["per_mock"], res_b["per_mock"], n_boot=2000, seed=3)
    assert cmp_ab["delta_crps"] < 0.0
    assert cmp_ab["delta_crps_ci95"][1] < 0.0
    assert cmp_ab["p_wilcoxon_crps"] < 0.01

    adj = diagnostics.holm_bonferroni([0.04, 0.005, 0.20])
    assert adj[1] == pytest.approx(0.015)
    assert adj[0] == pytest.approx(0.08)
    assert adj[2] == pytest.approx(0.20)
    ci_w = diagnostics.wilson_ci(68, 100)
    assert 0.55 < ci_w[0] < 0.68 < ci_w[1] < 0.78


def test_psis_khat_diagnostic():
    from scipy.stats import genpareto

    rng = np.random.default_rng(102)
    # 1) Well-matched proposal: q = N(0, 1.2^2), target p = N(0, 1) -> bounded weights, k-hat < 0.5
    x_good = rng.normal(0.0, 1.2, size=2000)
    lw_good = -0.5 * (x_good ** 2) - (-0.5 * (x_good / 1.2) ** 2)
    ps_good = diagnostics.psis_khat(lw_good)
    assert ps_good["khat"] < 0.5
    assert ps_good["ess_psis"] > 500.0

    # 2) Exact GPD tail recovery: light tail (k=0.2) vs heavy infinite-variance tail (k=0.95)
    lw_light = np.log1p(genpareto.rvs(0.20, size=2000, random_state=42))
    lw_heavy = np.log1p(genpareto.rvs(0.95, size=2000, random_state=43))
    assert diagnostics.psis_khat(lw_light)["khat"] < 0.5
    assert diagnostics.psis_khat(lw_heavy)["khat"] > 0.7

    # 3) 3D under-dispersed Gaussian proposal (sd=0.40) for standard 3D Normal -> k-hat > 0.7
    x_bad3 = rng.normal(0.0, 0.40, size=(2000, 3))
    lw_bad3 = -0.5 * np.sum(x_bad3 ** 2, axis=1) - (-0.5 * np.sum((x_bad3 / 0.40) ** 2, axis=1))
    assert diagnostics.psis_khat(lw_bad3)["khat"] > 0.7


def test_run_posterior_auto_fallback_to_nuts():
    rng = np.random.default_rng(103)
    sv = geometry.Survey(
        observer=np.array([250.0, 250.0, -400.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=450.0, r_max=750.0, theta_max=np.deg2rad(25.0),
        sel_center=600.0, sel_width=100.0,
    )
    ran = sv.make_randoms(3000, rng)
    gal = sv.make_randoms(900, rng)
    emb = basis.make_embedding(ran, pad=40.0)
    kvec, kmag = basis.build_modes(emb, k_max=0.042)
    rhat_r, r_r = basis.los(ran, "radial", observer=sv.observer)
    ar_r = geometry.alpha_over_r(r_r, r_r)
    rhat_g, r_g = basis.los(gal, "radial", observer=sv.observer)
    ar_g = geometry.alpha_over_r(r_r, r_g)
    d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(ran, np.ones(len(ran)), emb, kvec, kmag, rhat_r, ar_r)
    d_g, e_g = basis.accumulate_catalog_vectors(gal, np.ones(len(gal)), emb, kvec, kmag, rhat_g, ar_g)
    geom = model.precompute_random_geometry(
        d_r, e_r, M_DD, M_DE, M_EE, len(ran), kvec, kmag, sv.axis,
        emb.volume, sv.volume() / emb.volume, k_max=0.042, k_min_fit=0.015, k_fit=0.040, R_s=10.0,
    )
    suff = model.project_galaxies_to_sufficient(d_g, e_g, len(gal), geom)
    vi_bad = {
        "om": {"mean": 0.55, "std": 1e-4},
        "bs8": {"mean": 2.80, "std": 1e-4},
        "fs8": {"mean": 1.30, "std": 1e-4},
        "cov": (1e-8 * np.eye(3)).tolist(),
        "_suff": suff,
    }
    post = model.run_posterior(
        suff, vi_res=vi_bad, sampler="auto", khat_thresh=0.7, seed=4,
        n_proposals=400, burn_in=50, nuts_warmup=60, nuts_samples=60, nuts_chains=2,
    )
    assert post["_sampler"] == "nuts_fallback"
    assert post["_imh_khat"] is None or post["_imh_khat"] > 0.7 or post["_imh_is_ess"] < 50.0
    assert len(post["fs8"]) == 120


def test_radial_integral_constraint_exactness():
    rng = np.random.default_rng(104)
    sv = geometry.Survey(
        observer=np.array([250.0, 250.0, -400.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=450.0, r_max=750.0, theta_max=np.deg2rad(25.0),
        sel_center=600.0, sel_width=100.0,
    )
    ran = sv.make_randoms(3500, rng)
    gal = sv.make_randoms(1000, rng)
    wr = rng.uniform(0.5, 1.5, size=len(ran))
    wg = rng.uniform(0.5, 1.5, size=len(gal))
    emb = basis.make_embedding(ran, pad=40.0)
    kvec, kmag = basis.build_modes(emb, k_max=0.042)
    rhat_r, r_r = basis.los(ran, "radial", observer=sv.observer)
    ar_r = geometry.alpha_over_r(r_r, r_r, weights=wr)
    rhat_g, r_g = basis.los(gal, "radial", observer=sv.observer)
    ar_g = geometry.alpha_over_r(r_r, r_g, weights=wr)

    # 1) B = 1 shell must reproduce standard rank-1 global IC to machine precision (< 1e-10)
    d_r0, e_r0, MDD0, MDE0, MEE0, w2_0 = basis.accumulate_random_moments(
        ran, wr, emb, kvec, kmag, rhat_r, ar_r, dtype=np.float64, return_w2=True
    )
    d_g0, e_g0 = basis.accumulate_catalog_vectors(gal, wg, emb, kvec, kmag, rhat_g, ar_g, dtype=np.float64)
    geom0 = model.precompute_random_geometry(
        d_r0, e_r0, MDD0, MDE0, MEE0, float(np.sum(wr)), kvec, kmag, sv.axis,
        emb.volume, 0.3, k_max=0.042, k_min_fit=0.015, k_fit=0.040, w2_info=w2_0,
    )
    suff0 = model.project_galaxies_to_sufficient(
        d_g0, e_g0, float(np.sum(wg)), geom0, weight_mode="per_object", sum_wg2=float(np.sum(wg ** 2))
    )

    edges1 = np.array([], dtype=np.float64)  # 0 interior edges => 1 shell
    d_r1, e_r1, MDD1, MDE1, MEE1, w2_1, ric1 = basis.accumulate_random_moments(
        ran, wr, emb, kvec, kmag, rhat_r, ar_r, dtype=np.float64, return_w2=True, r=r_r, shell_edges=edges1
    )
    d_g1, e_g1, gric1 = basis.accumulate_catalog_vectors(
        gal, wg, emb, kvec, kmag, rhat_g, ar_g, dtype=np.float64, r=r_g, shell_edges=edges1
    )
    geom1 = model.precompute_random_geometry(
        d_r1, e_r1, MDD1, MDE1, MEE1, float(np.sum(wr)), kvec, kmag, sv.axis,
        emb.volume, 0.3, k_max=0.042, k_min_fit=0.015, k_fit=0.040, w2_info=w2_1, ric_info=ric1,
    )
    suff1 = model.project_galaxies_to_sufficient(
        d_g1, e_g1, float(np.sum(wg)), geom1, weight_mode="per_object", sum_wg2=float(np.sum(wg ** 2)), gal_ric=gric1
    )
    assert np.max(np.abs(geom1["C_DD_unit"] - geom0["C_DD_unit"])) < 1e-10
    assert np.max(np.abs(geom1["C_DE_unit"] - geom0["C_DE_unit"])) < 1e-10
    assert np.max(np.abs(geom1["C_EE_unit"] - geom0["C_EE_unit"])) < 1e-10
    assert np.max(np.abs(geom1["C2_unit"]["DD"] - geom0["C2_unit"]["DD"])) < 1e-10
    assert np.max(np.abs(suff1["d_net"] - suff0["d_net"])) < 1e-10
    assert np.max(np.abs(suff1["e_net"] - suff0["e_net"])) < 1e-10

    # 2) B = 6 shells: pure radial per-shell density modulation on randoms cancels identically to zero
    edges6 = basis.make_radial_shell_edges(r_r, 6, weights=wr)
    assert len(edges6) == 5
    d_r6, e_r6, MDD6, MDE6, MEE6, w2_6, ric6 = basis.accumulate_random_moments(
        ran, wr, emb, kvec, kmag, rhat_r, ar_r, dtype=np.float64, return_w2=True, r=r_r, shell_edges=edges6
    )
    geom6 = model.precompute_random_geometry(
        d_r6, e_r6, MDD6, MDE6, MEE6, float(np.sum(wr)), kvec, kmag, sv.axis,
        emb.volume, 0.3, k_max=0.042, k_min_fit=0.015, k_fit=0.040, w2_info=w2_6, ric_info=ric6,
    )
    assert np.min(np.linalg.eigvalsh(geom6["C_DD_unit"])) >= -1e-12
    # Modulate each shell b of randoms by an arbitrary radial factor c_b -> d_net must be identically 0!
    sh_idx = np.searchsorted(edges6, r_r, side="right")
    c_shells = np.array([0.7, 1.4, 0.85, 1.25, 0.9, 1.15])
    wg_mod = wr * c_shells[sh_idx]
    dg_m, eg_m, gric_m = basis.accumulate_catalog_vectors(
        ran, wg_mod, emb, kvec, kmag, rhat_r, ar_r, dtype=np.float64, r=r_r, shell_edges=edges6
    )
    suff_m = model.project_galaxies_to_sufficient(dg_m, eg_m, float(np.sum(wg_mod)), geom6, gal_ric=gric_m)
    assert np.max(np.abs(suff_m["d_net"])) < 1e-9
    assert np.max(np.abs(suff_m["e_net"])) < 1e-9


def test_shuffled_randoms_match_radial_distribution():
    rng = np.random.default_rng(105)
    sv = geometry.Survey(
        observer=np.array([250.0, 250.0, -400.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=450.0, r_max=750.0, theta_max=np.deg2rad(25.0),
        sel_center=600.0, sel_width=80.0,
    )
    gal = sv.make_randoms(4000, rng)
    # Give random template a deliberately skewed radial distribution
    ran_tpl = sv.sample_uniform_cone(12000, rng)
    ran_shuf = mocks.make_shuffled_randoms(gal, ran_tpl, sv.observer, rng)

    r_gal = np.linalg.norm(gal - sv.observer[None, :], axis=1)
    r_shuf = np.linalg.norm(ran_shuf - sv.observer[None, :], axis=1)
    _, pval = ks_2samp(r_gal, r_shuf)
    assert pval > 0.05
    # Exact angular directions of ran_tpl must be preserved
    rhat_tpl, _ = basis.los(ran_tpl, "radial", observer=sv.observer)
    rhat_shuf, _ = basis.los(ran_shuf, "radial", observer=sv.observer)
    assert np.allclose(rhat_tpl, rhat_shuf, atol=1e-12)


def test_joint_multipatch_likelihood_equals_tripled_data():
    import numpyro
    from numpyro.infer.util import log_density

    rng = np.random.default_rng(106)
    sv = geometry.Survey(
        observer=np.array([250.0, 250.0, -400.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=450.0, r_max=750.0, theta_max=np.deg2rad(25.0),
        sel_center=600.0, sel_width=100.0,
    )
    ran = sv.make_randoms(4000, rng)
    emb = basis.make_embedding(ran, pad=40.0)
    kvec, kmag = basis.build_modes(emb, k_max=0.048)
    rhat_r, r_r = basis.los(ran, "radial", observer=sv.observer)
    ar_r = geometry.alpha_over_r(r_r, r_r)
    d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(ran, np.ones(len(ran)), emb, kvec, kmag, rhat_r, ar_r)
    geom = model.precompute_random_geometry(
        d_r, e_r, M_DD, M_DE, M_EE, len(ran), kvec, kmag, sv.axis,
        emb.volume, sv.volume() / emb.volume, k_max=0.048, k_min_fit=0.015, k_fit=0.045, R_s=10.0,
    )
    cand = sv.make_randoms(20000, rng)
    rhat_c, r_c = basis.los(cand, "radial", observer=sv.observer)
    ar_c = geometry.alpha_over_r(r_r, r_c)
    a1 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), 0.315, emb.volume, 0.0))
    c1 = rng.standard_normal(2 * len(kmag)) * np.concatenate([a1, a1])
    delta = basis.eval_kaiser_field(cand, emb, kvec, kmag, rhat_c, ar_c, c1, 1.35, 0.48)
    gal = mocks.sample_cox_catalog(cand, delta, np.zeros(len(cand)), rng, n_target=6000, link="linear")
    rhat_g, r_g = basis.los(gal, "radial", observer=sv.observer)
    ar_g = geometry.alpha_over_r(r_r, r_g)
    d_g, e_g = basis.accumulate_catalog_vectors(gal, np.ones(len(gal)), emb, kvec, kmag, rhat_g, ar_g)
    suff = model.project_galaxies_to_sufficient(d_g, e_g, len(gal), geom)
    js = suff["jax_suff"]

    # 1) Exact log-density identity: joint([js, js, js]) == single_prior + 3 * single_loglik
    log_prior_box = -sum(np.log(hi - lo) for lo, hi in model.BOUNDS.values())
    for om_v, bs_v, fs_v in [(0.25, 1.1, 0.4), (0.315, 1.35, 0.48), (0.45, 1.8, 0.7)]:
        params = {"om": jnp.float32(om_v), "bs8": jnp.float32(bs_v), "fs8": jnp.float32(fs_v)}
        lp_joint, _ = log_density(model.marginal_numpyro_model_joint, ([js, js, js],), {}, params)
        ll_one = float(model._marginal_loglik(om_v, bs_v, fs_v, js))
        assert float(lp_joint) == pytest.approx(log_prior_box + 3.0 * ll_one, abs=1e-4)

    # 2) Same exact log-density identity for GR joint model
    log_prior_gr = -sum(np.log(hi - lo) for lo, hi in model.GR_BOUNDS.values())
    params_gr = {"om": jnp.float32(0.315), "s8": jnp.float32(0.81), "b": jnp.float32(2.0)}
    lp_jgr, _ = log_density(model.marginal_numpyro_model_joint_gr, ([js, js, js], [0.50, 0.50, 0.50]), {}, params_gr)
    dz, fz = float(cosmo.growth_D(0.50, 0.315)), float(cosmo.growth_f(0.50, 0.315))
    ll_one_gr = float(model._marginal_loglik(0.315, 2.0 * 0.81 * dz, fz * 0.81 * dz, js))
    assert float(lp_jgr) == pytest.approx(log_prior_gr + 3.0 * ll_one_gr, abs=1e-4)

    # 3) Joint NUTS and joint B1 NUTS execute cleanly and shrink uncertainty relative to single patch
    s_one = model.run_nuts(suff, warmup=120, samples=150, num_chains=2, seed=1, compute_mode=False)
    s_tri = model.run_nuts_joint([suff, suff, suff], warmup=120, samples=150, num_chains=2, seed=2)
    assert np.std(s_tri["bs8"]) < np.std(s_one["bs8"])
    assert np.std(s_tri["fs8"]) < np.std(s_one["fs8"])

    b1_ops = model.prepare_b1_operators(suff, n_bins=4)
    s_b1_tri = model.run_b1_nuts_joint(
        [suff, suff, suff], b1_ops_list=[b1_ops, b1_ops, b1_ops], warmup=80, samples=100, num_chains=2, seed=3
    )
    assert len(s_b1_tri["fs8"]) == 200


def test_desi_patch_mock_footprint_and_nz():
    rng = np.random.default_rng(107)
    spec = {"ra_min": 150.0, "ra_max": 170.0, "dec_min": 5.0, "dec_max": 20.0, "z_min": 0.40, "z_max": 0.55}
    n_r = 25000
    ra_r = rng.uniform(spec["ra_min"], spec["ra_max"], size=n_r)
    sin_d = rng.uniform(np.sin(np.deg2rad(spec["dec_min"])), np.sin(np.deg2rad(spec["dec_max"])), size=n_r)
    dec_r = np.rad2deg(np.arcsin(sin_d))
    # Carve out a rectangular angular hole (RA in [158, 162], Dec in [10, 14])
    in_hole = (ra_r >= 158.0) & (ra_r <= 162.0) & (dec_r >= 10.0) & (dec_r <= 14.0)
    ra_r, dec_r = ra_r[~in_hole], dec_r[~in_hole]
    z_r = np.clip(rng.normal(0.475, 0.04, size=len(ra_r)), spec["z_min"], spec["z_max"])
    ran_pos = cosmo.radec_to_comoving(ra_r, dec_r, z_r, om=0.315)
    ran_w = rng.uniform(0.7, 1.4, size=len(ra_r))

    fp = mocks.build_desi_footprint_model(ra_r, dec_r, ran_pos, ran_w, spec)
    cfg = dict(N=48, L=900.0, om=0.315, s8=0.811, z=0.475, b1=2.0, b2=0.5, nbar=8e-4, R_bias=6.0, sigma_fog=3.5)
    mk = mocks.make_desi_patch_mock(cfg, fp, rng, shuffle_randoms=True)
    assert len(mk["s"]) > 200
    rs = np.linalg.norm(mk["s"], axis=1)
    rhat = mk["s"] / rs[:, None]
    ra_g = np.mod(np.rad2deg(np.arctan2(rhat[:, 1], rhat[:, 0])), 360.0)
    dec_g = np.rad2deg(np.arcsin(np.clip(rhat[:, 2], -1.0, 1.0)))
    assert np.all((ra_g >= spec["ra_min"]) & (ra_g < spec["ra_max"]))
    assert np.all((dec_g >= spec["dec_min"]) & (dec_g < spec["dec_max"]))
    # Verify interior of angular hole is empty
    in_hole_inner = (ra_g > 158.5) & (ra_g < 161.5) & (dec_g > 10.5) & (dec_g < 13.5)
    assert int(np.sum(in_hole_inner)) == 0
    # Shuffled randoms match mock radial distribution
    r_shuf = np.linalg.norm(mk["ran_s"], axis=1)
    stat, _ = ks_2samp(rs, r_shuf)
    assert stat < 0.06
    assert np.all((mk["w"] >= 0.69) & (mk["w"] <= 1.41))


def test_stein_attenuation_factor():
    from scipy.stats import norm
    kmag = jnp.linspace(0.02, 0.06, 20)
    vol = 1e6
    # Build dummy jax_suff with unit diagonal M_DD and zero M_DE, M_EE
    js = {
        "kmag": kmag,
        "volume": vol,
        "diag_m_dd": jnp.ones(40, dtype=jnp.float32),
        "diag_m_de": jnp.zeros(40, dtype=jnp.float32),
        "diag_m_ee": jnp.zeros(40, dtype=jnp.float32),
    }
    # Very small amplitude -> sigma << 1 -> c_Stein ~ 1.0
    c_small = float(model.stein_attenuation_factor(0.315, 0.05, 0.0, js))
    assert c_small == pytest.approx(1.0, abs=1e-5)
    # Larger amplitude -> compare exact formula
    bs8_big = 2.0
    a1 = np.asarray(model.unit_coeff_amplitude(kmag, 0.315, vol, 0.0))
    sig_exp = bs8_big * np.sqrt(2.0 * np.sum(a1 ** 2))
    u = 1.0 / sig_exp
    c_ref = norm.cdf(u) / (norm.cdf(u) + sig_exp * norm.pdf(u))
    c_got = float(model.stein_attenuation_factor(0.315, bs8_big, 0.0, js))
    assert c_got == pytest.approx(c_ref, rel=1e-4)


def test_scaling_benchmark_fast(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import benchmark_scaling
    out = benchmark_scaling.run_scaling_benchmark(outdir=str(tmp_path), fast=True)
    assert (tmp_path / "exp6_scaling.json").exists()
    assert len(out["nr_sweep"]) == 3
    assert len(out["kmax_sweep"]) == 3
    assert out["extrapolation_kmax_020"]["M_est"] > out["kmax_sweep"][-1]["M"]


def test_b1_posterior_imh_matches_nuts_and_ckpt(tmp_path):
    import run_lgcp_experiments as rle

    rng = np.random.default_rng(108)
    sv = geometry.Survey(
        observer=np.array([250.0, 250.0, -400.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        r_min=450.0, r_max=750.0, theta_max=np.deg2rad(25.0),
        sel_center=600.0, sel_width=100.0,
    )
    ran = sv.make_randoms(4000, rng)
    emb = basis.make_embedding(ran, pad=40.0)
    kvec, kmag = basis.build_modes(emb, k_max=0.048)
    rhat_r, r_r = basis.los(ran, "radial", observer=sv.observer)
    ar_r = geometry.alpha_over_r(r_r, r_r)
    d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(ran, np.ones(len(ran)), emb, kvec, kmag, rhat_r, ar_r)
    geom = model.precompute_random_geometry(
        d_r, e_r, M_DD, M_DE, M_EE, len(ran), kvec, kmag, sv.axis,
        emb.volume, sv.volume() / emb.volume, k_max=0.048, k_min_fit=0.015, k_fit=0.045, R_s=10.0,
    )
    cand = sv.make_randoms(16000, rng)
    rhat_c, r_c = basis.los(cand, "radial", observer=sv.observer)
    ar_c = geometry.alpha_over_r(r_r, r_c)
    a1 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), 0.315, emb.volume, 0.0))
    c1 = rng.standard_normal(2 * len(kmag)) * np.concatenate([a1, a1])
    delta = basis.eval_kaiser_field(cand, emb, kvec, kmag, rhat_c, ar_c, c1, 1.35, 0.48)
    gal = mocks.sample_cox_catalog(cand, delta, np.zeros(len(cand)), rng, n_target=6000, link="linear")
    rhat_g, r_g = basis.los(gal, "radial", observer=sv.observer)
    ar_g = geometry.alpha_over_r(r_r, r_g)
    d_g, e_g = basis.accumulate_catalog_vectors(gal, np.ones(len(gal)), emb, kvec, kmag, rhat_g, ar_g)
    suff = model.project_galaxies_to_sufficient(d_g, e_g, len(gal), geom)
    b1_ops = model.prepare_b1_operators(suff, n_bins=4)

    s_imh = model.run_b1_posterior(suff, b1_ops=b1_ops, sampler="auto", seed=1, n_proposals=2000)
    s_nuts = model.run_b1_nuts(suff, b1_ops=b1_ops, warmup=200, samples=300, num_chains=2, seed=2)
    assert s_imh["_sampler"] in ("imh", "nuts_fallback")
    assert abs(np.mean(s_imh["fs8"]) - np.mean(s_nuts["fs8"])) < 0.30 * np.std(s_nuts["fs8"])
    assert abs(np.std(s_imh["fs8"]) - np.std(s_nuts["fs8"])) < 0.30 * np.std(s_nuts["fs8"])

    # Checkpoint save/load round-trip
    rle._save_ckpt({"next_i": 10, "vals": np.array([1.0, 2.0])}, tmp_path, "test_tag")
    loaded = rle._load_ckpt(tmp_path, "test_tag")
    assert loaded["next_i"] == 10
    assert np.allclose(loaded["vals"], [1.0, 2.0])


def test_ragged_samples_ensemble_metrics_and_sbc():
    """Mixed IMH (1200 draws) and NUTS-fallback (600 draws) must work in ensemble_metrics & sbc_ranks."""
    rng = np.random.default_rng(109)
    n_mocks = 20
    truths = rng.normal(0.5, 0.1, size=n_mocks)
    samples_list = []
    means, stds = [], []
    for i in range(n_mocks):
        n_draws = 600 if i % 5 == 0 else 1200
        draws = rng.normal(truths[i], 0.08, size=n_draws)
        samples_list.append(draws)
        means.append(float(np.mean(draws)))
        stds.append(float(np.std(draws)))

    res = diagnostics.ensemble_metrics(means, stds, truths, samples_list=samples_list, return_per_mock=True)
    assert res["n"] == n_mocks
    assert np.isfinite(res["crps"]) and res["crps"] > 0.0
    assert len(res["per_mock"]["crps"]) == n_mocks

    rk = diagnostics.sbc_ranks(samples_list, truths, seed=0)
    assert rk["n_sims"] == n_mocks
    assert rk["n_draws"] == 600
    assert np.all((rk["ranks"] >= 0) & (rk["ranks"] <= 600))



