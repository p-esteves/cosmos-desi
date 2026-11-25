"""Full astrostatistics experimental and validation suite for Route B (`lgcp_rsd`).

Experiments
-----------
1. `exp1_selftest.json`    : 40 linear-Cox + 40 LGCP self-consistency draws (IMH + 4-chain NUTS check)
2. `exp2_fiducial_2lpt.json`: 30 independent 2LPT+b2+FoG+BAO mocks across 2x2 (U-rad, U-pp, M-rad, M-pp),
                              B1 multipoles (Wick + Hartlap mock cov), B3 FFT recon, r(k), boundary coverage
3. `exp3_sbc_*.json`       : Matched-prior SBC (100 linear-Cox self-test + 200 independent 2LPT mocks)
                              with Sailynoja et al. (2022) simultaneous ECDF uniformity tests
4. `exp4_robustness.json`  : Sensitivity to rand_ratio (3x vs 6x), k_max, padding, and beta_fid
5. `exp5_desi_lrg.json`    : Unblinded DESI DR1 LRG NGC (NGC-West, NGC-Mid, NGC-East) + inter-patch chi^2
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", False)

from lgcp_rsd import basis, cosmo, desi, diagnostics, geometry, mocks, model


SURVEY_CFG = dict(
    mock=dict(
        N=96, L=800.0, om=0.315, s8=0.811, z=0.50, b1=2.0, b2=0.5,
        nbar=5e-4, R_bias=6.0, sigma_fog=3.5, use_wiggle=True,
    ),
    observer=[400.0, 400.0, -350.0],
    r_min=450.0,
    r_max=850.0,
    theta_deg=32.0,
    n_holes=4,
    hole_deg=(1.5, 2.5),
    rand_ratio=3.0,
    k_max=0.070,
    k_min_fit=0.016,
    k_fit=0.78 * 0.070,  # 0.0546 h/Mpc
    k_min_rec=0.020,
    R_s=10.0,
    pad=50.0,
    cell=12.0,
)

SBC_GR_BOUNDS = {"om": (0.15, 0.50), "s8": (0.55, 1.05), "b": (1.30, 2.70)}


def _git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _build_survey(rng):
    sv = geometry.Survey(
        observer=np.array(SURVEY_CFG["observer"], dtype=np.float64),
        axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        r_min=SURVEY_CFG["r_min"],
        r_max=SURVEY_CFG["r_max"],
        theta_max=np.deg2rad(SURVEY_CFG["theta_deg"]),
        sel_center=0.5 * (SURVEY_CFG["r_min"] + SURVEY_CFG["r_max"]),
        sel_width=0.35 * (SURVEY_CFG["r_max"] - SURVEY_CFG["r_min"]),
    )
    return geometry.add_random_holes(sv, SURVEY_CFG["n_holes"], SURVEY_CFG["hole_deg"], rng)


def _setup_shared_geometry(sv, ran, k_max, k_min_fit, k_fit, pad, cell, variant="U-rad", beta_fid=0.35):
    los_mode = "radial" if variant.endswith("rad") else "plane"
    is_mesh = variant.startswith("M")
    r_ran_true = np.linalg.norm(ran - sv.observer[None, :], axis=1)
    emb = basis.make_embedding(ran, pad)
    kvec, kmag = basis.build_modes(emb, k_max)

    if is_mesh:
        cr, wr, _ = basis.bin_to_mesh_cic(ran, np.ones(len(ran), dtype=np.float64), emb, cell)
    else:
        cr, wr = ran, np.ones(len(ran), dtype=np.float64)

    rhat_r, r_r = basis.los(cr, los_mode, observer=sv.observer, fixed_dir=sv.axis)
    ar_r = geometry.alpha_over_r(r_ran_true, r_r) if los_mode == "radial" else np.zeros(len(cr))
    d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(cr, wr, emb, kvec, kmag, rhat_r, ar_r)

    geom = model.precompute_random_geometry(
        d_r=d_r, e_r=e_r, M_DD=M_DD, M_DE=M_DE, M_EE=M_EE, nr_w=float(np.sum(wr)),
        kvec=kvec, kmag=kmag, axis=sv.axis, volume=emb.volume, f_vol=float(sv.volume() / emb.volume),
        k_max=k_max, k_min_fit=k_min_fit, k_fit=k_fit, beta_fid=beta_fid,
        R_s=SURVEY_CFG["R_s"], k_min_rec=SURVEY_CFG["k_min_rec"],
    )
    return {
        "emb": emb,
        "kvec": kvec,
        "kmag": kmag,
        "r_ran_true": r_ran_true,
        "los_mode": los_mode,
        "is_mesh": is_mesh,
        "cell": cell,
        "geom": geom,
    }


def _project_catalog(gal, sv, setup):
    emb = setup["emb"]
    if setup["is_mesh"]:
        cg, wg, _ = basis.bin_to_mesh_cic(gal, np.ones(len(gal), dtype=np.float64), emb, setup["cell"])
    else:
        cg, wg = gal, np.ones(len(gal), dtype=np.float64)
    rhat_g, r_g = basis.los(cg, setup["los_mode"], observer=sv.observer, fixed_dir=sv.axis)
    ar_g = geometry.alpha_over_r(setup["r_ran_true"], r_g) if setup["los_mode"] == "radial" else np.zeros(len(cg))
    d_g, e_g = basis.accumulate_catalog_vectors(cg, wg, emb, setup["kvec"], setup["kmag"], rhat_g, ar_g)
    return model.project_galaxies_to_sufficient(d_g, e_g, float(np.sum(wg)), setup["geom"])


def _summarize_ensemble(draws_list, truths_dict):
    out = {}
    for k, t_arr in truths_dict.items():
        means = [float(np.mean(d[k])) for d in draws_list]
        stds = [float(np.std(d[k])) for d in draws_list]
        samps = [np.asarray(d[k], dtype=np.float64) for d in draws_list]
        out[k] = diagnostics.ensemble_metrics(means, stds, t_arr, samples_list=samps)
    return out


def _save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
    print(f"[saved] {path}", flush=True)


# ----------------------------------------------------------------------
# Experiment 1: Self-consistency on linear-Cox and LGCP forward draws
# ----------------------------------------------------------------------

def run_exp1(outdir, fast=False):
    t0 = time.time()
    n_sim = 15 if fast else 40
    print(f"\n=== EXP 1: Self-Consistency ({n_sim} linear-Cox + {n_sim} LGCP + 4-chain NUTS check) ===", flush=True)
    rng = np.random.default_rng(101)
    sv = _build_survey(rng)
    ng_nom = 61000.0
    ran = sv.make_randoms(int(SURVEY_CFG["rand_ratio"] * ng_nom), rng)
    setup = _setup_shared_geometry(
        sv, ran, SURVEY_CFG["k_max"], SURVEY_CFG["k_min_fit"], SURVEY_CFG["k_fit"],
        SURVEY_CFG["pad"], SURVEY_CFG["cell"], variant="U-rad",
    )
    emb, kvec, kmag, geom = setup["emb"], setup["kvec"], setup["kmag"], setup["geom"]
    print(f"[exp1] M={len(kmag)}, K_slepian={geom['K_slepian']}, cond_Q={geom['cond_Q']:.2f}", flush=True)

    om0, s80, z0, b10 = 0.315, 0.811, 0.50, 2.0
    D0, f0 = float(cosmo.growth_D(z0, om0)), float(cosmo.growth_f(z0, om0))
    bs8_true, fs8_true = b10 * s80 * D0, f0 * s80 * D0
    a1_0 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), om0, emb.volume, 0.0))
    a1_vec = np.concatenate([a1_0, a1_0]).astype(np.float32)

    N_SIM = n_sim
    cand = sv.make_randoms(int(8 * ng_nom), rng)
    rhat_c, r_c = basis.los(cand, "radial", observer=sv.observer)
    ar_c = geometry.alpha_over_r(setup["r_ran_true"], r_c)
    T2c, T4c, ar2c, K2, K4 = basis.variance_tensors(rhat_c, ar_c, kvec, kmag)
    sig2_c = np.asarray(model.point_variance(a1_0 ** 2, bs8_true, fs8_true, T2c, T4c, ar2c, K2, K4, kmag))

    C_sim = rng.standard_normal((2 * len(kmag), N_SIM)).astype(np.float32) * a1_vec[:, None]
    deltas = np.empty((len(cand), N_SIM), dtype=np.float32)
    for s in range(0, len(cand), 4096):
        e = min(len(cand), s + 4096)
        D_ch, E_ch = basis.design_matrices(cand[s:e], emb, kvec, kmag, rhat_c[s:e], ar_c[s:e], chunk=4096)
        deltas[s:e] = (bs8_true * D_ch + fs8_true * E_ch) @ C_sim

    lam_lin = np.clip(1.0 + deltas, 0.0, None)
    p_lin = (ng_nom / len(cand)) * lam_lin
    cnt_lin = rng.poisson(np.maximum(p_lin, 0.0)).astype(np.float32)

    lam_exp = np.exp(np.clip(deltas - 0.5 * sig2_c[:, None], -6.0, 4.0))
    p_exp = (ng_nom / len(cand)) * lam_exp
    cnt_exp = rng.poisson(np.maximum(p_exp, 0.0)).astype(np.float32)

    d_g_lin = np.zeros((2 * len(kmag), N_SIM), dtype=np.float64)
    e_g_lin = np.zeros((2 * len(kmag), N_SIM), dtype=np.float64)
    d_g_exp = np.zeros((2 * len(kmag), N_SIM), dtype=np.float64)
    e_g_exp = np.zeros((2 * len(kmag), N_SIM), dtype=np.float64)
    for s in range(0, len(cand), 4096):
        e = min(len(cand), s + 4096)
        D_ch, E_ch = basis.design_matrices(cand[s:e], emb, kvec, kmag, rhat_c[s:e], ar_c[s:e], chunk=4096)
        D64, E64 = D_ch.astype(np.float64), E_ch.astype(np.float64)
        d_g_lin += D64.T @ cnt_lin[s:e]
        e_g_lin += E64.T @ cnt_lin[s:e]
        d_g_exp += D64.T @ cnt_exp[s:e]
        e_g_exp += E64.T @ cnt_exp[s:e]
    ng_lin = cnt_lin.sum(axis=0)
    ng_exp = cnt_exp.sum(axis=0)
    del cand, deltas, cnt_lin, cnt_exp

    res = {
        "protocol_commit": _git_hash(),
        "truth": {"om": om0, "bs8": bs8_true, "fs8": fs8_true},
        "n_sim": N_SIM,
        "M": int(len(kmag)),
        "K_slepian": int(geom["K_slepian"]),
        "cond_Q": float(geom["cond_Q"]),
        "slepian_evals": geom["slepian_evals"],
        "f_vol": float(geom["f_vol"]),
        "variants": {},
        "nuts_checks": {},
    }
    truths_vec = {
        "om": np.full(N_SIM, om0),
        "bs8": np.full(N_SIM, bs8_true),
        "fs8": np.full(N_SIM, fs8_true),
    }

    for name, dg_all, eg_all, ng_all in [
        ("linear_cox", d_g_lin, e_g_lin, ng_lin),
        ("lgcp_exp", d_g_exp, e_g_exp, ng_exp),
    ]:
        draws = []
        nuts_list = []
        ess_list, acc_list = [], []
        for i in range(N_SIM):
            suff = model.project_galaxies_to_sufficient(dg_all[:, i], eg_all[:, i], float(ng_all[i]), geom)
            vi = model.run_vi(suff, compute_mode=False)
            imh = model.run_imh(suff, vi_res=vi, n_proposals=1400, burn_in=200, seed=500 + i)
            draws.append(imh)
            ess_list.append(imh["_is_ess"])
            acc_list.append(imh["_accept_rate"])
            if i < 1:
                s_n = model.run_nuts(suff, vi_res=vi, warmup=250, samples=300, num_chains=4, seed=600 + i, compute_mode=False)
                nuts_list.append({
                    "sim": i,
                    "rhat": s_n["_rhat"],
                    "ess": s_n["_ess"],
                    "divergences": s_n["_diverging"],
                    "nuts_means": {k: float(np.mean(s_n[k])) for k in ("om", "bs8", "fs8")},
                    "nuts_stds": {k: float(np.std(s_n[k])) for k in ("om", "bs8", "fs8")},
                    "imh_means": {k: float(np.mean(imh[k])) for k in ("om", "bs8", "fs8")},
                    "imh_stds": {k: float(np.std(imh[k])) for k in ("om", "bs8", "fs8")},
                })
        summary = _summarize_ensemble(draws, truths_vec)
        summary["mean_is_ess"] = float(np.mean(ess_list))
        summary["mean_accept_rate"] = float(np.mean(acc_list))
        res["variants"][name] = summary
        res["nuts_checks"][name] = nuts_list
        print(
            f"[exp1:{name}] om bias={summary['om']['bias_over_sigma']:+.2f}sig r_sig={summary['om']['r_sigma']:.2f} | "
            f"bs8 bias={summary['bs8']['bias_over_sigma']:+.2f}sig r_sig={summary['bs8']['r_sigma']:.2f} | "
            f"fs8 bias={summary['fs8']['bias_over_sigma']:+.2f}sig r_sig={summary['fs8']['r_sigma']:.2f}",
            flush=True,
        )

    res["seconds"] = time.time() - t0
    _save_json(res, Path(outdir) / "exp1_selftest.json")
    return res


# ----------------------------------------------------------------------
# Experiment 2: 30 Independent 2LPT mocks (2x2 + B1 + B3 + recon coverage)
# ----------------------------------------------------------------------

def run_exp2(outdir, fast=False):
    t0 = time.time()
    N_MOCK = 10 if fast else 30
    N_RECON = 4 if fast else 10
    print(f"\n=== EXP 2: {N_MOCK} Independent 2LPT Mocks (U-rad, U-pp, M-rad, M-pp, B1, B3) ===", flush=True)
    rng = np.random.default_rng(202)
    sv = _build_survey(rng)
    ran = sv.make_randoms(184000, rng)

    variants = ("U-rad", "U-pp", "M-rad", "M-pp")
    setups = {
        v: _setup_shared_geometry(
            sv, ran, SURVEY_CFG["k_max"], SURVEY_CFG["k_min_fit"], SURVEY_CFG["k_fit"],
            SURVEY_CFG["pad"], SURVEY_CFG["cell"], variant=v,
        )
        for v in variants
    }

    # Auxiliary 40 independent 2LPT mocks for Hartlap-corrected B1 covariance
    N_COV = 40
    b1_ops_wick = model.prepare_b1_operators(
        model.project_galaxies_to_sufficient(setups["M-pp"]["geom"]["d_r"], setups["M-pp"]["geom"]["e_r"], 61000.0, setups["M-pp"]["geom"]),
        n_bins=6,
    )
    Y_aux = np.empty((N_COV, len(b1_ops_wick["k_b"]) * 2), dtype=np.float64)
    print("[exp2] Generating 40 auxiliary 2LPT mocks for Hartlap B1 covariance...", flush=True)
    for j in range(N_COV):
        mk_aux = mocks.make_mock(SURVEY_CFG["mock"], sv, np.random.default_rng(9000 + j))
        suff_aux = _project_catalog(mk_aux["s"], sv, setups["M-pp"])
        Y_aux[j] = model.extract_b1_data_vector(suff_aux, b1_ops_wick)
    p_dim = Y_aux.shape[1]
    hartlap_infl = float((N_COV - 1.0) / (N_COV - p_dim - 2.0))
    cov_b1_hartlap = hartlap_infl * np.cov(Y_aux, rowvar=False)
    b1_ops_hartlap = model.prepare_b1_operators(
        model.project_galaxies_to_sufficient(setups["M-pp"]["geom"]["d_r"], setups["M-pp"]["geom"]["e_r"], 61000.0, setups["M-pp"]["geom"]),
        n_bins=6, cov_override=cov_b1_hartlap,
    )
    print(f"[exp2] Hartlap factor = {1.0 / hartlap_infl:.3f} (p={p_dim}, N_cov={N_COV})", flush=True)

    # Evaluation points and regular grid for r(k)
    ev = sv.sample_uniform_cone(8000, rng)
    dist_ev, in_hole_ev = sv.boundary_distance(ev)
    rhat_ev, _ = basis.los(ev, "radial", observer=sv.observer)

    emb_u = setups["U-rad"]["emb"]
    nx, ny, nz = 32, 32, 24
    gx = np.linspace(emb_u.origin[0] + 5.0, emb_u.origin[0] + emb_u.lengths[0] - 5.0, nx)
    gy = np.linspace(emb_u.origin[1] + 5.0, emb_u.origin[1] + emb_u.lengths[1] - 5.0, ny)
    gz = np.linspace(emb_u.origin[2] + 5.0, emb_u.origin[2] + emb_u.lengths[2] - 5.0, nz)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    grid_mask = sv.in_footprint(grid_pts, include_holes=False).reshape(nx, ny, nz)
    rhat_grid, _ = basis.los(grid_pts, "radial", observer=sv.observer)
    box_len = np.array([gx[-1] - gx[0], gy[-1] - gy[0], gz[-1] - gz[0]]) * (np.array([nx, ny, nz]) / np.array([nx - 1, ny - 1, nz - 1]))
    k_edges_rk = np.array([0.016, 0.030, 0.045, 0.060, 0.075])

    draws_by_v = {v: [] for v in variants}
    draws_b1_wick, draws_b1_hartlap = [], []
    truth_rows = {"om": [], "b1s8": [], "beffs8": [], "fs8": []}
    recon_accum = {m: [] for m in ("U-rad", "U-pp", "M-pp", "B3-FFT")}
    rk_accum = {m: [] for m in ("U-rad", "U-pp", "M-pp", "B3-FFT")}

    for i in range(N_MOCK):
        mk = mocks.make_mock(SURVEY_CFG["mock"], sv, np.random.default_rng(2000 + i))
        gal = mk["s"]
        b_eff = mocks.effective_bias(mk["x_all"], mk["dk"], SURVEY_CFG["mock"]["N"], SURVEY_CFG["mock"]["L"])
        tr = mk["truth"]
        beffs8 = b_eff * tr["s8"] * tr["D"]
        truth_rows["om"].append(tr["om"])
        truth_rows["b1s8"].append(tr["b1s8"])
        truth_rows["beffs8"].append(beffs8)
        truth_rows["fs8"].append(tr["fs8"])

        suffs = {}
        imhs = {}
        for v in variants:
            suff = _project_catalog(gal, sv, setups[v])
            suffs[v] = suff
            vi = model.run_vi(suff, compute_mode=False)
            imh = model.run_imh(suff, vi_res=vi, n_proposals=1400, burn_in=200, seed=3000 + 10 * i + variants.index(v))
            imhs[v] = imh
            draws_by_v[v].append(imh)

        b1_w = model.run_b1_nuts(suffs["M-pp"], b1_ops=b1_ops_wick, warmup=250, samples=300, seed=4000 + i)
        b1_h = model.run_b1_nuts(suffs["M-pp"], b1_ops=b1_ops_hartlap, warmup=250, samples=300, seed=4500 + i)
        draws_b1_wick.append(b1_w)
        draws_b1_hartlap.append(b1_h)

        if i < N_RECON:
            f_true = tr["f"]
            true_psi_ev = f_true * mocks.true_displacement_at(
                ev, mk["dk"], SURVEY_CFG["mock"]["N"], SURVEY_CFG["mock"]["L"],
                SURVEY_CFG["k_max"], SURVEY_CFG["R_s"], k_min=SURVEY_CFG["k_min_rec"],
            )
            true_fu_ev = np.sum(true_psi_ev * rhat_ev.astype(np.float32), axis=1)
            true_psi_grid = (f_true * mocks.true_displacement_at(
                grid_pts, mk["dk"], SURVEY_CFG["mock"]["N"], SURVEY_CFG["mock"]["L"],
                SURVEY_CFG["k_max"], SURVEY_CFG["R_s"], k_min=SURVEY_CFG["k_min_rec"],
            )).reshape(nx, ny, nz, 3)

            # U-rad with full conditional Gaussian posterior field draws for coverage
            pf = model.sample_posterior_field(
                imhs["U-rad"], suffs["U-rad"], ev, rhat_ev, setups["U-rad"]["emb"],
                setups["U-rad"]["kvec"], np.random.default_rng(5000 + i), n_draws=32, n_theta=8,
            )
            recon_accum["U-rad"].append(
                diagnostics.boundary_recon_metrics(pf["fu_mean"], true_fu_ev, pf["fu_std"], dist_ev, in_hole_ev)
            )
            _, c1_urad = model.posterior_field_mode(
                float(np.mean(imhs["U-rad"]["om"])), float(np.mean(imhs["U-rad"]["bs8"])),
                float(np.mean(imhs["U-rad"]["fs8"])), suffs["U-rad"],
            )
            _, _, p_grid_u = basis.eval_reconstructed_fields(
                grid_pts, rhat_grid, setups["U-rad"]["emb"], setups["U-rad"]["kvec"], setups["U-rad"]["kmag"], c1_urad
            )
            rk_accum["U-rad"].append(
                diagnostics.displacement_rk((float(np.mean(imhs["U-rad"]["fs8"])) * p_grid_u).reshape(nx, ny, nz, 3),
                                            true_psi_grid, box_len, grid_mask, k_edges_rk)
            )

            for v in ("U-pp", "M-pp"):
                fs8_m = float(np.mean(imhs[v]["fs8"]))
                _, c1_m = model.posterior_field_mode(
                    float(np.mean(imhs[v]["om"])), float(np.mean(imhs[v]["bs8"])), fs8_m, suffs[v]
                )
                _, u_v, _ = basis.eval_reconstructed_fields(
                    ev, rhat_ev, setups[v]["emb"], setups[v]["kvec"], setups[v]["kmag"], c1_m
                )
                recon_accum[v].append(
                    diagnostics.boundary_recon_metrics(fs8_m * u_v, true_fu_ev, None, dist_ev, in_hole_ev)
                )
                _, _, pg = basis.eval_reconstructed_fields(
                    grid_pts, rhat_grid, setups[v]["emb"], setups[v]["kvec"], setups[v]["kmag"], c1_m
                )
                rk_accum[v].append(
                    diagnostics.displacement_rk((fs8_m * pg).reshape(nx, ny, nz, 3),
                                                true_psi_grid, box_len, grid_mask, k_edges_rk)
                )

            # B3 FFT Zel'dovich reconstruction
            _, psi_b3_ev, u_b3_ev = model.run_b3_zeldovich(
                gal, ran, ev, rhat_ev, SURVEY_CFG["mock"]["N"], SURVEY_CFG["mock"]["L"],
                SURVEY_CFG["R_s"], beffs8, tr["fs8"], SURVEY_CFG["k_max"], k_min=SURVEY_CFG["k_min_rec"],
            )
            recon_accum["B3-FFT"].append(
                diagnostics.boundary_recon_metrics(f_true * u_b3_ev, true_fu_ev, None, dist_ev, in_hole_ev)
            )
            _, psi_b3_g, _ = model.run_b3_zeldovich(
                gal, ran, grid_pts, rhat_grid, SURVEY_CFG["mock"]["N"], SURVEY_CFG["mock"]["L"],
                SURVEY_CFG["R_s"], beffs8, tr["fs8"], SURVEY_CFG["k_max"], k_min=SURVEY_CFG["k_min_rec"],
            )
            rk_accum["B3-FFT"].append(
                diagnostics.displacement_rk((f_true * psi_b3_g).reshape(nx, ny, nz, 3),
                                            true_psi_grid, box_len, grid_mask, k_edges_rk)
            )

        if (i + 1) % 10 == 0:
            print(f"[exp2] completed {i + 1}/{N_MOCK} mocks ({time.time() - t0:.1f}s)", flush=True)

    t_eval = {"om": truth_rows["om"], "bs8": truth_rows["beffs8"], "fs8": truth_rows["fs8"]}
    t_eval_b1 = {"om": truth_rows["om"], "bs8": truth_rows["b1s8"], "fs8": truth_rows["fs8"]}

    summary_cosmo = {v: _summarize_ensemble(draws_by_v[v], t_eval) for v in variants}
    summary_cosmo["B1-Wick"] = _summarize_ensemble(draws_b1_wick, t_eval)
    summary_cosmo["B1-Hartlap"] = _summarize_ensemble(draws_b1_hartlap, t_eval)
    summary_vs_b1 = {v: _summarize_ensemble(draws_by_v[v], t_eval_b1) for v in variants}

    # Aggregate recon boundary metrics & r(k)
    def _agg_recon(lst):
        keys = lst[0].keys()
        agg = {}
        for bk in keys:
            sub = [x[bk] for x in lst if bk in x and x[bk] is not None]
            agg[bk] = {
                m: float(np.mean([s[m] for s in sub]))
                for m in sub[0].keys() if m != "n"
            }
            agg[bk]["r_se"] = float(np.std([s["r"] for s in sub], ddof=1) / np.sqrt(len(sub)))
        return agg

    def _agg_rk(lst):
        k_vals = lst[0]["k"]
        r_mat = np.array([x["r"] for x in lst])
        return {
            "k": k_vals,
            "r_mean": np.mean(r_mat, axis=0).tolist(),
            "r_se": (np.std(r_mat, axis=0, ddof=1) / np.sqrt(len(lst))).tolist(),
        }

    out = {
        "protocol_commit": _git_hash(),
        "n_mock": N_MOCK,
        "n_recon": N_RECON,
        "truth_nominal": {
            "om": SURVEY_CFG["mock"]["om"],
            "fs8": float(truth_rows["fs8"][0]),
            "b1s8": float(truth_rows["b1s8"][0]),
            "mean_beffs8": float(np.mean(truth_rows["beffs8"])),
        },
        "cosmo_vs_beff": summary_cosmo,
        "cosmo_vs_b1": summary_vs_b1,
        "recon_boundary": {m: _agg_recon(recon_accum[m]) for m in recon_accum},
        "recon_rk": {m: _agg_rk(rk_accum[m]) for m in rk_accum},
        "hartlap_factor": 1.0 / hartlap_infl,
        "seconds": time.time() - t0,
    }
    _save_json(out, Path(outdir) / "exp2_fiducial_2lpt.json")
    return out


# ----------------------------------------------------------------------
# Experiment 3: Matched-prior SBC (100 linear-Cox + 200 independent 2LPT)
# ----------------------------------------------------------------------

def _run_sbc_suite(sv, setup, n_sbc, mode, out_path, seed_base):
    t0 = time.time()
    print(f"\n=== EXP 3 SBC ({mode}, N_SBC={n_sbc}) ===", flush=True)
    rng = np.random.default_rng(seed_base)
    z_eff = SURVEY_CFG["mock"]["z"]
    L_DRAW = 200  # thinned draws per mock for rank statistics

    oms = rng.uniform(*SBC_GR_BOUNDS["om"], size=n_sbc)
    s8s = rng.uniform(*SBC_GR_BOUNDS["s8"], size=n_sbc)
    b1s = rng.uniform(*SBC_GR_BOUNDS["b"], size=n_sbc)

    emb, kvec, kmag, geom = setup["emb"], setup["kvec"], setup["kmag"], setup["geom"]
    if mode == "linear_cox":
        cand = sv.make_randoms(480000, rng)
        rhat_c, r_c = basis.los(cand, "radial", observer=sv.observer)
        ar_c = geometry.alpha_over_r(setup["r_ran_true"], r_c)

    post_samples = {k: np.empty((n_sbc, L_DRAW), dtype=np.float64) for k in ("om", "s8", "b", "bs8", "fs8")}
    truths = {k: np.empty(n_sbc, dtype=np.float64) for k in ("om", "s8", "b", "bs8", "fs8")}
    draws_list = []

    for i in range(n_sbc):
        om_i, s8_i, b1_i = float(oms[i]), float(s8s[i]), float(b1s[i])
        dz_i = float(cosmo.growth_D(z_eff, om_i))
        fz_i = float(cosmo.growth_f(z_eff, om_i))
        bs8_i, fs8_i = b1_i * s8_i * dz_i, fz_i * s8_i * dz_i

        if mode == "linear_cox":
            a1 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), om_i, emb.volume, 0.0))
            c1 = rng.standard_normal(2 * len(kmag)) * np.concatenate([a1, a1])
            delta = basis.eval_kaiser_field(cand, emb, kvec, kmag, rhat_c, ar_c, c1, bs8_i, fs8_i)
            gal = mocks.sample_cox_catalog(cand, delta, np.zeros(len(cand)), rng, n_target=61000.0, link="linear")
            b_truth_i = b1_i
        else:
            cfg_i = dict(SURVEY_CFG["mock"], om=om_i, s8=s8_i, b1=b1_i)
            mk = mocks.make_mock(cfg_i, sv, np.random.default_rng(seed_base + 1000 + i))
            gal = mk["s"]
            b_truth_i = b1_i

        truths["om"][i] = om_i
        truths["s8"][i] = s8_i
        truths["b"][i] = b_truth_i
        truths["bs8"][i] = b_truth_i * s8_i * dz_i
        truths["fs8"][i] = fs8_i

        suff = _project_catalog(gal, sv, setup)
        vi = model.run_vi(suff, compute_mode=False, gr_fixed=True, z_eff=z_eff, bounds=SBC_GR_BOUNDS)
        imh = model.run_imh(
            suff, vi_res=vi, n_proposals=1400, burn_in=200, seed=seed_base + 5000 + i,
            gr_fixed=True, z_eff=z_eff, bounds=SBC_GR_BOUNDS,
        )
        draws_list.append(imh)
        idx_th = np.linspace(0, len(imh["om"]) - 1, L_DRAW, dtype=int)
        for k in post_samples:
            post_samples[k][i] = imh[k][idx_th]

        if (i + 1) % 25 == 0:
            print(f"[exp3:{mode}] {i + 1}/{n_sbc} done ({time.time() - t0:.1f}s)", flush=True)

    ens = _summarize_ensemble(draws_list, truths)
    ecdf = {}
    ranks_out = {}
    for k in post_samples:
        rk = diagnostics.sbc_ranks(post_samples[k], truths[k], seed=10)
        ranks_out[k] = rk["ranks"].tolist()
        ecdf[k] = diagnostics.sailynoja_ecdf_bands(rk["ranks"], L_DRAW, alpha=0.05, n_mc=4000, seed=11)
        print(
            f"[exp3:{mode}:{k:3s}] p_ecdf={ecdf[k]['p_value']:.4f} | cov68={ens[k]['cov68']:.2f} "
            f"cov95={ens[k]['cov95']:.2f} | bias/sig={ens[k]['bias_over_sigma']:+.2f} | r_sig={ens[k]['r_sigma']:.2f}",
            flush=True,
        )

    out = {
        "protocol_commit": _git_hash(),
        "mode": mode,
        "n_sbc": n_sbc,
        "n_draws_per_rank": L_DRAW,
        "bounds": SBC_GR_BOUNDS,
        "metrics": ens,
        "ecdf": ecdf,
        "ranks": ranks_out,
        "seconds": time.time() - t0,
    }
    _save_json(out, out_path)
    return out


def run_exp3(outdir, fast=False):
    rng = np.random.default_rng(303)
    sv = _build_survey(rng)
    ran = sv.make_randoms(184000, rng)
    setup = _setup_shared_geometry(
        sv, ran, SURVEY_CFG["k_max"], SURVEY_CFG["k_min_fit"], SURVEY_CFG["k_fit"],
        SURVEY_CFG["pad"], SURVEY_CFG["cell"], variant="U-rad",
    )
    n_self = 40 if fast else 100
    n_2lpt = 40 if fast else 200
    res_self = _run_sbc_suite(sv, setup, n_self, "linear_cox", Path(outdir) / "exp3_sbc_selftest.json", 6000)
    res_2lpt = _run_sbc_suite(sv, setup, n_2lpt, "2lpt_wiggle", Path(outdir) / "exp3_sbc_2lpt.json", 7000)
    return {"selftest": res_self, "2lpt": res_2lpt}


# ----------------------------------------------------------------------
# Experiment 4: Robustness ablations (rand_ratio, k_max, pad, beta_fid)
# ----------------------------------------------------------------------

def run_exp4(outdir, fast=False):
    t0 = time.time()
    N_ROB = 5 if fast else 10
    print(f"\n=== EXP 4: Robustness Ablations ({N_ROB} fiducial 2LPT mocks) ===", flush=True)
    rng = np.random.default_rng(404)
    sv = _build_survey(rng)
    ran_6x = sv.make_randoms(368000, rng)
    ran_3x = ran_6x[:184000]

    mocks_10 = [mocks.make_mock(SURVEY_CFG["mock"], sv, np.random.default_rng(2000 + i)) for i in range(N_ROB)]
    truths_vec = {
        "om": [m["truth"]["om"] for m in mocks_10],
        "bs8": [
            mocks.effective_bias(m["x_all"], m["dk"], SURVEY_CFG["mock"]["N"], SURVEY_CFG["mock"]["L"])
            * m["truth"]["s8"] * m["truth"]["D"]
            for m in mocks_10
        ],
        "fs8": [m["truth"]["fs8"] for m in mocks_10],
    }

    configs = [
        ("baseline_k0.070_3x", ran_3x, 0.070, 0.78 * 0.070, 50.0, 0.35),
        ("rand_6x", ran_6x, 0.070, 0.78 * 0.070, 50.0, 0.35),
        ("kmax_0.060", ran_3x, 0.060, 0.78 * 0.060, 50.0, 0.35),
        ("kmax_0.085", ran_3x, 0.085, 0.78 * 0.085, 50.0, 0.35),
        ("pad_30", ran_3x, 0.070, 0.78 * 0.070, 30.0, 0.35),
        ("pad_80", ran_3x, 0.070, 0.78 * 0.070, 80.0, 0.35),
        ("beta_0.20", ran_3x, 0.070, 0.78 * 0.070, 50.0, 0.20),
        ("beta_0.50", ran_3x, 0.070, 0.78 * 0.070, 50.0, 0.50),
    ]

    results = {"protocol_commit": _git_hash(), "n_mocks": N_ROB, "cases": {}}
    for label, ran_use, kmx, kft, pad_v, bfid in configs:
        setup = _setup_shared_geometry(sv, ran_use, kmx, SURVEY_CFG["k_min_fit"], kft, pad_v, SURVEY_CFG["cell"], "U-rad", bfid)
        draws = []
        for i, mk in enumerate(mocks_10):
            suff = _project_catalog(mk["s"], sv, setup)
            vi = model.run_vi(suff, compute_mode=False)
            draws.append(model.run_imh(suff, vi_res=vi, n_proposals=1400, burn_in=200, seed=8000 + i))
        summ = _summarize_ensemble(draws, truths_vec)
        summ["K_slepian"] = int(setup["geom"]["K_slepian"])
        results["cases"][label] = summ
        print(
            f"[exp4:{label:18s}] K={summ['K_slepian']:3d} | "
            f"fs8={np.mean([np.mean(d['fs8']) for d in draws]):.3f} (sig={summ['fs8']['mean_std']:.3f}, bias={summ['fs8']['bias_over_sigma']:+.2f}sig) | "
            f"bs8 sig={summ['bs8']['mean_std']:.3f}",
            flush=True,
        )

    results["seconds"] = time.time() - t0
    _save_json(results, Path(outdir) / "exp4_robustness.json")
    return results


# ----------------------------------------------------------------------
# Experiment 5: Real DESI DR1 LRG NGC Sub-volumes
# ----------------------------------------------------------------------

def run_exp5(outdir):
    t0 = time.time()
    print("\n=== EXP 5: Unblinded DESI DR1 LRG NGC Analysis ===", flush=True)
    dat_path = desi.ensure_desi_data("data")

    ran_paths = desi.ensure_desi_randoms("data", indices=(0,))
    dat_cat = desi.load_desi_catalog(dat_path, z_min=0.40, z_max=0.60)
    ran_cats = [desi.load_desi_catalog(p, z_min=0.40, z_max=0.60) for p in ran_paths]

    def _merge_cats(cats):
        if len(cats) == 1:
            return cats[0]
        return {k: np.concatenate([c[k] for c in cats], axis=0) for k in cats[0]}

    ran_cat = _merge_cats(ran_cats)
    # Check random/galaxy ratio across patches; fetch file 1 if any patch has < 3x randoms
    min_ratio = np.inf
    for name, spec in desi.PREREGISTERED_PATCHES.items():
        mg = ((dat_cat["ra"] >= spec["ra_min"]) & (dat_cat["ra"] < spec["ra_max"])
              & (dat_cat["dec"] >= spec["dec_min"]) & (dat_cat["dec"] < spec["dec_max"]))
        mr = ((ran_cat["ra"] >= spec["ra_min"]) & (ran_cat["ra"] < spec["ra_max"])
              & (ran_cat["dec"] >= spec["dec_min"]) & (ran_cat["dec"] < spec["dec_max"]))
        ratio = float(np.sum(mr)) / max(int(np.sum(mg)), 1)
        min_ratio = min(min_ratio, ratio)
        print(f"[desi] {name}: N_g={int(np.sum(mg))}, N_r={int(np.sum(mr))} (ratio={ratio:.2f})", flush=True)

    if min_ratio < 3.0:
        print("[desi] ratio < 3.0 with random file 0 alone; downloading random file 1...", flush=True)
        ran_paths = desi.ensure_desi_randoms("data", indices=(0, 1))
        ran_cats = [desi.load_desi_catalog(p, z_min=0.40, z_max=0.60) for p in ran_paths]
        ran_cat = _merge_cats(ran_cats)

    patch_results = {}
    for pidx, (name, spec) in enumerate(desi.PREREGISTERED_PATCHES.items()):
        pdata = desi.build_desi_patch_data(
            dat_cat, ran_cat, spec, k_max=0.070, k_min_fit=0.016, k_fit=0.055, pad=50.0, R_s=10.0,
        )
        pres = desi.run_desi_patch(pdata, warmup=300, samples=400, num_chains=4, seed=9100 + 10 * pidx)
        patch_results[name] = pres
        uf = pres["unbinned_free"]
        ug = pres["unbinned_gr"]
        print(
            f"[desi:{name}] N_g={pres['n_gal']}, N_r={pres['n_ran']}, z_eff={pres['z_eff']:.3f}, K={pres['K_slepian']} | "
            f"free: fs8={uf['fs8']['mean']:.3f}+-{uf['fs8']['std']:.3f}, bs8={uf['bs8']['mean']:.3f}+-{uf['bs8']['std']:.3f}, "
            f"om={uf['om']['mean']:.3f}+-{uf['om']['std']:.3f} | "
            f"GR: fs8={ug['fs8']['mean']:.3f}+-{ug['fs8']['std']:.3f}",
            flush=True,
        )

    names = list(desi.PREREGISTERED_PATCHES.keys())
    cons_free = diagnostics.interpatch_consistency(
        [[patch_results[n]["unbinned_free"][k]["mean"] for k in ("om", "bs8", "fs8")] for n in names],
        [patch_results[n]["unbinned_free"]["cov"] for n in names],
    )
    cons_gr = diagnostics.interpatch_consistency(
        [[patch_results[n]["unbinned_gr"][k]["mean"] for k in ("om", "s8", "b")] for n in names],
        [np.asarray(patch_results[n]["unbinned_gr"]["cov"], dtype=np.float64)[:3, :3] for n in names],
    )
    cons_b1 = diagnostics.interpatch_consistency(
        [[patch_results[n]["b1_free"][k]["mean"] for k in ("om", "bs8", "fs8")] for n in names],
        [patch_results[n]["b1_free"]["cov"] for n in names],
    )
    print(
        f"[desi:consistency] free chi2={cons_free['chi2']:.2f}/{cons_free['dof']} (p={cons_free['p_value']:.3f}) | "
        f"GR chi2={cons_gr['chi2']:.2f}/{cons_gr['dof']} (p={cons_gr['p_value']:.3f})",
        flush=True,
    )

    out = {
        "protocol_commit": _git_hash(),
        "k_max": 0.070,
        "k_min_fit": 0.016,
        "k_fit": 0.055,
        "patches": patch_results,
        "consistency_free": cons_free,
        "consistency_gr": cons_gr,
        "consistency_b1_free": cons_b1,
        "seconds": time.time() - t0,
    }
    _save_json(out, Path(outdir) / "exp5_desi_lrg.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=["1", "2", "3", "4", "5", "all"])
    ap.add_argument("--outdir", default="outputs/lgcp_rsd")
    ap.add_argument("--fast", action="store_true", help="Reduced mock counts for quick CPU smoke test")
    args = ap.parse_args()

    if args.exp in ("1", "all"):
        run_exp1(args.outdir, fast=args.fast)
    if args.exp in ("2", "all"):
        run_exp2(args.outdir, fast=args.fast)
    if args.exp in ("3", "all"):
        run_exp3(args.outdir, fast=args.fast)
    if args.exp in ("4", "all"):
        run_exp4(args.outdir, fast=args.fast)
    if args.exp in ("5", "all"):
        run_exp5(args.outdir)


if __name__ == "__main__":
    main()
