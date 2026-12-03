"""Full astrostatistics experimental and validation suite for Route B (`lgcp_rsd`, Protocol v2).

Experiments
-----------
1. `exp1_selftest.json`       : 40 linear-Cox + 40 LGCP self-consistency draws (certified IMH/NUTS)
2. `exp2_fiducial_2lpt.json`  : N=100 (default v2) independent 2LPT+b2+FoG+BAO mocks across 2x2
                                (U-rad, U-pp, M-rad, M-pp), B1 (Wick + Hartlap), B3 FFT recon,
                                per-mock arrays, paired bootstrap/Wilcoxon tests + Holm correction,
                                PSIS-khat certification, r(k), and Wilson-CI boundary coverage
3. `exp3_sbc_*.json`          : Matched-prior SBC (100 linear-Cox + 200 independent 2LPT mocks)
                                with PSIS-khat fallback + 30-mock random NUTS rank audit
3b.`exp3_sbc_truncation.json` : Two-arm test of the b*sigma_8 zero-truncation hypothesis:
                                Arm A (low-variance prior, P(1+delta<0)<1e-3) and
                                Arm B (Stein's lemma analytical attenuation correction in model)
4. `exp4_robustness.json`     : Sensitivity to rand_ratio (3x vs 6x), k_max, padding, beta_fid
5a.`exp5_ric_validation.json` : Validation of Radial Integral Constraint (B=1, 10, 15 shells)
                                on N=30 fiducial 2LPT mocks with shuffled-redshift randoms
5b.`exp5_desi_mocks.json`     : 50 independent 2LPT mocks per DESI patch with real DR1 footprint,
                                n(z), WEIGHT*WEIGHT_FKP, and shuffled randoms (+ Hartlap B1 cov)
5. `exp5_desi_lrg.json`       : DESI DR1 LRG NGC with RIC + joint multi-patch NUTS (single prior)
                                + B1-Hartlap + non-Gaussian inter-patch & prior-boundary checks
                                + legacy B=1 comparison
6. `exp6_scaling.json`        : Computational cost & scaling benchmark (N_r, M, K, k_max -> 0.20)
"""

import argparse
import gc
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import ks_2samp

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
# Arm A low-variance bounds so pointwise sigma_delta <= 0.28 and P(1 + delta < 0) < 1e-3
SBC_LOWVAR_BOUNDS = {"om": (0.15, 0.50), "s8": (0.35, 0.55), "b": (0.80, 1.25)}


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


def _setup_shared_geometry(
    sv, ran, k_max, k_min_fit, k_fit, pad, cell, variant="U-rad", beta_fid=0.35, n_ric_shells=1,
):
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
    shell_edges = basis.make_radial_shell_edges(r_r, n_ric_shells, weights=wr)
    if shell_edges is not None:
        d_r, e_r, M_DD, M_DE, M_EE, ric_info = basis.accumulate_random_moments(
            cr, wr, emb, kvec, kmag, rhat_r, ar_r, r=r_r, shell_edges=shell_edges
        )
    else:
        d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(cr, wr, emb, kvec, kmag, rhat_r, ar_r)
        ric_info = None

    geom = model.precompute_random_geometry(
        d_r=d_r, e_r=e_r, M_DD=M_DD, M_DE=M_DE, M_EE=M_EE, nr_w=float(np.sum(wr)),
        kvec=kvec, kmag=kmag, axis=sv.axis, volume=emb.volume, f_vol=float(sv.volume() / emb.volume),
        k_max=k_max, k_min_fit=k_min_fit, k_fit=k_fit, beta_fid=beta_fid,
        R_s=SURVEY_CFG["R_s"], k_min_rec=SURVEY_CFG["k_min_rec"], ric_info=ric_info,
    )
    return {
        "emb": emb,
        "kvec": kvec,
        "kmag": kmag,
        "r_ran_true": r_ran_true,
        "los_mode": los_mode,
        "is_mesh": is_mesh,
        "cell": cell,
        "shell_edges": shell_edges,
        "n_ric_shells": int(n_ric_shells),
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
    shell_edges = setup.get("shell_edges", None)
    if shell_edges is not None:
        d_g, e_g, gal_ric = basis.accumulate_catalog_vectors(
            cg, wg, emb, setup["kvec"], setup["kmag"], rhat_g, ar_g, r=r_g, shell_edges=shell_edges
        )
    else:
        d_g, e_g = basis.accumulate_catalog_vectors(cg, wg, emb, setup["kvec"], setup["kmag"], rhat_g, ar_g)
        gal_ric = None
    return model.project_galaxies_to_sufficient(d_g, e_g, float(np.sum(wg)), setup["geom"], gal_ric=gal_ric)


def _summarize_ensemble(draws_list, truths_dict, return_per_mock=False):
    out = {}
    for k, t_arr in truths_dict.items():
        means = [float(np.mean(d[k])) for d in draws_list]
        stds = [float(np.std(d[k])) for d in draws_list]
        samps = [np.asarray(d[k], dtype=np.float64) for d in draws_list]
        out[k] = diagnostics.ensemble_metrics(
            means, stds, t_arr, samples_list=samps, return_per_mock=return_per_mock
        )
    out["sampler_cert"] = diagnostics.summarize_sampler_certification(draws_list)
    return out


def _save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
    print(f"[saved] {path}", flush=True)


def _ckpt_path(outdir, tag):
    return Path(outdir) / "checkpoints" / f"{tag}.pkl"


def _save_ckpt(obj, outdir, tag):
    p = _ckpt_path(outdir, tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(p)


def _load_ckpt(outdir, tag):
    p = _ckpt_path(outdir, tag)
    if p.exists():
        with open(p, "rb") as fh:
            return pickle.load(fh)
    return None


def _load_desi_catalogs():
    dat_path = desi.ensure_desi_data("data")
    ran_paths = desi.ensure_desi_randoms("data", indices=(0,))
    dat_cat = desi.load_desi_catalog(dat_path, z_min=0.40, z_max=0.60)
    ran_cats = [desi.load_desi_catalog(p, z_min=0.40, z_max=0.60) for p in ran_paths]

    def _merge(cats):
        if len(cats) == 1:
            return cats[0]
        return {k: np.concatenate([c[k] for c in cats], axis=0) for k in cats[0]}

    ran_cat = _merge(ran_cats)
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
        ran_cat = _merge(ran_cats)
    return dat_cat, ran_cat


# ----------------------------------------------------------------------
# Experiment 1: Self-consistency on linear-Cox and LGCP forward draws
# ----------------------------------------------------------------------

def run_exp1(outdir, fast=False, sampler="auto"):
    t0 = time.time()
    n_sim = 15 if fast else 40
    print(f"\n=== EXP 1: Self-Consistency ({n_sim} linear-Cox + {n_sim} LGCP, sampler={sampler}) ===", flush=True)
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
        "sampler": sampler,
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
            post = model.run_posterior(suff, vi_res=vi, sampler=sampler, seed=500 + i)
            draws.append(post)
            if "_is_ess" in post:
                ess_list.append(post["_is_ess"])
            if "_accept_rate" in post:
                acc_list.append(post["_accept_rate"])
            if i < (1 if fast else 3):
                s_n = model.run_nuts(suff, vi_res=vi, warmup=250, samples=300, num_chains=4, seed=600 + i, compute_mode=False)
                nuts_list.append({
                    "sim": i,
                    "rhat": s_n["_rhat"],
                    "ess": s_n["_ess"],
                    "divergences": s_n["_diverging"],
                    "post_sampler": post.get("_sampler", "imh"),
                    "post_psis_khat": post.get("_imh_khat", post.get("_psis_khat", None)),
                    "nuts_means": {k: float(np.mean(s_n[k])) for k in ("om", "bs8", "fs8")},
                    "nuts_stds": {k: float(np.std(s_n[k])) for k in ("om", "bs8", "fs8")},
                    "post_means": {k: float(np.mean(post[k])) for k in ("om", "bs8", "fs8")},
                    "post_stds": {k: float(np.std(post[k])) for k in ("om", "bs8", "fs8")},
                })
        summary = _summarize_ensemble(draws, truths_vec, return_per_mock=True)
        summary["mean_is_ess"] = float(np.mean(ess_list)) if ess_list else None
        summary["mean_accept_rate"] = float(np.mean(acc_list)) if acc_list else None
        res["variants"][name] = summary
        res["nuts_checks"][name] = nuts_list
        cert = summary["sampler_cert"]
        print(
            f"[exp1:{name}] om bias={summary['om']['bias_over_sigma']:+.2f}sig r_sig={summary['om']['r_sigma']:.2f} | "
            f"fs8 bias={summary['fs8']['bias_over_sigma']:+.2f}sig r_sig={summary['fs8']['r_sigma']:.2f} | "
            f"khat<0.5:{cert['n_khat_lt_05']}/{cert['n_total']} fb={cert['n_fallback']}",
            flush=True,
        )

    res["seconds"] = time.time() - t0
    _save_json(res, Path(outdir) / "exp1_selftest.json")
    return res


# ----------------------------------------------------------------------
# Experiment 2: N=100 Independent 2LPT mocks (2x2 + B1 + B3 + paired tests)
# ----------------------------------------------------------------------

def run_exp2(outdir, fast=False, n_mock=None, sampler="auto", resume=True):
    t0 = time.time()
    N_MOCK = (10 if fast else 60) if n_mock is None else int(n_mock)
    N_RECON = min(N_MOCK, 4 if fast else 20)
    print(f"\n=== EXP 2: {N_MOCK} Independent 2LPT Mocks (2x2 + B1 + B3, sampler={sampler}) ===", flush=True)
    variants = ("U-rad", "U-pp", "M-rad", "M-pp")
    N_COV = 20 if fast else 40
    ckpt_tag = f"exp2_n{N_MOCK}_{sampler}"
    ck = _load_ckpt(outdir, ckpt_tag) if resume else None
    if ck is not None:
        start_i = int(ck["next_i"])
        draws_by_v = ck["draws_by_v"]
        draws_b1_wick = ck["draws_b1_wick"]
        draws_b1_hartlap = ck["draws_b1_hartlap"]
        truth_rows = ck["truth_rows"]
        recon_accum = ck["recon_accum"]
        rk_accum = ck["rk_accum"]
        hartlap_infl = float(ck.get("hartlap_infl", (N_COV - 1.0) / max(N_COV - 12 - 2.0, 1.0)))
        print(f"[exp2] Resuming from checkpoint at mock {start_i}/{N_MOCK}", flush=True)
    else:
        start_i = 0
        draws_by_v = {v: [] for v in variants}
        draws_b1_wick, draws_b1_hartlap = [], []
        truth_rows = {"om": [], "b1s8": [], "beffs8": [], "fs8": []}
        recon_accum = {m: [] for m in ("U-rad", "U-pp", "M-pp", "B3-FFT")}
        rk_accum = {m: [] for m in ("U-rad", "U-pp", "M-pp", "B3-FFT")}

    if start_i < N_MOCK:
        rng = np.random.default_rng(202)
        sv = _build_survey(rng)
        ran = sv.make_randoms(184000, rng)
        setups = {
            v: _setup_shared_geometry(
                sv, ran, SURVEY_CFG["k_max"], SURVEY_CFG["k_min_fit"], SURVEY_CFG["k_fit"],
                SURVEY_CFG["pad"], SURVEY_CFG["cell"], variant=v,
            )
            for v in variants
        }

        # Auxiliary independent 2LPT mocks for Hartlap-corrected B1 covariance
        b1_ops_wick = model.prepare_b1_operators(
            model.project_galaxies_to_sufficient(setups["M-pp"]["geom"]["d_r"], setups["M-pp"]["geom"]["e_r"], 61000.0, setups["M-pp"]["geom"]),
            n_bins=6,
        )
        Y_aux = np.empty((N_COV, len(b1_ops_wick["k_b"]) * 2), dtype=np.float64)
        print(f"[exp2] Generating {N_COV} auxiliary 2LPT mocks for Hartlap B1 covariance...", flush=True)
        for j in range(N_COV):
            mk_aux = mocks.make_mock(SURVEY_CFG["mock"], sv, np.random.default_rng(9000 + j))
            suff_aux = _project_catalog(mk_aux["s"], sv, setups["M-pp"])
            Y_aux[j] = model.extract_b1_data_vector(suff_aux, b1_ops_wick)
        p_dim = Y_aux.shape[1]
        hartlap_infl = float((N_COV - 1.0) / max(N_COV - p_dim - 2.0, 1.0))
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

    for i in range(start_i, N_MOCK):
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
        posts = {}
        for v in variants:
            suff = _project_catalog(gal, sv, setups[v])
            suffs[v] = suff
            vi = model.run_vi(suff, compute_mode=False)
            post = model.run_posterior(
                suff, vi_res=vi, sampler=sampler, seed=3000 + 10 * i + variants.index(v),
            )
            posts[v] = post
            draws_by_v[v].append(post)

        b1_w = model.run_b1_posterior(suffs["M-pp"], b1_ops=b1_ops_wick, sampler=sampler, seed=4000 + i)
        b1_h = model.run_b1_posterior(suffs["M-pp"], b1_ops=b1_ops_hartlap, sampler=sampler, seed=4500 + i)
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

            pf = model.sample_posterior_field(
                posts["U-rad"], suffs["U-rad"], ev, rhat_ev, setups["U-rad"]["emb"],
                setups["U-rad"]["kvec"], np.random.default_rng(5000 + i), n_draws=32, n_theta=8,
            )
            recon_accum["U-rad"].append(
                diagnostics.boundary_recon_metrics(pf["fu_mean"], true_fu_ev, pf["fu_std"], dist_ev, in_hole_ev)
            )
            _, c1_urad = model.posterior_field_mode(
                float(np.mean(posts["U-rad"]["om"])), float(np.mean(posts["U-rad"]["bs8"])),
                float(np.mean(posts["U-rad"]["fs8"])), suffs["U-rad"],
            )
            _, _, p_grid_u = basis.eval_reconstructed_fields(
                grid_pts, rhat_grid, setups["U-rad"]["emb"], setups["U-rad"]["kvec"], setups["U-rad"]["kmag"], c1_urad
            )
            rk_accum["U-rad"].append(
                diagnostics.displacement_rk((float(np.mean(posts["U-rad"]["fs8"])) * p_grid_u).reshape(nx, ny, nz, 3),
                                            true_psi_grid, box_len, grid_mask, k_edges_rk)
            )

            for v in ("U-pp", "M-pp"):
                fs8_m = float(np.mean(posts[v]["fs8"]))
                _, c1_m = model.posterior_field_mode(
                    float(np.mean(posts[v]["om"])), float(np.mean(posts[v]["bs8"])), fs8_m, suffs[v]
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

        if (i + 1) % 10 == 0 or (i + 1) == N_MOCK:
            if resume:
                _save_ckpt({
                    "next_i": i + 1,
                    "draws_by_v": draws_by_v,
                    "draws_b1_wick": draws_b1_wick,
                    "draws_b1_hartlap": draws_b1_hartlap,
                    "truth_rows": truth_rows,
                    "recon_accum": recon_accum,
                    "rk_accum": rk_accum,
                    "hartlap_infl": hartlap_infl,
                }, outdir, ckpt_tag)
            print(f"[exp2] completed {i + 1}/{N_MOCK} mocks ({time.time() - t0:.1f}s)", flush=True)

    t_eval = {"om": truth_rows["om"], "bs8": truth_rows["beffs8"], "fs8": truth_rows["fs8"]}
    t_eval_b1 = {"om": truth_rows["om"], "bs8": truth_rows["b1s8"], "fs8": truth_rows["fs8"]}

    summary_cosmo = {v: _summarize_ensemble(draws_by_v[v], t_eval, return_per_mock=True) for v in variants}
    summary_cosmo["B1-Wick"] = _summarize_ensemble(draws_b1_wick, t_eval, return_per_mock=True)
    summary_cosmo["B1-Hartlap"] = _summarize_ensemble(draws_b1_hartlap, t_eval, return_per_mock=True)
    summary_vs_b1 = {v: _summarize_ensemble(draws_by_v[v], t_eval_b1, return_per_mock=False) for v in variants}

    # Paired statistical tests + Holm-Bonferroni over the 3 primary contrasts
    primary_pairs = [("U-rad", "U-pp"), ("M-rad", "M-pp"), ("U-rad", "M-rad")]
    secondary_pairs = [("U-rad", "B1-Hartlap"), ("U-rad", "B1-Wick"), ("U-rad", "M-pp")]
    paired_tests = {"primary": {}, "secondary": {}}
    for param in ("fs8", "bs8", "om"):
        p_raw_crps = []
        p_raw_ls = []
        p_raw_r = []
        p_keys = []
        for a, b in primary_pairs:
            key = f"{a}_vs_{b}"
            cmp_res = diagnostics.paired_method_comparison(
                summary_cosmo[a][param]["per_mock"], summary_cosmo[b][param]["per_mock"],
                n_boot=2000 if fast else 10000, seed=100,
            )
            paired_tests["primary"].setdefault(param, {})[key] = cmp_res
            p_keys.append(key)
            p_raw_crps.append(cmp_res["p_wilcoxon_crps"])
            p_raw_ls.append(cmp_res["p_wilcoxon_log_score"])
            p_raw_r.append(cmp_res["p_boot_r_sigma"])
        adj_crps = diagnostics.holm_bonferroni(p_raw_crps)
        adj_ls = diagnostics.holm_bonferroni(p_raw_ls)
        adj_r = diagnostics.holm_bonferroni(p_raw_r)
        for idx_k, key in enumerate(p_keys):
            paired_tests["primary"][param][key]["p_holm_crps"] = adj_crps[idx_k]
            paired_tests["primary"][param][key]["p_holm_log_score"] = adj_ls[idx_k]
            paired_tests["primary"][param][key]["p_holm_r_sigma"] = adj_r[idx_k]
        for a, b in secondary_pairs:
            key = f"{a}_vs_{b}"
            paired_tests["secondary"].setdefault(param, {})[key] = diagnostics.paired_method_comparison(
                summary_cosmo[a][param]["per_mock"], summary_cosmo[b][param]["per_mock"],
                n_boot=2000 if fast else 10000, seed=200,
            )

    # Print headline paired contrast for fs8
    for a, b in primary_pairs:
        c = paired_tests["primary"]["fs8"][f"{a}_vs_{b}"]
        print(
            f"[exp2:paired fs8] {a} vs {b}: dCRPS={c['delta_crps']:+.4f} ({100*c['rel_crps']:+.1f}%, "
            f"CI=[{100*c['rel_crps_ci95'][0]:+.1f}%, {100*c['rel_crps_ci95'][1]:+.1f}%], "
            f"p_Holm={c['p_holm_crps']:.4g}) | dr_sig={c['delta_r_sigma']:+.3f} "
            f"CI=[{c['delta_r_sigma_ci95'][0]:+.3f}, {c['delta_r_sigma_ci95'][1]:+.3f}]",
            flush=True,
        )

    def _agg_recon(lst):
        keys = lst[0].keys()
        agg = {}
        for bk in keys:
            sub = [x[bk] for x in lst if bk in x and x[bk] is not None]
            agg[bk] = {}
            for m in sub[0].keys():
                if m == "n" or m.endswith("_ci95"):
                    continue
                vals = [s[m] for s in sub]
                agg[bk][m] = float(np.mean(vals))
                if m in ("r", "cov68", "cov95"):
                    agg[bk][f"{m}_se"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            if "cov68" in sub[0]:
                # Pooled binomial Wilson CI across mocks + mock-to-mock SE
                tot_n = int(sum(s["n"] for s in sub))
                tot_k68 = int(round(sum(s["cov68"] * s["n"] for s in sub)))
                tot_k95 = int(round(sum(s["cov95"] * s["n"] for s in sub)))
                agg[bk]["cov68_wilson_ci95"] = diagnostics.wilson_ci(tot_k68, tot_n)
                agg[bk]["cov95_wilson_ci95"] = diagnostics.wilson_ci(tot_k95, tot_n)
        return agg

    def _agg_rk(lst):
        k_vals = lst[0]["k"]
        r_mat = np.array([x["r"] for x in lst])
        return {
            "k": k_vals,
            "r_mean": np.mean(r_mat, axis=0).tolist(),
            "r_se": (np.std(r_mat, axis=0, ddof=1) / np.sqrt(len(lst))).tolist() if len(lst) > 1 else [0.0] * len(k_vals),
        }

    out = {
        "protocol_commit": _git_hash(),
        "sampler": sampler,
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
        "paired_tests": paired_tests,
        "recon_boundary": {m: _agg_recon(recon_accum[m]) for m in recon_accum},
        "recon_rk": {m: _agg_rk(rk_accum[m]) for m in rk_accum},
        "hartlap_factor": 1.0 / hartlap_infl,
        "seconds": time.time() - t0,
    }
    _save_json(out, Path(outdir) / "exp2_fiducial_2lpt.json")
    return out


# ----------------------------------------------------------------------
# Experiment 3: Matched-prior SBC + PSIS fallback + 30-mock NUTS audit
# ----------------------------------------------------------------------

def _run_sbc_suite(
    sv, setup, n_sbc, mode, out_path, seed_base,
    bounds=None, sampler="auto", stein_correct=False, n_nuts_audit=0, resume=True,
):
    t0 = time.time()
    b_use = SBC_GR_BOUNDS if bounds is None else bounds
    print(
        f"\n=== EXP 3 SBC ({mode}, N_SBC={n_sbc}, sampler={sampler}, stein={stein_correct}, audit={n_nuts_audit}) ===",
        flush=True,
    )
    rng = np.random.default_rng(seed_base)
    z_eff = SURVEY_CFG["mock"]["z"]
    L_DRAW = 200

    oms = rng.uniform(*b_use["om"], size=n_sbc)
    s8s = rng.uniform(*b_use["s8"], size=n_sbc)
    b1s = rng.uniform(*b_use["b"], size=n_sbc)

    emb, kvec, kmag, geom = setup["emb"], setup["kvec"], setup["kmag"], setup["geom"]

    audit_indices = set()
    if n_nuts_audit > 0:
        audit_indices = set(rng.choice(n_sbc, size=min(int(n_nuts_audit), n_sbc), replace=False).tolist())

    outdir = Path(out_path).parent
    ckpt_tag = f"{Path(out_path).stem}_{mode}_n{n_sbc}_{sampler}_st{int(stein_correct)}"
    ck = _load_ckpt(outdir, ckpt_tag) if resume else None
    if ck is not None:
        start_i = int(ck["next_i"])
        post_samples = ck["post_samples"]
        truths = ck["truths"]
        draws_list = ck["draws_list"]
        audit_imh_samps = ck["audit_imh_samps"]
        audit_nuts_samps = ck["audit_nuts_samps"]
        audit_truths = ck["audit_truths"]
        sigma_deltas = ck["sigma_deltas"]
        clip_fracs = ck["clip_fracs"]
        print(f"[exp3:{mode}] Resuming from checkpoint at {start_i}/{n_sbc}", flush=True)
    else:
        start_i = 0
        post_samples = {k: np.empty((n_sbc, L_DRAW), dtype=np.float64) for k in ("om", "s8", "b", "bs8", "fs8")}
        truths = {k: np.empty(n_sbc, dtype=np.float64) for k in ("om", "s8", "b", "bs8", "fs8")}
        draws_list = []
        audit_imh_samps = {k: [] for k in ("om", "s8", "b", "bs8", "fs8")}
        audit_nuts_samps = {k: [] for k in ("om", "s8", "b", "bs8", "fs8")}
        audit_truths = {k: [] for k in ("om", "s8", "b", "bs8", "fs8")}
        sigma_deltas = []
        clip_fracs = []

    if mode == "linear_cox" and start_i < n_sbc:
        cand = sv.make_randoms(480000, rng)
        rhat_c, r_c = basis.los(cand, "radial", observer=sv.observer)
        ar_c = geometry.alpha_over_r(setup["r_ran_true"], r_c)

    for i in range(start_i, n_sbc):
        om_i, s8_i, b1_i = float(oms[i]), float(s8s[i]), float(b1s[i])
        dz_i = float(cosmo.growth_D(z_eff, om_i))
        fz_i = float(cosmo.growth_f(z_eff, om_i))
        bs8_i, fs8_i = b1_i * s8_i * dz_i, fz_i * s8_i * dz_i

        if mode == "linear_cox":
            rng_cat = np.random.default_rng(seed_base + 1000 + i)
            a1 = np.asarray(model.unit_coeff_amplitude(jnp.asarray(kmag), om_i, emb.volume, 0.0))
            c1 = rng_cat.standard_normal(2 * len(kmag)) * np.concatenate([a1, a1])
            delta = basis.eval_kaiser_field(cand, emb, kvec, kmag, rhat_c, ar_c, c1, bs8_i, fs8_i)
            sigma_deltas.append(float(np.std(delta)))
            clip_fracs.append(float(np.mean(1.0 + delta < 0.0)))
            gal = mocks.sample_cox_catalog(cand, delta, np.zeros(len(cand)), rng_cat, n_target=61000.0, link="linear")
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
        vi = model.run_vi(suff, compute_mode=False, gr_fixed=True, z_eff=z_eff, bounds=b_use, stein_correct=stein_correct)
        post = model.run_posterior(
            suff, vi_res=vi, sampler=sampler, seed=seed_base + 5000 + i,
            gr_fixed=True, z_eff=z_eff, bounds=b_use, stein_correct=stein_correct,
        )
        draws_list.append(post)
        idx_th = np.linspace(0, len(post["om"]) - 1, L_DRAW, dtype=int)
        for k in post_samples:
            post_samples[k][i] = post[k][idx_th]

        if i in audit_indices:
            s_n = model.run_nuts(
                suff, vi_res=vi, warmup=250, samples=300, num_chains=2, seed=seed_base + 90000 + i,
                gr_fixed=True, z_eff=z_eff, bounds=b_use, compute_mode=False, stein_correct=stein_correct,
            )
            idx_n = np.linspace(0, len(s_n["om"]) - 1, L_DRAW, dtype=int)
            for k in audit_nuts_samps:
                audit_imh_samps[k].append(post[k][idx_th])
                audit_nuts_samps[k].append(s_n[k][idx_n])
                audit_truths[k].append(truths[k][i])

        if (i + 1) % 10 == 0 or (i + 1) == n_sbc:
            if resume:
                _save_ckpt({
                    "next_i": i + 1,
                    "post_samples": post_samples,
                    "truths": truths,
                    "draws_list": draws_list,
                    "audit_imh_samps": audit_imh_samps,
                    "audit_nuts_samps": audit_nuts_samps,
                    "audit_truths": audit_truths,
                    "sigma_deltas": sigma_deltas,
                    "clip_fracs": clip_fracs,
                }, outdir, ckpt_tag)
        if (i + 1) % 25 == 0 or (i + 1) == n_sbc:
            gc.collect()
            jax.clear_caches()
            print(f"[exp3:{mode}] {i + 1}/{n_sbc} done ({time.time() - t0:.1f}s)", flush=True)

    ens = _summarize_ensemble(draws_list, truths, return_per_mock=False)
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

    nuts_audit = None
    if audit_indices:
        nuts_audit = {"n_audit": len(audit_indices), "params": {}}
        for k in audit_nuts_samps:
            imh_arr = np.asarray(audit_imh_samps[k])
            nut_arr = np.asarray(audit_nuts_samps[k])
            tr_arr = np.asarray(audit_truths[k])
            rk_imh = diagnostics.sbc_ranks(imh_arr, tr_arr, seed=12)["ranks"]
            rk_nut = diagnostics.sbc_ranks(nut_arr, tr_arr, seed=13)["ranks"]
            ks_stat, ks_p = ks_2samp(rk_imh, rk_nut)
            mean_diff_sig = float(
                np.mean(np.abs(np.mean(imh_arr, axis=1) - np.mean(nut_arr, axis=1)) / np.maximum(np.std(nut_arr, axis=1), 1e-12))
            )
            nuts_audit["params"][k] = {
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "mean_abs_diff_sigma": mean_diff_sig,
            }
            print(f"[exp3:audit:{k:3s}] KS={ks_stat:.3f} (p={ks_p:.3f}), mean|dmu|/sig={mean_diff_sig:.3f}", flush=True)

    out = {
        "protocol_commit": _git_hash(),
        "mode": mode,
        "sampler": sampler,
        "stein_correct": bool(stein_correct),
        "n_sbc": n_sbc,
        "n_draws_per_rank": L_DRAW,
        "bounds": b_use,
        "metrics": ens,
        "ecdf": ecdf,
        "ranks": ranks_out,
        "nuts_audit": nuts_audit,
        "truncation_diagnostics": {
            "median_sigma_delta": float(np.median(sigma_deltas)) if sigma_deltas else None,
            "max_sigma_delta": float(np.max(sigma_deltas)) if sigma_deltas else None,
            "median_clip_frac": float(np.median(clip_fracs)) if clip_fracs else None,
            "max_clip_frac": float(np.max(clip_fracs)) if clip_fracs else None,
        },
        "seconds": time.time() - t0,
    }
    _save_json(out, out_path)
    return out


def run_exp3(outdir, fast=False, sampler="auto", resume=True):
    rng = np.random.default_rng(303)
    sv = _build_survey(rng)
    ran = sv.make_randoms(184000, rng)
    setup = _setup_shared_geometry(
        sv, ran, SURVEY_CFG["k_max"], SURVEY_CFG["k_min_fit"], SURVEY_CFG["k_fit"],
        SURVEY_CFG["pad"], SURVEY_CFG["cell"], variant="U-rad",
    )
    n_self = 25 if fast else 100
    n_2lpt = 25 if fast else 200
    n_audit = 4 if fast else 30
    res_self = _run_sbc_suite(
        sv, setup, n_self, "linear_cox", Path(outdir) / "exp3_sbc_selftest.json", 6000,
        sampler=sampler, n_nuts_audit=0, resume=resume,
    )
    res_2lpt = _run_sbc_suite(
        sv, setup, n_2lpt, "2lpt_wiggle", Path(outdir) / "exp3_sbc_2lpt.json", 7000,
        sampler=sampler, n_nuts_audit=n_audit, resume=resume,
    )
    return {"selftest": res_self, "2lpt": res_2lpt}


def run_exp3_trunc(outdir, fast=False, sampler="auto", resume=True):
    """Phase 3: Two-arm definitive test of the b*sigma_8 zero-truncation hypothesis."""
    t0 = time.time()
    rng = np.random.default_rng(304)
    sv = _build_survey(rng)
    ran = sv.make_randoms(184000, rng)
    setup = _setup_shared_geometry(
        sv, ran, SURVEY_CFG["k_max"], SURVEY_CFG["k_min_fit"], SURVEY_CFG["k_fit"],
        SURVEY_CFG["pad"], SURVEY_CFG["cell"], variant="U-rad",
    )
    n_arm = 25 if fast else 100
    arm_a = _run_sbc_suite(
        sv, setup, n_arm, "linear_cox", Path(outdir) / "exp3_sbc_trunc_armA.json", 6200,
        bounds=SBC_LOWVAR_BOUNDS, sampler=sampler, stein_correct=False, resume=resume,
    )
    arm_b = _run_sbc_suite(
        sv, setup, n_arm, "linear_cox", Path(outdir) / "exp3_sbc_trunc_armB.json", 6400,
        bounds=SBC_GR_BOUNDS, sampler=sampler, stein_correct=True, resume=resume,
    )
    combined = {
        "protocol_commit": _git_hash(),
        "arm_A_low_variance": arm_a,
        "arm_B_stein_corrected": arm_b,
        "seconds": time.time() - t0,
    }
    _save_json(combined, Path(outdir) / "exp3_sbc_truncation.json")
    return combined


# ----------------------------------------------------------------------
# Experiment 4: Robustness ablations (rand_ratio, k_max, pad, beta_fid)
# ----------------------------------------------------------------------

def run_exp4(outdir, fast=False, sampler="auto"):
    t0 = time.time()
    N_ROB = 5 if fast else 10
    print(f"\n=== EXP 4: Robustness Ablations ({N_ROB} fiducial 2LPT mocks, sampler={sampler}) ===", flush=True)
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

    results = {"protocol_commit": _git_hash(), "sampler": sampler, "n_mocks": N_ROB, "cases": {}}
    for label, ran_use, kmx, kft, pad_v, bfid in configs:
        setup = _setup_shared_geometry(sv, ran_use, kmx, SURVEY_CFG["k_min_fit"], kft, pad_v, SURVEY_CFG["cell"], "U-rad", bfid)
        draws = []
        for i, mk in enumerate(mocks_10):
            suff = _project_catalog(mk["s"], sv, setup)
            vi = model.run_vi(suff, compute_mode=False)
            draws.append(model.run_posterior(suff, vi_res=vi, sampler=sampler, seed=8000 + i))
        summ = _summarize_ensemble(draws, truths_vec, return_per_mock=True)
        summ["K_slepian"] = int(setup["geom"]["K_slepian"])
        results["cases"][label] = summ
        print(
            f"[exp4:{label:18s}] K={summ['K_slepian']:3d} | "
            f"fs8={np.mean([np.mean(d['fs8']) for d in draws]):.3f} (sig={summ['fs8']['mean_std']:.3f}, bias={summ['fs8']['bias_over_sigma']:+.2f}sig)",
            flush=True,
        )

    results["seconds"] = time.time() - t0
    _save_json(results, Path(outdir) / "exp4_robustness.json")
    return results


# ----------------------------------------------------------------------
# Experiment 5a: Radial Integral Constraint validation on shuffled randoms
# ----------------------------------------------------------------------

def run_exp5_ric_validation(outdir, fast=False, sampler="auto", resume=True):
    """Phase 4.1: Validate rank-B RIC (B=1, 10, 15) on fiducial 2LPT mocks with shuffled randoms."""
    t0 = time.time()
    n_mocks = 6 if fast else 30
    shell_options = (1, 10, 15)
    print(f"\n=== EXP 5a: RIC Validation on {n_mocks} Shuffled-Random 2LPT Mocks (B={shell_options}) ===", flush=True)
    rng = np.random.default_rng(505)
    sv = _build_survey(rng)
    ran_template = sv.make_randoms(184000, rng)

    ckpt_tag = f"exp5_ric_n{n_mocks}_{sampler}"
    ck = _load_ckpt(outdir, ckpt_tag) if resume else None
    if ck is not None:
        start_i = int(ck["next_i"])
        draws_by_b = ck["draws_by_b"]
        truths = ck["truths"]
        print(f"[exp5_ric] Resuming from checkpoint at {start_i}/{n_mocks}", flush=True)
    else:
        start_i = 0
        draws_by_b = {b: [] for b in shell_options}
        truths = {"om": [], "bs8": [], "fs8": []}

    for i in range(start_i, n_mocks):
        mk = mocks.make_mock(SURVEY_CFG["mock"], sv, np.random.default_rng(12000 + i))
        gal = mk["s"]
        ran_shuf = mocks.make_shuffled_randoms(gal, ran_template, sv.observer, np.random.default_rng(13000 + i))
        b_eff = mocks.effective_bias(mk["x_all"], mk["dk"], SURVEY_CFG["mock"]["N"], SURVEY_CFG["mock"]["L"])
        tr = mk["truth"]
        truths["om"].append(tr["om"])
        truths["bs8"].append(b_eff * tr["s8"] * tr["D"])
        truths["fs8"].append(tr["fs8"])

        for b_sh in shell_options:
            setup_b = _setup_shared_geometry(
                sv, ran_shuf, SURVEY_CFG["k_max"], SURVEY_CFG["k_min_fit"], SURVEY_CFG["k_fit"],
                SURVEY_CFG["pad"], SURVEY_CFG["cell"], variant="U-rad", n_ric_shells=b_sh,
            )
            suff_b = _project_catalog(gal, sv, setup_b)
            vi = model.run_vi(suff_b, compute_mode=False)
            post = model.run_posterior(suff_b, vi_res=vi, sampler=sampler, seed=14000 + 10 * i + b_sh)
            draws_by_b[b_sh].append(post)
        if (i + 1) % 5 == 0 or (i + 1) == n_mocks:
            if resume:
                _save_ckpt({"next_i": i + 1, "draws_by_b": draws_by_b, "truths": truths}, outdir, ckpt_tag)
            print(f"[exp5_ric] {i + 1}/{n_mocks} done ({time.time() - t0:.1f}s)", flush=True)

    res = {"protocol_commit": _git_hash(), "n_mocks": n_mocks, "shells": {}}
    for b_sh in shell_options:
        summ = _summarize_ensemble(draws_by_b[b_sh], truths, return_per_mock=True)
        res["shells"][str(b_sh)] = summ
        print(
            f"[exp5_ric:B={b_sh:2d}] fs8 bias={summ['fs8']['bias_over_sigma']:+.2f}sig "
            f"r_sig={summ['fs8']['r_sigma']:.2f} cov68={summ['fs8']['cov68']:.2f} CRPS={summ['fs8']['crps']:.4f}",
            flush=True,
        )
    res["paired_10_vs_1"] = diagnostics.paired_method_comparison(
        res["shells"]["10"]["fs8"]["per_mock"], res["shells"]["1"]["fs8"]["per_mock"], n_boot=5000, seed=1
    )
    res["paired_15_vs_1"] = diagnostics.paired_method_comparison(
        res["shells"]["15"]["fs8"]["per_mock"], res["shells"]["1"]["fs8"]["per_mock"], n_boot=5000, seed=2
    )
    res["seconds"] = time.time() - t0
    _save_json(res, Path(outdir) / "exp5_ric_validation.json")
    return res


# ----------------------------------------------------------------------
# Experiment 5b: DESI-geometry 2LPT mocks (50/patch) + Hartlap B1 cov
# ----------------------------------------------------------------------

def run_exp5_desi_mocks(outdir, fast=False, n_desi_mocks=None, n_ric_shells=12, sampler="auto", resume=True):
    """Phase 4.2: Calibrate U-rad (with RIC) and B1 on 30 2LPT mocks per real DESI DR1 patch."""
    t0 = time.time()
    n_mk = (6 if fast else 30) if n_desi_mocks is None else int(n_desi_mocks)
    print(f"\n=== EXP 5b: DESI-Geometry 2LPT Mocks ({n_mk}/patch, B_ric={n_ric_shells}, sampler={sampler}) ===", flush=True)
    dat_cat, ran_cat = _load_desi_catalogs()

    mock_cfg = dict(
        N=96,
        L=1280.0,
        om=0.315, s8=0.811, z=0.509, b1=2.0, b2=0.5,
        nbar=5.5e-4, R_bias=6.0, sigma_fog=3.5, use_wiggle=True,
    )

    out_patches = {}
    for pidx, (name, spec) in enumerate(desi.PREREGISTERED_PATCHES.items()):
        mg = ((dat_cat["ra"] >= spec["ra_min"]) & (dat_cat["ra"] < spec["ra_max"])
              & (dat_cat["dec"] >= spec["dec_min"]) & (dat_cat["dec"] < spec["dec_max"]))
        mr = ((ran_cat["ra"] >= spec["ra_min"]) & (ran_cat["ra"] < spec["ra_max"])
              & (ran_cat["dec"] >= spec["dec_min"]) & (ran_cat["dec"] < spec["dec_max"]))
        n_gal_obs = int(np.sum(mg))
        gal_r_obs = np.linalg.norm(dat_cat["pos"][mg], axis=1)
        fp_model = mocks.build_desi_footprint_model(
            ran_cat["ra"][mr], ran_cat["dec"][mr], ran_cat["pos"][mr], ran_cat["w"][mr],
            spec, gal_r=gal_r_obs, gal_w=dat_cat["w"][mg],
        )

        # Build template B1 operator on the real patch geometry so bandpowers share exact bin edges
        real_pdata = desi.build_desi_patch_data(
            dat_cat, ran_cat, spec, k_max=0.070, k_min_fit=0.016, k_fit=0.055, pad=50.0, R_s=10.0,
            n_ric_shells=n_ric_shells,
        )
        real_suff = model.precompute_sufficient_operators(real_pdata)
        b1_ops_ref = model.prepare_b1_operators(real_suff, n_bins=6)
        p_dim = len(b1_ops_ref["k_b"]) * 2

        ckpt_tag = f"exp5_mocks_{name}_n{n_mk}_b{n_ric_shells}_{sampler}"
        ck = _load_ckpt(outdir, ckpt_tag) if resume else None
        if ck is not None:
            start_j = int(ck["next_j"])
            Y_b1 = ck["Y_b1"]
            draws_u = ck["draws_u"]
            truths = ck["truths"]
            print(f"[exp5_mocks:{name}] Resuming from checkpoint at {start_j}/{n_mk}", flush=True)
        else:
            start_j = 0
            Y_b1 = np.empty((n_mk, p_dim), dtype=np.float64)
            draws_u = []
            truths = {"om": [], "bs8": [], "fs8": []}
        ran_ra_p = ran_cat["ra"][mr]
        ran_dec_p = ran_cat["dec"][mr]

        for j in range(start_j, n_mk):
            mk = mocks.make_desi_patch_mock(
                mock_cfg, fp_model, np.random.default_rng(20000 + 1000 * pidx + j),
                n_gal_target=n_gal_obs, shuffle_randoms=True,
            )
            pdata_m = desi.build_patch_data_from_arrays(
                gal_pos=mk["s"], gal_w=mk["w"], ran_pos=mk["ran_s"], ran_w=mk["ran_w"],
                ran_ra=ran_ra_p, ran_dec=ran_dec_p, patch_spec=spec, z_eff_override=mock_cfg["z"],
                k_max=0.070, k_min_fit=0.016, k_fit=0.055, pad=50.0, R_s=10.0,
                n_ric_shells=n_ric_shells,
            )
            suff_m = model.precompute_sufficient_operators(pdata_m)
            vi = model.run_vi(suff_m, compute_mode=False)
            post = model.run_posterior(suff_m, vi_res=vi, sampler=sampler, seed=25000 + 1000 * pidx + j)
            draws_u.append(post)
            truths["om"].append(mk["truth"]["om"])
            truths["bs8"].append(mk["truth"]["beffs8"])
            truths["fs8"].append(mk["truth"]["fs8"])

            # Extract B1 multipole vector using consistent k-binning
            b1_ops_m = model.prepare_b1_operators(suff_m, n_bins=6)
            y_m = model.extract_b1_data_vector(suff_m, b1_ops_m)
            if len(y_m) == p_dim:
                Y_b1[j] = y_m
            else:
                Y_b1[j] = np.nan

            if (j + 1) % 10 == 0 or (j + 1) == n_mk:
                if resume:
                    _save_ckpt({"next_j": j + 1, "Y_b1": Y_b1, "draws_u": draws_u, "truths": truths}, outdir, ckpt_tag)
                print(f"[exp5_mocks:{name}] {j + 1}/{n_mk} done ({time.time() - t0:.1f}s)", flush=True)
                gc.collect()
                jax.clear_caches()

        valid_y = np.all(np.isfinite(Y_b1), axis=1)
        Y_valid = Y_b1[valid_y]
        n_valid = len(Y_valid)
        hartlap_factor = float((n_valid - p_dim - 2.0) / max(n_valid - 1.0, 1.0)) if n_valid > p_dim + 2 else None
        cov_b1_hartlap = (
            (np.cov(Y_valid, rowvar=False) / hartlap_factor).tolist()
            if (hartlap_factor is not None and hartlap_factor > 0.1) else None
        )

        summ_u = _summarize_ensemble(draws_u, truths, return_per_mock=True)
        out_patches[name] = {
            "n_mocks": n_mk,
            "n_gal_target": n_gal_obs,
            "n_ric_shells": int(n_ric_shells),
            "u_rad_summary": summ_u,
            "b1_n_valid": int(n_valid),
            "b1_p_dim": int(p_dim),
            "b1_hartlap_factor": hartlap_factor,
            "cov_b1_hartlap": cov_b1_hartlap,
        }
        print(
            f"[exp5_mocks:{name}] U-rad fs8 bias={summ_u['fs8']['bias_over_sigma']:+.2f}sig "
            f"r_sig={summ_u['fs8']['r_sigma']:.2f} cov68={summ_u['fs8']['cov68']:.2f} "
            f"| B1 Hartlap factor={hartlap_factor}",
            flush=True,
        )

    out = {
        "protocol_commit": _git_hash(),
        "n_desi_mocks": n_mk,
        "n_ric_shells": int(n_ric_shells),
        "mock_cfg": mock_cfg,
        "patches": out_patches,
        "seconds": time.time() - t0,
    }
    _save_json(out, Path(outdir) / "exp5_desi_mocks.json")
    return out


# ----------------------------------------------------------------------
# Experiment 5: Real DESI DR1 LRG NGC (RIC + Joint NUTS + B1-Hartlap)
# ----------------------------------------------------------------------

def run_exp5(outdir, n_ric_shells=12, fast=False):
    t0 = time.time()
    print(f"\n=== EXP 5: DESI DR1 LRG NGC (RIC B={n_ric_shells} + Joint NUTS + legacy B=1) ===", flush=True)
    dat_cat, ran_cat = _load_desi_catalogs()

    # Load DESI-mock Hartlap B1 covariance if already computed by exp5_desi_mocks
    mocks_path = Path(outdir) / "exp5_desi_mocks.json"
    hartlap_covs = {}
    if mocks_path.exists():
        mdata = json.loads(mocks_path.read_text())
        for nm, mp in mdata.get("patches", {}).items():
            if mp.get("cov_b1_hartlap") is not None:
                hartlap_covs[nm] = np.asarray(mp["cov_b1_hartlap"], dtype=np.float64)
        print(f"[desi] Loaded Hartlap B1 covariances for patches: {list(hartlap_covs.keys())}", flush=True)

    warmup = 150 if fast else 300
    samples = 200 if fast else 400
    chains = 2 if fast else 4

    def _run_suite_for_shells(b_shells, seed_offset):
        patch_results = {}
        suffs_list, z_effs, b1w_list, b1h_list = [], [], [], []
        for pidx, (name, spec) in enumerate(desi.PREREGISTERED_PATCHES.items()):
            pdata = desi.build_desi_patch_data(
                dat_cat, ran_cat, spec, k_max=0.070, k_min_fit=0.016, k_fit=0.055, pad=50.0, R_s=10.0,
                n_ric_shells=b_shells,
            )
            pres, suff, b1w_ops, b1h_ops = desi.run_desi_patch(
                pdata, warmup=warmup, samples=samples, num_chains=chains,
                seed=seed_offset + 10 * pidx, b1_cov_override=hartlap_covs.get(name, None),
                return_suff=True,
            )
            patch_results[name] = pres
            suffs_list.append(suff)
            z_effs.append(pres["z_eff"])
            b1w_list.append(b1w_ops)
            b1h_list.append(b1h_ops)
            uf, ug = pres["unbinned_free"], pres["unbinned_gr"]
            print(
                f"[desi:B={b_shells}:{name}] K={pres['K_slepian']} | "
                f"free fs8={uf['fs8']['mean']:.3f}+-{uf['fs8']['std']:.3f} | "
                f"GR fs8={ug['fs8']['mean']:.3f}+-{ug['fs8']['std']:.3f}",
                flush=True,
            )

        joint = desi.run_desi_joint(
            suffs_list, z_effs, b1_ops_wick_list=b1w_list,
            b1_ops_hartlap_list=b1h_list if all(x is not None for x in b1h_list) else None,
            warmup=warmup, samples=samples, num_chains=chains, seed=seed_offset + 500,
        )
        jf, jg = joint["unbinned_free"], joint["unbinned_gr"]
        print(
            f"[desi:B={b_shells}:JOINT] free fs8={jf['fs8']['mean']:.3f}+-{jf['fs8']['std']:.3f} | "
            f"GR fs8={jg['fs8']['mean']:.3f}+-{jg['fs8']['std']:.3f}",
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
        # Phase 4.4: Non-Gaussian sample-based consistency + restricted (bs8, fs8) 4-dof chi^2 + boundary checks
        sample_cons_free = diagnostics.posterior_sample_consistency(
            {n: patch_results[n]["unbinned_free"]["draws"] for n in names},
            keys=("bs8", "fs8"), bounds=model.BOUNDS,
        )
        sample_cons_free_all = diagnostics.posterior_sample_consistency(
            {n: patch_results[n]["unbinned_free"]["draws"] for n in names},
            keys=("om", "bs8", "fs8"), bounds=model.BOUNDS,
        )
        sample_cons_gr = diagnostics.posterior_sample_consistency(
            {n: patch_results[n]["unbinned_gr"]["draws"] for n in names},
            keys=("bs8", "fs8"), bounds=model.GR_BOUNDS,
        )
        sample_cons_gr_prim = diagnostics.posterior_sample_consistency(
            {n: patch_results[n]["unbinned_gr"]["draws"] for n in names},
            keys=("om", "s8", "b"), bounds=model.GR_BOUNDS,
        )
        return {
            "n_ric_shells": int(b_shells),
            "patches": patch_results,
            "joint": joint,
            "consistency_free_ivw": cons_free,
            "consistency_gr_ivw": cons_gr,
            "consistency_free_bs8_fs8": sample_cons_free,
            "consistency_free_all": sample_cons_free_all,
            "consistency_gr_bs8_fs8": sample_cons_gr,
            "consistency_gr_primary_boundary": sample_cons_gr_prim,
        }

    primary_res = _run_suite_for_shells(int(n_ric_shells), seed_offset=9100)
    legacy_res = _run_suite_for_shells(1, seed_offset=9700) if int(n_ric_shells) > 1 else None

    out = {
        "protocol_commit": _git_hash(),
        "k_max": 0.070,
        "k_min_fit": 0.016,
        "k_fit": 0.055,
        "n_ric_shells": int(n_ric_shells),
        **primary_res,
        "legacy_no_ric": legacy_res,
        "seconds": time.time() - t0,
    }
    _save_json(out, Path(outdir) / "exp5_desi_lrg.json")
    return out


# ----------------------------------------------------------------------
# Experiment 6: Computational cost & scaling benchmark
# ----------------------------------------------------------------------

def run_exp6(outdir, fast=False):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
    import benchmark_scaling
    return benchmark_scaling.run_scaling_benchmark(outdir=outdir, fast=fast)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--exp", default="all",
        choices=["1", "2", "3", "3_trunc", "4", "5", "5_ric", "5_mocks", "6", "all", "v2"],
    )
    ap.add_argument("--outdir", default="outputs/lgcp_rsd")
    ap.add_argument("--n-mock", type=int, default=None, help="Override N mocks in Exp 2 (default 60 in full, 10 in fast)")
    ap.add_argument("--n-desi-mocks", type=int, default=None, help="Override N mocks/patch in Exp 5b (default 30)")
    ap.add_argument("--sampler", default="auto", choices=["auto", "imh", "nuts"])
    ap.add_argument("--ric-shells", type=int, default=12, help="Number of radial shells for DESI RIC")
    ap.add_argument("--no-resume", action="store_true", help="Ignore saved checkpoints and start fresh")
    ap.add_argument("--fast", action="store_true", help="Reduced mock counts for quick CPU smoke test")
    args = ap.parse_args()
    resume = not args.no_resume

    if args.exp in ("1", "all"):
        run_exp1(args.outdir, fast=args.fast, sampler=args.sampler)
    if args.exp in ("2", "all", "v2"):
        run_exp2(args.outdir, fast=args.fast, n_mock=args.n_mock, sampler=args.sampler, resume=resume)
    if args.exp in ("3", "all", "v2"):
        run_exp3(args.outdir, fast=args.fast, sampler=args.sampler, resume=resume)
    if args.exp in ("3_trunc", "all", "v2"):
        run_exp3_trunc(args.outdir, fast=args.fast, sampler=args.sampler, resume=resume)
    if args.exp in ("4", "all"):
        run_exp4(args.outdir, fast=args.fast, sampler=args.sampler)
    if args.exp in ("5_ric", "all", "v2"):
        run_exp5_ric_validation(args.outdir, fast=args.fast, sampler=args.sampler, resume=resume)
    if args.exp in ("5_mocks", "all", "v2"):
        run_exp5_desi_mocks(
            args.outdir, fast=args.fast, n_desi_mocks=args.n_desi_mocks,
            n_ric_shells=args.ric_shells, sampler=args.sampler, resume=resume,
        )
    if args.exp in ("5", "all", "v2"):
        run_exp5(args.outdir, n_ric_shells=args.ric_shells, fast=args.fast)
    if args.exp in ("6", "all", "v2"):
        run_exp6(args.outdir, fast=args.fast)


if __name__ == "__main__":
    main()
