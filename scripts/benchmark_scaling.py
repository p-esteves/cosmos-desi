"""Computational cost and scaling benchmark for `lgcp_rsd` (Phase 5 / Item 0.8).

Measures wall-clock time and memory footprint across:
1. Random catalog size N_r (comparing unbinned U-rad vs. CIC mesh M-rad).
2. Maximum wavenumber k_max (spanning Fourier mode count M and Slepian dimension K):
   moment accumulation, Slepian eigendecomposition, Chebyshev-16 precomputation,
   single-step marginal log-likelihood & gradient, IMH, and NUTS.
3. Empirical power-law exponents and honest resource extrapolation to k_max = 0.20 h/Mpc.

Usage
-----
    python scripts/benchmark_scaling.py --outdir outputs/lgcp_rsd [--fast]
"""

import argparse
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", False)

from lgcp_rsd import basis, geometry, model


def _make_fiducial_survey():
    rng = np.random.default_rng(777)
    sv = geometry.Survey(
        observer=np.array([400.0, 400.0, -350.0], dtype=np.float64),
        axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        r_min=450.0,
        r_max=850.0,
        theta_max=np.deg2rad(32.0),
        sel_center=650.0,
        sel_width=140.0,
    )
    return geometry.add_random_holes(sv, 4, (1.5, 2.5), rng)


def _fit_power_law(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = (x > 0) & (y > 0)
    if np.sum(m) < 2:
        return {"slope": None, "intercept": None}
    slope, intercept = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    return {"slope": float(slope), "intercept": float(intercept)}


def run_scaling_benchmark(outdir="outputs/lgcp_rsd", fast=False):
    t_total = time.time()
    rng = np.random.default_rng(888)
    sv = _make_fiducial_survey()
    pad = 50.0
    cell = 12.0

    devices = [str(d) for d in jax.devices()]
    backend = jax.default_backend()
    print(f"=== EXP 6: Scaling Benchmark (backend={backend}, devices={devices}, fast={fast}) ===", flush=True)

    # ------------------------------------------------------------------
    # 1. Sweep over N_r at fixed k_max (U-rad vs M-rad CIC)
    # ------------------------------------------------------------------
    k_nr = 0.048 if fast else 0.070
    nr_grid = [10_000, 30_000, 60_000] if fast else [50_000, 184_000, 500_000, 1_000_000, 2_000_000]
    ran_max = sv.make_randoms(max(nr_grid), rng)
    emb_nr = basis.make_embedding(ran_max[: min(len(ran_max), 200_000)], pad)
    kvec_nr, kmag_nr = basis.build_modes(emb_nr, k_nr)
    M_nr = int(len(kmag_nr))

    nr_rows = []
    for nr in nr_grid:
        ran = ran_max[:nr]
        rhat_r, r_r = basis.los(ran, "radial", observer=sv.observer)
        ar_r = geometry.alpha_over_r(r_r, r_r)
        w = np.ones(nr, dtype=np.float64)

        tracemalloc.start()
        t0 = time.perf_counter()
        _ = basis.accumulate_random_moments(ran, w, emb_nr, kvec_nr, kmag_nr, rhat_r, ar_r)
        t_urad = time.perf_counter() - t0
        _, peak_u = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        t0 = time.perf_counter()
        cr, wr, _ = basis.bin_to_mesh_cic(ran, w, emb_nr, cell)
        rhat_m, r_m = basis.los(cr, "radial", observer=sv.observer)
        ar_m = geometry.alpha_over_r(r_r, r_m)
        _ = basis.accumulate_random_moments(cr, wr, emb_nr, kvec_nr, kmag_nr, rhat_m, ar_m)
        t_mrad = time.perf_counter() - t0

        row = {
            "N_r": int(nr),
            "M": M_nr,
            "k_max": float(k_nr),
            "n_mesh_cells": int(len(cr)),
            "t_accum_urad_s": float(t_urad),
            "t_accum_mrad_s": float(t_mrad),
            "peak_py_mem_urad_mb": float(peak_u / (1024.0 ** 2)),
        }
        nr_rows.append(row)
        print(
            f"[scale:Nr={nr:8d}] M={M_nr} | U-rad={t_urad:.3f}s | M-rad={t_mrad:.3f}s (cells={len(cr)})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Sweep over k_max (M and K scaling) at fixed N_r
    # ------------------------------------------------------------------
    nr_k = 20_000 if fast else 184_000
    kmax_grid = [0.040, 0.050, 0.060] if fast else [0.050, 0.060, 0.070, 0.085, 0.100, 0.115]
    ran_k = ran_max[:nr_k]
    gal_k = sv.make_randoms(int(nr_k // 3), rng)
    emb_k = basis.make_embedding(ran_k, pad)
    rhat_r, r_r = basis.los(ran_k, "radial", observer=sv.observer)
    ar_r = geometry.alpha_over_r(r_r, r_r)
    rhat_g, r_g = basis.los(gal_k, "radial", observer=sv.observer)
    ar_g = geometry.alpha_over_r(r_r, r_g)
    wr = np.ones(len(ran_k), dtype=np.float64)
    wg = np.ones(len(gal_k), dtype=np.float64)
    f_vol = float(sv.volume() / emb_k.volume)

    k_rows = []
    th_test = jnp.array([0.315, 1.35, 0.48], dtype=jnp.float32)
    n_timing = 15 if fast else 40

    for kmx in kmax_grid:
        kvec, kmag = basis.build_modes(emb_k, kmx)
        M = int(len(kmag))
        k_fit = 0.78 * kmx

        t0 = time.perf_counter()
        d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(ran_k, wr, emb_k, kvec, kmag, rhat_r, ar_r)
        d_g, e_g = basis.accumulate_catalog_vectors(gal_k, wg, emb_k, kvec, kmag, rhat_g, ar_g)
        t_mom = time.perf_counter() - t0

        t0 = time.perf_counter()
        geom_nocheb = model.precompute_random_geometry(
            d_r, e_r, M_DD, M_DE, M_EE, float(len(ran_k)), kvec, kmag, sv.axis,
            emb_k.volume, f_vol, k_max=kmx, k_min_fit=0.016, k_fit=k_fit, precompute_cheb=False,
        )
        t_slep = time.perf_counter() - t0
        K = int(geom_nocheb["K_slepian"])

        t0 = time.perf_counter()
        cheb_unit = model._build_cheb_gram(geom_nocheb["F_D_unit"], geom_nocheb["F_E_unit"], kmag, emb_k.volume)
        jax.block_until_ready(cheb_unit)
        t_cheb = time.perf_counter() - t0
        geom_nocheb["cheb_unit"] = cheb_unit

        suff = model.project_galaxies_to_sufficient(d_g, e_g, float(len(gal_k)), geom_nocheb)
        js = suff["jax_suff"]

        # Warm up JIT for single likelihood & value+grad
        _ll_jit = jax.jit(lambda t: model._marginal_loglik(t[0], t[1], t[2], js))
        jax.block_until_ready(_ll_jit(th_test))
        jax.block_until_ready(model._FREE_VG(th_test, js, False))

        t_ll_list = []
        for _ in range(n_timing):
            ts = time.perf_counter()
            out_ll = _ll_jit(th_test)
            jax.block_until_ready(out_ll)
            t_ll_list.append((time.perf_counter() - ts) * 1000.0)

        t_vg_list = []
        for _ in range(n_timing):
            ts = time.perf_counter()
            out_vg = model._FREE_VG(th_test, js, False)
            jax.block_until_ready(out_vg)
            t_vg_list.append((time.perf_counter() - ts) * 1000.0)

        t0 = time.perf_counter()
        vi = model.run_vi(suff, compute_mode=False)
        imh = model.run_imh(suff, vi_res=vi, n_proposals=400 if fast else 1400, burn_in=100 if fast else 200, seed=1)
        t_imh = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = model.run_nuts(
            suff, vi_res=vi, warmup=60 if fast else 200, samples=60 if fast else 200,
            num_chains=1, seed=2, compute_mode=False,
        )
        t_nuts = time.perf_counter() - t0

        mem_mom_mb = 3.0 * ((2 * M) ** 2) * 8.0 / (1024.0 ** 2)
        mem_cheb_mb = 3.0 * model.N_CHEB * (K ** 2) * 4.0 / (1024.0 ** 2)

        row = {
            "k_max": float(kmx),
            "k_fit": float(k_fit),
            "M": M,
            "K": K,
            "N_r": int(nr_k),
            "t_moments_s": float(t_mom),
            "t_slepian_s": float(t_slep),
            "t_cheb_s": float(t_cheb),
            "t_ll_ms": float(np.median(t_ll_list)),
            "t_grad_ms": float(np.median(t_vg_list)),
            "t_imh_s": float(t_imh),
            "t_nuts_1chain_s": float(t_nuts),
            "mem_moments_mb": float(mem_mom_mb),
            "mem_cheb_mb": float(mem_cheb_mb),
            "psis_khat": float(imh["_psis_khat"]),
        }
        k_rows.append(row)
        print(
            f"[scale:kmax={kmx:.3f}] M={M:5d} K={K:4d} | mom={t_mom:.2f}s slep={t_slep:.2f}s cheb={t_cheb:.2f}s "
            f"| ll={row['t_ll_ms']:.2f}ms grad={row['t_grad_ms']:.2f}ms | imh={t_imh:.2f}s nuts={t_nuts:.2f}s",
            flush=True,
        )

    # Power-law fits and honest extrapolation to k_max = 0.20 h/Mpc
    fit_nr = _fit_power_law([r["N_r"] for r in nr_rows], [r["t_accum_urad_s"] for r in nr_rows])
    fit_mom_M = _fit_power_law([r["M"] for r in k_rows], [r["t_moments_s"] for r in k_rows])
    fit_ll_K = _fit_power_law([r["K"] for r in k_rows], [r["t_ll_ms"] for r in k_rows])
    fit_grad_K = _fit_power_law([r["K"] for r in k_rows], [r["t_grad_ms"] for r in k_rows])

    # Analytical mode-count extrapolation at k_max = 0.20 h/Mpc on the same embedding box
    ref = k_rows[-1]
    scale_cube = (0.20 / ref["k_max"]) ** 3
    M_020 = int(round(ref["M"] * scale_cube))
    K_020 = int(round(ref["K"] * scale_cube))
    mem_mom_020_gb = 3.0 * ((2 * M_020) ** 2) * 8.0 / (1024.0 ** 3)
    mem_cheb_020_gb = 3.0 * model.N_CHEB * (K_020 ** 2) * 4.0 / (1024.0 ** 3)
    t_ll_020_ms = (
        float(np.exp(fit_ll_K["intercept"] + fit_ll_K["slope"] * np.log(K_020)))
        if fit_ll_K["slope"] is not None else None
    )
    t_ll_020_cubic_ms = float(ref["t_ll_ms"] * ((K_020 / max(ref["K"], 1)) ** 3))

    out = {
        "backend": backend,
        "devices": devices,
        "platform": platform.platform(),
        "fast": bool(fast),
        "nr_sweep": nr_rows,
        "kmax_sweep": k_rows,
        "power_law_fits": {
            "t_accum_vs_Nr": fit_nr,
            "t_moments_vs_M": fit_mom_M,
            "t_ll_vs_K": fit_ll_K,
            "t_grad_vs_K": fit_grad_K,
        },
        "extrapolation_kmax_020": {
            "k_max": 0.20,
            "M_est": M_020,
            "K_est": K_020,
            "mem_moments_gb": float(mem_mom_020_gb),
            "mem_cheb_gb": float(mem_cheb_020_gb),
            "t_ll_fitted_ms": t_ll_020_ms,
            "t_ll_cubic_ms": t_ll_020_cubic_ms,
            "note": (
                "Exact dense O(K^3) Slepian Cholesky and O(M^2) dense moment accumulation "
                "become prohibitive by k_max = 0.20 h/Mpc (tens of GB for dense matrices and "
                "multi-second Cholesky steps); scaling to nonlinear wavenumbers requires "
                "low-rank/Woodbury Slepian approximations, stochastic trace estimators, or "
                "hybrid radial-LOS FFT operators."
            ),
        },
        "seconds": float(time.time() - t_total),
    }

    out_path = Path(outdir) / "exp6_scaling.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[saved] {out_path} ({out['seconds']:.1f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="outputs/lgcp_rsd")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    run_scaling_benchmark(outdir=args.outdir, fast=args.fast)


if __name__ == "__main__":
    main()
