"""Feasibility and validation suite for the unbinned LGCP-RSD model (paper_recon/main.tex).

Runs, on 2LPT mocks with a wide-angle cone footprint, angular mask holes and radial selection,
a 2x2 factorial design plus baselines B1 and B3:
    U-rad : unbinned points, radial line of sight + alpha(r) term     (this work)
    U-pp  : unbinned points, plane-parallel line of sight
    M-rad : mesh (NGP cells), radial line of sight at cell centers
    M-pp  : mesh, plane-parallel                                      (baseline B2)
    B1    : FKP Yamamoto multipoles P_0(k), P_2(k) on mesh            (baseline B1)
    B3    : Standard FFT Zel'dovich reconstruction                    (baseline B3)
and reports f*sigma8, b*sigma8, Omega_m and the reconstruction cross-correlation of both the
linear density field delta_L(x) and the displacement field psi(x) / u(x) vs distance to the
nearest survey boundary and inside angular holes.

All sufficient operators and reconstructed fields are evaluated in chunks of 4096 points,
keeping peak memory usage under 100 MB.
"""

import argparse
import json
import time

import numpy as np
import jax

jax.config.update("jax_enable_x64", False)

from lgcp_rsd import basis, geometry, mocks, model

PRESETS = {
    "smoke": dict(
        mock=dict(N=96, L=800.0, om=0.315, s8=0.811, z=0.50, b1=2.0, b2=0.5, nbar=5e-4, R_bias=6.0, sigma_fog=3.5),
        observer=[400.0, 400.0, -350.0], r_min=450.0, r_max=850.0, theta_deg=32.0,
        n_holes=4, hole_deg=(1.5, 2.5), rand_ratio=3.0,
        k_max=0.075, k_min_fit=0.016, k_min_rec=0.020, R_s=10.0, pad=50.0, cell=12.0, n_eval=10000,
        warmup=250, samples=250, tree=6,
    ),
    "colab": dict(
        mock=dict(N=160, L=1000.0, om=0.315, s8=0.811, z=0.55, b1=2.0, b2=0.5, nbar=5e-4, R_bias=5.5, sigma_fog=3.5),
        observer=[500.0, 500.0, -400.0], r_min=500.0, r_max=980.0, theta_deg=32.0,
        n_holes=6, hole_deg=(1.2, 2.2), rand_ratio=3.0,
        k_max=0.075, k_min_fit=0.016, k_min_rec=0.020, R_s=10.0, pad=50.0, cell=12.0, n_eval=20000,
        warmup=400, samples=400, tree=7,
    ),
}

DIST_BINS = [0.0, 10.0, 20.0, 40.0, 80.0, 1e9]


def build_survey(P, rng):
    sv = geometry.Survey(
        observer=np.array(P["observer"]), axis=np.array([0.0, 0.0, 1.0]),
        r_min=P["r_min"], r_max=P["r_max"], theta_max=np.deg2rad(P["theta_deg"]),
        sel_center=0.5 * (P["r_min"] + P["r_max"]), sel_width=0.35 * (P["r_max"] - P["r_min"]),
    )
    return geometry.add_random_holes(sv, P["n_holes"], P["hole_deg"], rng)


def build_data(gal, ran, sv, emb, kvec, kmag, P, variant, a_spline_r):
    los_mode = "radial" if variant.endswith("rad") else "plane"
    axis_dir = sv.axis
    if variant.startswith("M"):
        cg, wg, cr, wr = basis.bin_pair_to_mesh(gal, ran, emb, P["cell"], scheme="cic")
    else:
        cg, wg, cr, wr = gal, np.ones(len(gal), dtype=np.float32), ran, np.ones(len(ran), dtype=np.float32)

    rhat_g, r_g = basis.los(cg, los_mode, observer=sv.observer, fixed_dir=axis_dir)
    ar_g = geometry.alpha_over_r(a_spline_r, r_g) if los_mode == "radial" else np.zeros(len(cg))
    d_g, e_g = basis.accumulate_catalog_vectors(cg, wg, emb, kvec, kmag, rhat_g, ar_g)

    rhat_r, r_r = basis.los(cr, los_mode, observer=sv.observer, fixed_dir=axis_dir)
    ar_r = geometry.alpha_over_r(a_spline_r, r_r) if los_mode == "radial" else np.zeros(len(cr))
    d_r, e_r, M_DD, M_DE, M_EE = basis.accumulate_random_moments(cr, wr, emb, kvec, kmag, rhat_r, ar_r)

    return {
        "d_g": d_g,
        "e_g": e_g,
        "d_r": d_r,
        "e_r": e_r,
        "M_DD": M_DD,
        "M_DE": M_DE,
        "M_EE": M_EE,
        "ng_w": float(np.sum(wg)),
        "nr_w": float(np.sum(wr)),
        "n_points_g": int(len(wg)),
        "n_points_r": int(len(wr)),
        "kvec": kvec.astype(np.float32),
        "kmag": kmag.astype(np.float32),
        "axis": sv.axis.astype(np.float32),
        "f_vol": float(sv.volume() / emb.volume),
        "k_max": float(P["k_max"]),
        "k_min_fit": float(P.get("k_min_fit", 0.016)),
        "k_min_rec": float(P.get("k_min_rec", 0.020)),
        "volume": emb.volume,
        "R_s": P["R_s"],
    }


def summarize(s, keys=("om", "bs8", "fs8")):
    return {k: {"mean": float(np.mean(s[k])), "std": float(np.std(s[k]))} for k in keys if k in s}


def _corr_by_bins(rec, tru, dist, in_hole):
    res = {}
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        m = (~in_hole) & (dist >= lo) & (dist < hi)
        if m.sum() > 50:
            res[f"{lo:.0f}-{hi:.0f}"] = float(np.corrcoef(rec[m].ravel(), tru[m].ravel())[0, 1])
    if in_hole.sum() > 50:
        res["in_hole"] = float(np.corrcoef(rec[in_hole].ravel(), tru[in_hole].ravel())[0, 1])
    res["all_inside"] = float(np.corrcoef(rec[~in_hole].ravel(), tru[~in_hole].ravel())[0, 1])
    return res


def recon_corr_all(c_mean, ev, rhat_ev, emb, kvec, kmag, truth_delta, truth_u, truth_psi, dist, in_hole):
    rec_d, rec_u, rec_psi = basis.eval_reconstructed_fields(ev, rhat_ev, emb, kvec, kmag, c_mean)
    return {
        "delta": _corr_by_bins(rec_d, truth_delta, dist, in_hole),
        "u_rad": _corr_by_bins(rec_u, truth_u, dist, in_hole),
        "psi_3d": _corr_by_bins(rec_psi, truth_psi, dist, in_hole),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=PRESETS)
    ap.add_argument("--nuts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variants", default="U-rad,U-pp,M-rad,M-pp")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results_feasibility.json")
    args = ap.parse_args()
    P = dict(PRESETS[args.preset])
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    sv = build_survey(P, rng)
    print(f"[geom] survey volume {sv.volume():.3e} (Mpc/h)^3, holes {len(sv.hole_radii)}", flush=True)

    mk = mocks.make_mock(P["mock"], sv, rng)
    gal = mk["s"]
    b_eff = mocks.effective_bias(mk["x_all"], mk["dk"], P["mock"]["N"], P["mock"]["L"])
    truth = dict(mk["truth"])
    truth["b_eff"] = b_eff
    truth["beffs8"] = b_eff * truth["s8"] * truth["D"]
    print(f"[mock] N_g = {len(gal)}, b_eff = {b_eff:.3f}, fs8_true = {truth['fs8']:.4f}, "
          f"beff*s8 = {truth['beffs8']:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    ran = sv.make_randoms(int(P["rand_ratio"] * len(gal)), rng)
    r_ran = np.linalg.norm(ran - sv.observer[None, :], axis=1)

    ev = sv.sample_uniform_cone(P["n_eval"], rng)
    dist, in_hole = sv.boundary_distance(ev)
    rhat_ev, _ = basis.los(ev, "radial", observer=sv.observer)

    emb = basis.make_embedding(np.concatenate([gal, ran, ev]), P["pad"])
    kvec, kmag = basis.build_modes(emb, P["k_max"])
    print(f"[basis] embedding {emb.lengths.round(0)}, M = {len(kmag)} modes -> {2*len(kmag)} coefficients", flush=True)

    k_min_rec = 0.0 if args.selftest else P.get("k_min_rec", 0.020)
    truth_delta = mocks.true_linear_field_at(ev, mk["dk"], P["mock"]["N"], P["mock"]["L"], P["k_max"], P["R_s"])
    truth_psi = mocks.true_displacement_at(
        ev, mk["dk"], P["mock"]["N"], P["mock"]["L"], P["k_max"], P["R_s"], k_min=k_min_rec
    )
    truth_u = np.sum(truth_psi * rhat_ev.astype(np.float32), axis=1)

    results = {"preset": args.preset, "truth": truth, "N_g": int(len(gal)),
               "N_r": int(len(ran)), "n_coeff": int(2 * len(kmag)), "variants": {}}

    if args.selftest:
        P["k_min_rec"] = 0.0
        cand = sv.make_randoms(int(8 * len(gal)), rng)
        rhat, r = basis.los(cand, "radial", observer=sv.observer)
        ar = geometry.alpha_over_r(r_ran, r)
        T2c, T4c, ar2c, K2, K4 = basis.variance_tensors(rhat, ar, kvec, kmag)
        a1_0 = np.asarray(model.unit_coeff_amplitude(kmag, truth["om"], emb.volume, 0.0))
        xi = rng.standard_normal(2 * len(kmag)).astype(np.float32)
        c1_true_0 = xi * np.concatenate([a1_0, a1_0])
        sig2_c = np.asarray(model.point_variance(
            a1_0 ** 2, truth["b1s8"], truth["fs8"], T2c, T4c, ar2c, K2, K4, kmag
        ))
        gal = model.sample_lgcp_catalog(
            cand, None, None, c1_true_0, truth["b1s8"], truth["fs8"], sig2_c, rng,
            n_target=len(gal), emb=emb, kvec=kvec, kmag=kmag, rhat=rhat, a_over_r=ar
        )
        del cand
        filt = np.exp(-0.5 * (kmag ** 2) * (P["R_s"] ** 2)).astype(np.float32)
        c1_true_sm = c1_true_0 * np.concatenate([filt, filt])
        truth_delta, truth_u, truth_psi = basis.eval_reconstructed_fields(ev, rhat_ev, emb, kvec, kmag, c1_true_sm)
        truth["beffs8"] = truth["b1s8"]
        results["truth"] = truth
        results["N_g"] = int(len(gal))
        results["selftest"] = True
        print(f"[selftest] LGCP catalog with N_g = {len(gal)}", flush=True)

    for v in args.variants.split(","):
        tv = time.time()
        data = build_data(gal, ran, sv, emb, kvec, kmag, P, v, r_ran)
        mem = (data["M_DD"].nbytes + data["M_DE"].nbytes + data["M_EE"].nbytes) / 1e9
        suff = model.precompute_sufficient_operators(data)
        del data
        vi = model.run_vi(suff)
        for k, tk in (("om", "om"), ("bs8", "beffs8"), ("fs8", "fs8")):
            vi[k]["pull"] = (vi[k]["mean"] - truth[tk]) / vi[k]["std"]
        entry = {
            "n_points_g": int(suff["ng_w"]),
            "mem_GB": mem,
            "vi": {k: vi[k] for k in ("om", "bs8", "fs8", "elbo")},
            "recon_vi": recon_corr_all(
                vi["c1_mean"], ev, rhat_ev, emb, kvec, kmag, truth_delta, truth_u, truth_psi, dist, in_hole
            ),
        }
        if args.nuts:
            s = model.run_nuts(
                suff, vi_res=vi, warmup=P["warmup"], samples=P["samples"], max_tree_depth=P["tree"], seed=args.seed
            )
            entry["nuts"] = summarize(s)
            entry["nuts"]["divergences"] = s["_diverging"]
            entry["recon_nuts"] = recon_corr_all(
                s["c1_mean"], ev, rhat_ev, emb, kvec, kmag, truth_delta, truth_u, truth_psi, dist, in_hole
            )
            for k, tk in (("om", "om"), ("bs8", "beffs8"), ("fs8", "fs8")):
                entry["nuts"][k]["pull"] = (entry["nuts"][k]["mean"] - truth[tk]) / entry["nuts"][k]["std"]
        if v == "M-pp":
            b1_raw = model.run_b1_multipoles(suff)
            b1 = {k: b1_raw[k] for k in ("om", "bs8", "fs8")}
            for k, tk in (("om", "om"), ("bs8", "beffs8"), ("fs8", "fs8")):
                b1[k]["pull"] = (b1[k]["mean"] - truth[tk]) / b1[k]["std"]
            results["variants"]["B1-multipoles"] = {"vi": b1}
            print(f"[B1-multipoles] vi={json.dumps(b1)}", flush=True)
        entry["seconds"] = time.time() - tv
        results["variants"][v] = entry
        print(f"[{v}] ({entry['seconds']:.1f}s) vi={json.dumps(entry['vi'])}", flush=True)
        print(f"   recon_vi(u_rad)={json.dumps(entry['recon_vi']['u_rad'])}", flush=True)
        del suff, vi

    if not args.selftest:
        d_b3, psi_b3, u_b3 = model.run_b3_zeldovich(
            gal, ran, ev, rhat_ev, P["mock"]["N"], P["mock"]["L"], P["R_s"],
            truth["beffs8"], truth["fs8"], P["k_max"], k_min=k_min_rec
        )
        results["variants"]["B3-FFT"] = {
            "recon": {
                "delta": _corr_by_bins(d_b3, truth_delta, dist, in_hole),
                "u_rad": _corr_by_bins(u_b3, truth_u, dist, in_hole),
                "psi_3d": _corr_by_bins(psi_b3, truth_psi, dist, in_hole),
            }
        }
        print(f"[B3-FFT] recon(u_rad)={json.dumps(results['variants']['B3-FFT']['recon']['u_rad'])}", flush=True)

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[done] {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
