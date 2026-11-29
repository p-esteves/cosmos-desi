"""Preregistered DESI DR1 LRG NGC sub-volume loader and inference pipeline.

Sub-volumes (all in LRG1 redshift shell 0.40 <= z <= 0.60, disjoint in RA):
    NGC-West : RA in [135, 175] deg, Dec in [0, 30] deg
    NGC-Mid  : RA in [175, 215] deg, Dec in [0, 30] deg
    NGC-East : RA in [215, 255] deg, Dec in [0, 30] deg

Uses official DESI DR1 LSS clustering data and random catalogs with exact combined
completeness * systematics * FKP weights (WEIGHT * WEIGHT_FKP) and exact w^2
shot-noise covariance (`weight_mode='per_object'`).
"""

from pathlib import Path
import urllib.request
import numpy as np
from astropy.io import fits

from . import basis, cosmo, geometry, model

DESI_RAN_BASE_URL = (
    "https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5"
)

PREREGISTERED_PATCHES = {
    "NGC-West": {"ra_min": 135.0, "ra_max": 175.0, "dec_min": 0.0, "dec_max": 30.0, "z_min": 0.40, "z_max": 0.60},
    "NGC-Mid": {"ra_min": 175.0, "ra_max": 215.0, "dec_min": 0.0, "dec_max": 30.0, "z_min": 0.40, "z_max": 0.60},
    "NGC-East": {"ra_min": 215.0, "ra_max": 255.0, "dec_min": 0.0, "dec_max": 30.0, "z_min": 0.40, "z_max": 0.60},
}


def ensure_desi_data(data_dir="data"):
    """Downloads DESI DR1 LRG NGC clustering galaxy catalog if absent."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    fname = "LRG_NGC_clustering.dat.fits"
    fpath = data_dir / fname
    if not fpath.exists() or fpath.stat().st_size < 50_000_000:
        url = f"{DESI_RAN_BASE_URL}/{fname}"
        print(f"[desi] downloading {url} -> {fpath}", flush=True)
        urllib.request.urlretrieve(url, str(fpath))
    return fpath


def ensure_desi_randoms(data_dir="data", indices=(0, 1)):
    """Downloads DESI DR1 LRG NGC clustering random FITS files into `data_dir` if absent."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx in indices:
        fname = f"LRG_NGC_{idx}_clustering.ran.fits"
        fpath = data_dir / fname
        if not fpath.exists() or fpath.stat().st_size < 100_000_000:
            url = f"{DESI_RAN_BASE_URL}/{fname}"
            print(f"[desi] downloading {url} -> {fpath}", flush=True)
            urllib.request.urlretrieve(url, str(fpath))
        paths.append(fpath)
    return paths


def _effective_patch_volume(ra_ran, dec_ran, r_min, r_max, patch_spec, ddeg=0.5):
    """Estimates the active survey volume inside the RA/Dec/r box via 0.5-deg pixel occupancy
    of the random catalog (accounts for footprint boundary & bright-star veto masks).
    """
    ra_edges = np.arange(patch_spec["ra_min"], patch_spec["ra_max"] + 1e-6, ddeg)
    sin_edges = np.linspace(
        np.sin(np.deg2rad(patch_spec["dec_min"])),
        np.sin(np.deg2rad(patch_spec["dec_max"])),
        max(2, int(round((patch_spec["dec_max"] - patch_spec["dec_min"]) / ddeg))),
    )
    h, _, _ = np.histogram2d(ra_ran, np.sin(np.deg2rad(dec_ran)), bins=[ra_edges, sin_edges])
    f_occ = float(np.mean(h > 0))
    omega_box = (
        np.deg2rad(patch_spec["ra_max"] - patch_spec["ra_min"])
        * (np.sin(np.deg2rad(patch_spec["dec_max"])) - np.sin(np.deg2rad(patch_spec["dec_min"])))
    )
    return f_occ * (omega_box / 3.0) * (r_max ** 3 - r_min ** 3), f_occ


def load_desi_catalog(fits_path, z_min=0.40, z_max=0.60, om_fid=0.315):
    """Loads RA, DEC, Z, WEIGHT, WEIGHT_FKP from a DESI clustering FITS file."""
    with fits.open(str(fits_path), memmap=True) as hdul:
        tab = hdul[1].data
        z = np.asarray(tab["Z"], dtype=np.float64)
        mask = (z >= z_min) & (z <= z_max) & np.isfinite(z)
        ra = np.asarray(tab["RA"][mask], dtype=np.float64)
        dec = np.asarray(tab["DEC"][mask], dtype=np.float64)
        z = z[mask]
        w = np.asarray(tab["WEIGHT"][mask], dtype=np.float64) * np.asarray(tab["WEIGHT_FKP"][mask], dtype=np.float64)
    pos = cosmo.radec_to_comoving(ra, dec, z, om=om_fid)
    return {"ra": ra, "dec": dec, "z": z, "w": w, "pos": pos}


def build_desi_patch_data(
    dat_cat,
    ran_cat,
    patch_spec,
    k_max=0.075,
    k_min_fit=0.016,
    k_fit=None,
    pad=50.0,
    R_s=10.0,
    n_ric_shells=1,
):
    """Extracts a preregistered DESI sub-volume and accumulates unbinned radial Kaiser moments
    plus exact w^2 shot-noise moments and optional rank-B Radial Integral Constraint (`n_ric_shells`).
    """
    def _cut(cat):
        m = (
            (cat["ra"] >= patch_spec["ra_min"])
            & (cat["ra"] < patch_spec["ra_max"])
            & (cat["dec"] >= patch_spec["dec_min"])
            & (cat["dec"] < patch_spec["dec_max"])
            & (cat["z"] >= patch_spec["z_min"])
            & (cat["z"] <= patch_spec["z_max"])
        )
        return cat["pos"][m], cat["w"][m], cat["ra"][m], cat["dec"][m], cat["z"][m]

    gal_pos, gal_w, gal_ra, gal_dec, gal_z = _cut(dat_cat)
    ran_pos, ran_w, ran_ra, ran_dec, ran_z = _cut(ran_cat)
    return build_patch_data_from_arrays(
        gal_pos=gal_pos, gal_w=gal_w, ran_pos=ran_pos, ran_w=ran_w,
        ran_ra=ran_ra, ran_dec=ran_dec, gal_z=gal_z, patch_spec=patch_spec,
        k_max=k_max, k_min_fit=k_min_fit, k_fit=k_fit, pad=pad, R_s=R_s,
        n_ric_shells=n_ric_shells,
    )


def build_patch_data_from_arrays(
    gal_pos,
    gal_w,
    ran_pos,
    ran_w,
    ran_ra,
    ran_dec,
    patch_spec,
    gal_z=None,
    z_eff_override=None,
    k_max=0.070,
    k_min_fit=0.016,
    k_fit=0.055,
    pad=50.0,
    R_s=10.0,
    n_ric_shells=1,
):
    """Accumulates unbinned radial Kaiser moments, w^2 shot-noise moments, and optional
    Radial Integral Constraint shells from pre-cut (gal_pos, gal_w, ran_pos, ran_w) arrays.
    """
    gal_w = np.asarray(gal_w, dtype=np.float64)
    ran_w = np.asarray(ran_w, dtype=np.float64)
    # Normalize weights to mean 1 on randoms so numerical conditioning matches unweighted catalogs
    w_norm = float(np.mean(ran_w))
    gal_w = gal_w / w_norm
    ran_w = ran_w / w_norm

    r_ran = np.linalg.norm(ran_pos, axis=1)
    r_min, r_max = float(r_ran.min()), float(r_ran.max())
    v_surv, f_occ = _effective_patch_volume(ran_ra, ran_dec, r_min, r_max, patch_spec)

    emb = basis.make_embedding(np.concatenate([gal_pos, ran_pos], axis=0), pad)
    kvec, kmag = basis.build_modes(emb, k_max)
    observer = np.zeros(3, dtype=np.float64)
    shell_edges = basis.make_radial_shell_edges(r_ran, n_ric_shells, weights=ran_w)

    rhat_g, r_g = basis.los(gal_pos, "radial", observer=observer)
    ar_g = geometry.alpha_over_r(r_ran, r_g, weights=ran_w)
    if shell_edges is not None:
        d_g, e_g, gal_ric = basis.accumulate_catalog_vectors(
            gal_pos, gal_w, emb, kvec, kmag, rhat_g, ar_g, r=r_g, shell_edges=shell_edges
        )
    else:
        d_g, e_g = basis.accumulate_catalog_vectors(gal_pos, gal_w, emb, kvec, kmag, rhat_g, ar_g)
        gal_ric = None

    rhat_r, r_r = basis.los(ran_pos, "radial", observer=observer)
    ar_r = geometry.alpha_over_r(r_ran, r_r, weights=ran_w)
    if shell_edges is not None:
        d_r, e_r, M_DD, M_DE, M_EE, w2_info, ric_info = basis.accumulate_random_moments(
            ran_pos, ran_w, emb, kvec, kmag, rhat_r, ar_r, return_w2=True, r=r_r, shell_edges=shell_edges
        )
    else:
        d_r, e_r, M_DD, M_DE, M_EE, w2_info = basis.accumulate_random_moments(
            ran_pos, ran_w, emb, kvec, kmag, rhat_r, ar_r, return_w2=True
        )
        ric_info = None

    axis = np.mean(rhat_r, axis=0)
    axis /= np.linalg.norm(axis)
    if z_eff_override is not None:
        z_eff = float(z_eff_override)
    elif gal_z is not None:
        z_eff = float(np.sum((gal_w ** 2) * gal_z) / np.sum(gal_w ** 2))
    else:
        z_eff = 0.5 * (patch_spec["z_min"] + patch_spec["z_max"])
    k_fit_val = float(0.75 * k_max) if k_fit is None else float(k_fit)

    return {
        "d_g": d_g,
        "e_g": e_g,
        "d_r": d_r,
        "e_r": e_r,
        "M_DD": M_DD,
        "M_DE": M_DE,
        "M_EE": M_EE,
        "w2_info": w2_info,
        "ric_info": ric_info,
        "gal_ric": gal_ric,
        "n_ric_shells": int(n_ric_shells),
        "sum_wg2": float(np.sum(gal_w ** 2)),
        "weight_mode": "per_object",
        "ng_w": float(np.sum(gal_w)),
        "nr_w": float(np.sum(ran_w)),
        "n_points_g": int(len(gal_pos)),
        "n_points_r": int(len(ran_pos)),
        "kvec": kvec.astype(np.float32),
        "kmag": kmag.astype(np.float32),
        "axis": axis.astype(np.float32),
        "f_vol": float(v_surv / emb.volume),
        "v_surv": float(v_surv),
        "f_occ": float(f_occ),
        "z_eff": z_eff,
        "k_max": float(k_max),
        "k_min_fit": float(k_min_fit),
        "k_fit": k_fit_val,
        "k_min_rec": 0.020,
        "volume": emb.volume,
        "R_s": float(R_s),
    }


def pack_posterior(s, keys, max_draws=400):
    """Packs MCMC posterior samples into summary statistics, covariance, and thinned draws."""
    out = {
        "rhat": s.get("_rhat", {}),
        "ess": s.get("_ess", {}),
        "divergences": int(s.get("_diverging", -1)),
        "sampler": s.get("_sampler", "nuts"),
    }
    arr = np.column_stack([s[k] for k in keys])
    out["cov"] = np.cov(arr, rowvar=False).tolist()
    idx_sub = np.linspace(0, len(arr) - 1, min(max_draws, len(arr)), dtype=int)
    out["draws"] = {k: np.asarray(s[k], dtype=np.float64)[idx_sub].tolist() for k in keys}
    for k in keys:
        v = np.asarray(s[k], dtype=np.float64)
        out[k] = {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "q16": float(np.quantile(v, 0.158655)),
            "q50": float(np.median(v)),
            "q84": float(np.quantile(v, 0.841345)),
        }
    return out


def run_desi_patch(
    data,
    warmup=300,
    samples=400,
    num_chains=4,
    seed=0,
    b1_cov_override=None,
    return_suff=False,
):
    """Runs both free-f and GR-fixed 4-chain NUTS plus B1 multipoles (Wick and optional Hartlap)
    on one DESI sub-volume.
    """
    suff = model.precompute_sufficient_operators(data)
    z_eff = float(data["z_eff"])

    vi_free = model.run_vi(suff, compute_mode=False)
    nuts_free = model.run_nuts(
        suff, vi_res=vi_free, warmup=warmup, samples=samples,
        num_chains=num_chains, seed=seed, compute_mode=False,
    )

    vi_gr = model.run_vi(suff, compute_mode=False, gr_fixed=True, z_eff=z_eff)
    nuts_gr = model.run_nuts(
        suff, vi_res=vi_gr, warmup=warmup, samples=samples,
        num_chains=num_chains, seed=seed + 100, gr_fixed=True, z_eff=z_eff, compute_mode=False,
    )

    b1_ops_wick = model.prepare_b1_operators(suff, n_bins=6)
    b1_free = model.run_b1_nuts(suff, b1_ops=b1_ops_wick, warmup=warmup, samples=samples, num_chains=num_chains, seed=seed + 200)
    b1_gr = model.run_b1_nuts(
        suff, b1_ops=b1_ops_wick, warmup=warmup, samples=samples, num_chains=num_chains, seed=seed + 300, gr_fixed=True, z_eff=z_eff
    )

    res = {
        "n_gal": int(data["n_points_g"]),
        "n_ran": int(data["n_points_r"]),
        "n_ric_shells": int(data.get("n_ric_shells", 1)),
        "z_eff": z_eff,
        "v_surv": float(data["v_surv"]),
        "f_occ": float(data["f_occ"]),
        "f_vol": float(data["f_vol"]),
        "K_slepian": int(suff["K_slepian"]),
        "cond_Q": float(suff["cond_Q"]),
        "unbinned_free": pack_posterior(nuts_free, ("om", "bs8", "fs8")),
        "unbinned_gr": pack_posterior(nuts_gr, ("om", "s8", "b", "bs8", "fs8")),
        "b1_free": pack_posterior(b1_free, ("om", "bs8", "fs8")),
        "b1_gr": pack_posterior(b1_gr, ("om", "s8", "b", "bs8", "fs8")),
    }
    b1_ops_hartlap = None
    if b1_cov_override is not None:
        b1_ops_hartlap = model.prepare_b1_operators(suff, n_bins=6, cov_override=b1_cov_override)
        b1h_free = model.run_b1_nuts(
            suff, b1_ops=b1_ops_hartlap, warmup=warmup, samples=samples, num_chains=num_chains, seed=seed + 400
        )
        b1h_gr = model.run_b1_nuts(
            suff, b1_ops=b1_ops_hartlap, warmup=warmup, samples=samples, num_chains=num_chains, seed=seed + 500,
            gr_fixed=True, z_eff=z_eff,
        )
        res["b1_hartlap_free"] = pack_posterior(b1h_free, ("om", "bs8", "fs8"))
        res["b1_hartlap_gr"] = pack_posterior(b1h_gr, ("om", "s8", "b", "bs8", "fs8"))

    if return_suff:
        return res, suff, b1_ops_wick, b1_ops_hartlap
    return res


def run_desi_joint(
    suffs,
    z_effs,
    b1_ops_wick_list=None,
    b1_ops_hartlap_list=None,
    warmup=300,
    samples=400,
    num_chains=4,
    seed=9500,
):
    """Runs joint multi-patch 4-chain NUTS (summing log-likelihoods under a single prior)
    for both the Slepian point-process model and B1 multipoles (free-f and GR).
    """
    z_comb = float(np.mean(z_effs))
    j_free = model.run_nuts_joint(
        suffs, warmup=warmup, samples=samples, num_chains=num_chains, seed=seed, gr_fixed=False
    )
    j_gr = model.run_nuts_joint(
        suffs, warmup=warmup, samples=samples, num_chains=num_chains, seed=seed + 100,
        gr_fixed=True, z_effs=z_effs, z_eff_comb=z_comb,
    )
    out = {
        "z_eff_comb": z_comb,
        "unbinned_free": pack_posterior(j_free, ("om", "bs8", "fs8")),
        "unbinned_gr": pack_posterior(j_gr, ("om", "s8", "b", "bs8", "fs8")),
    }
    if b1_ops_wick_list is not None:
        jb1_free = model.run_b1_nuts_joint(
            suffs, b1_ops_list=b1_ops_wick_list, warmup=warmup, samples=samples,
            num_chains=num_chains, seed=seed + 200, gr_fixed=False,
        )
        jb1_gr = model.run_b1_nuts_joint(
            suffs, b1_ops_list=b1_ops_wick_list, warmup=warmup, samples=samples,
            num_chains=num_chains, seed=seed + 300, gr_fixed=True, z_effs=z_effs, z_eff_comb=z_comb,
        )
        out["b1_wick_free"] = pack_posterior(jb1_free, ("om", "bs8", "fs8"))
        out["b1_wick_gr"] = pack_posterior(jb1_gr, ("om", "s8", "b", "bs8", "fs8"))
    if b1_ops_hartlap_list is not None and all(x is not None for x in b1_ops_hartlap_list):
        jb1h_free = model.run_b1_nuts_joint(
            suffs, b1_ops_list=b1_ops_hartlap_list, warmup=warmup, samples=samples,
            num_chains=num_chains, seed=seed + 400, gr_fixed=False,
        )
        jb1h_gr = model.run_b1_nuts_joint(
            suffs, b1_ops_list=b1_ops_hartlap_list, warmup=warmup, samples=samples,
            num_chains=num_chains, seed=seed + 500, gr_fixed=True, z_effs=z_effs, z_eff_comb=z_comb,
        )
        out["b1_hartlap_free"] = pack_posterior(jb1h_free, ("om", "bs8", "fs8"))
        out["b1_hartlap_gr"] = pack_posterior(jb1h_gr, ("om", "s8", "b", "bs8", "fs8"))
    return out
