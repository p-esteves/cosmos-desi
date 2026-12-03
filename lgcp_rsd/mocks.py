"""Independent forward model for validation: 2LPT + quadratic Eulerian bias + radial RSD + FoG.

This generator shares only the linear power spectrum with the inference model. Dynamics
(2LPT), nonlinear bias (b2), discreteness, fingers of God, BAO wiggles and the survey mask
are absent from the inference model, so any bias they cause is a genuine misspecification error.

Conventions (Scoccimarro 1998; Crocce, Pueblas & Scoccimarro 2006):
    x = q + Psi1 + Psi2,   Psi1 = -grad phi1,  lap phi1 = delta_L(q, z)
                           Psi2 = -(3/7) grad phi2,
                           lap phi2 = sum_{i<j} [phi1_ii phi1_jj - phi1_ij^2]
    v / (aH) = f1 Psi1 + f2 Psi2
"""

import numpy as np
import jax.numpy as jnp

from . import cosmo


def _kgrid(N, L):
    k1 = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)
    kz = 2.0 * np.pi * np.fft.rfftfreq(N, d=L / N)
    kx, ky, kz = np.meshgrid(k1, k1, kz, indexing="ij")
    return kx, ky, kz


def linear_field_k(N, L, om, s8, z, rng, use_wiggle=True):
    """DFT of the linear density at redshift z (rfft layout), complex64."""
    kx, ky, kz = _kgrid(N, L)
    k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    pk = np.zeros_like(k)
    nz = k > 0
    dz = float(cosmo.growth_D(z, om))
    pk_fn = cosmo.plin_wiggle if use_wiggle else cosmo.plin
    k_nz = k[nz]
    k_tab = np.geomspace(float(k_nz.min()) * 0.99, float(k_nz.max()) * 1.01, 1024)
    pk_tab = np.asarray(pk_fn(jnp.asarray(k_tab, dtype=jnp.float32), om, s8), dtype=np.float64)
    pk[nz] = np.exp(np.interp(np.log(k_nz), np.log(k_tab), np.log(np.maximum(pk_tab, 1e-30)))) * (dz ** 2)
    noise = rng.standard_normal((N, N, N)).astype(np.float32)
    dk = np.fft.rfftn(noise, axes=(0, 1, 2)) * np.sqrt(pk * (N ** 3) / (L ** 3))
    dk[0, 0, 0] = 0.0
    return dk.astype(np.complex64)


def lpt2_displacements(dk, N, L):
    kx, ky, kz = _kgrid(N, L)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    phi1 = -dk / k2
    ks = (kx, ky, kz)
    ax = (0, 1, 2)
    # second derivatives phi1_ij = -k_i k_j phi1
    d = {}
    for i in range(3):
        for j in range(i, 3):
            d[(i, j)] = np.fft.irfftn(-ks[i] * ks[j] * phi1, s=(N, N, N), axes=ax).astype(np.float32)
    src2 = (d[(0, 0)] * d[(1, 1)] + d[(0, 0)] * d[(2, 2)] + d[(1, 1)] * d[(2, 2)]
            - d[(0, 1)] ** 2 - d[(0, 2)] ** 2 - d[(1, 2)] ** 2)
    del d
    phi2 = -np.fft.rfftn(src2, axes=ax) / k2
    phi2[0, 0, 0] = 0.0
    psi1 = np.stack([np.fft.irfftn(-1j * ks[i] * phi1, s=(N, N, N), axes=ax) for i in range(3)], axis=-1).astype(np.float32)
    psi2 = np.stack([np.fft.irfftn(-(3.0 / 7.0) * 1j * ks[i] * phi2, s=(N, N, N), axes=ax) for i in range(3)], axis=-1).astype(np.float32)
    return psi1, psi2


def cic_density(pos, N, L):
    """CIC overdensity of particles on an N^3 periodic grid."""
    g = np.mod(pos, L) / (L / N)
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    rho = np.zeros(N ** 3, dtype=np.float64)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                idx = np.ravel_multi_index(((i0[:, 0] + dx) % N, (i0[:, 1] + dy) % N, (i0[:, 2] + dz) % N), (N, N, N))
                rho += np.bincount(idx, weights=w, minlength=N ** 3)
    rho = rho.reshape(N, N, N)
    return (rho / rho.mean() - 1.0).astype(np.float32)


def gaussian_smooth(field, L, R):
    N = field.shape[0]
    kx, ky, kz = _kgrid(N, L)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    ax = (0, 1, 2)
    return np.fft.irfftn(np.fft.rfftn(field, axes=ax) * np.exp(-0.5 * k2 * R ** 2), s=field.shape, axes=ax).astype(np.float32)


def make_mock(cfg, survey, rng, use_wiggle=None):
    """Generates one galaxy catalog in redshift space inside `survey`.

    cfg keys: N, L, om, s8, z, b1, b2, nbar, R_bias, sigma_fog (and optional use_wiggle).
    Uses exact Poisson multiplicity sampling on Eulerian-biased dark matter particles
    (zero probability clipping) followed by radial RSD + FoG and radial selection at true
    real-space distance `rx`.
    """
    N, L, om, s8, z = cfg["N"], cfg["L"], cfg["om"], cfg["s8"], cfg["z"]
    if use_wiggle is None:
        use_wiggle = bool(cfg.get("use_wiggle", True))
    dk = linear_field_k(N, L, om, s8, z, rng, use_wiggle=use_wiggle)
    psi1, psi2 = lpt2_displacements(dk, N, L)

    q = (np.stack(np.meshgrid(*(np.arange(N),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)) * (L / N)
    psi1 = psi1.reshape(-1, 3)
    psi2 = psi2.reshape(-1, 3)
    x = np.mod(q + psi1 + psi2, L).astype(np.float32)

    f1 = float(cfg["f_override"]) if "f_override" in cfg else float(cosmo.growth_f(z, om))
    f2 = float(cosmo.growth_f2(z, om))
    vel = (f1 * psi1 + f2 * psi2).astype(np.float32)  # v / (aH), Mpc/h
    del psi1, psi2, q

    # Quadratic Eulerian bias on the smoothed evolved matter field
    dm = gaussian_smooth(cic_density(x, N, L), L, cfg["R_bias"])
    idx = np.ravel_multi_index(np.rint(x / (L / N)).astype(np.int64).T % N, (N, N, N))
    dpart = dm.ravel()[idx]
    w = 1.0 + (cfg["b1"] - 1.0) * dpart + 0.5 * cfg["b2"] * (dpart ** 2 - np.mean(dm ** 2))
    w = np.clip(w, 0.0, None)
    p = cfg["nbar"] * (L ** 3 / N ** 3) * (w / w.mean())

    # Poisson multiplicity sampling: unbiased even in dense peaks where p > 1
    counts = rng.poisson(np.maximum(p, 0.0))
    idx_rep = np.repeat(np.arange(len(p)), counts)
    xg = x[idx_rep].astype(np.float64)
    vg = vel[idx_rep].astype(np.float64)

    multi = counts[idx_rep] > 1
    if np.any(multi):
        jitter = rng.uniform(-0.1, 0.1, size=(int(np.sum(multi)), 3)) * (L / N)
        xg[multi] = np.mod(xg[multi] + jitter, L)

    # Radial RSD + FoG along the line of sight
    d = xg - survey.observer[None, :]
    rx = np.linalg.norm(d, axis=1)
    rhat = d / rx[:, None]
    vlos = np.sum(vg * rhat, axis=1) + cfg["sigma_fog"] * rng.standard_normal(len(xg))
    sg = xg + vlos[:, None] * rhat

    # Footprint (in redshift space) + radial selection thinning at true distance rx
    keep = survey.in_footprint(sg)
    keep &= rng.uniform(size=len(sg)) < survey.sel(rx)

    dz = float(cosmo.growth_D(z, om))
    return {
        "s": sg[keep], "x": xg[keep], "x_all": xg, "dk": dk,
        "truth": {
            "om": om, "s8": s8, "b1": cfg["b1"], "b2": cfg["b2"], "f": f1,
            "fs8": f1 * s8 * dz, "b1s8": cfg["b1"] * s8 * dz, "D": dz,
        },
    }


def effective_bias(x_gal, dk, N, L, k_max=0.05):
    """Large-scale bias b_eff = P_gL / P_LL from real-space galaxies (full box) at k < k_max."""
    gal = cic_density(x_gal, N, L)
    gk = np.fft.rfftn(gal)
    kx, ky, kz = _kgrid(N, L)
    k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    m = (k > 0) & (k < k_max)
    return float(np.sum((gk * np.conj(dk)).real[m]) / np.sum((np.abs(dk) ** 2)[m]))


def true_linear_field_at(points, dk, N, L, k_max, R_s):
    """Band-limited (|k| < k_max), smoothed (exp(-k^2 R_s^2 / 2)) linear field at points (trilinear)."""
    from scipy.ndimage import map_coordinates
    kx, ky, kz = _kgrid(N, L)
    k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    filt = (k < k_max) * np.exp(-0.5 * k ** 2 * R_s ** 2)
    grid = np.fft.irfftn(dk * filt, s=(N, N, N), axes=(0, 1, 2))
    coords = (np.mod(points, L) / (L / N)).T  # grid node i sits at x = i * L / N
    return map_coordinates(grid, coords, order=1, mode="grid-wrap")


def true_displacement_at(points, dk, N, L, k_max, R_s, k_min=0.0):
    """Band-limited (k_min < |k| < k_max), smoothed (exp(-k^2 R_s^2 / 2)) linear 3D displacement
    vector psi_1(x) at points (trilinear), returned as shape (N_pts, 3).
    """
    from scipy.ndimage import map_coordinates
    kx, ky, kz = _kgrid(N, L)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k = np.sqrt(k2)
    k2_safe = np.where(k2 > 0, k2, 1.0)
    filt = (k > k_min) * (k < k_max) * np.exp(-0.5 * k2 * R_s ** 2)
    phi_k = -dk * filt / k2_safe
    phi_k[0, 0, 0] = 0.0
    coords = (np.mod(points, L) / (L / N)).T
    ks = (kx, ky, kz)
    psi = np.empty((len(points), 3), dtype=np.float32)
    for a in range(3):
        grid_a = np.fft.irfftn(-1j * ks[a] * phi_k, s=(N, N, N), axes=(0, 1, 2))
        psi[:, a] = map_coordinates(grid_a, coords, order=1, mode="grid-wrap")
    return psi


def sample_cox_catalog(cand, delta, sig2, rng, n_target, link="exp", normalize_mean=False):
    """Draws an inhomogeneous Poisson catalog from candidate points under either
    log-Gaussian (`link='exp'`) or linear (`link='linear'`) intensity.

    Uses Lewis-Shedler thinning when p_acc <= 1, falling back cleanly to Poisson
    multiplicity sampling if any candidate exceeds p_acc = 1.
    """
    if link == "exp":
        lam_rel = np.exp(np.clip(delta - 0.5 * sig2, -6.0, 4.0))
    elif link == "linear":
        lam_rel = np.clip(1.0 + delta, 0.0, None)
    else:
        raise ValueError(f"Unknown Cox link: {link}")

    denom = float(np.mean(lam_rel)) if normalize_mean else 1.0
    p_acc = (float(n_target) / len(cand)) * (lam_rel / max(denom, 1e-12))
    if p_acc.max() <= 1.0:
        return cand[rng.uniform(size=len(cand)) < p_acc]
    counts = rng.poisson(np.maximum(p_acc, 0.0))
    return np.repeat(cand, counts, axis=0)


def make_shuffled_randoms(gal_pos, ran_pos_template, observer, rng, gal_w=None, ran_w_template=None):
    """Creates shuffled-redshift randoms (de Mattia & Ruhlmann-Kleider 2019; DESI DR1):
    keeps angular directions from `ran_pos_template` and assigns radial distances drawn
    with replacement from `gal_pos` so the random n(r) matches the galaxy catalog.

    When `gal_w` is provided, returns `(ran_shuf_pos, ran_shuf_w)` where weights are paired
    with the drawn galaxies (modulated by any angular weight ratio from `ran_w_template` if given).
    Otherwise returns `ran_shuf_pos`.
    """
    obs = np.asarray(observer, dtype=np.float64)
    r_gal = np.linalg.norm(np.asarray(gal_pos, dtype=np.float64) - obs[None, :], axis=1)
    d_ran = np.asarray(ran_pos_template, dtype=np.float64) - obs[None, :]
    r_ran_t = np.linalg.norm(d_ran, axis=1)
    rhat_ran = d_ran / np.maximum(r_ran_t[:, None], 1e-12)

    n_ran = len(rhat_ran)
    idx = rng.integers(0, len(r_gal), size=n_ran)
    r_draw = r_gal[idx]
    ran_shuf = obs[None, :] + r_draw[:, None] * rhat_ran
    if gal_w is None:
        return ran_shuf
    gw = np.asarray(gal_w, dtype=np.float64)
    rw_shuf = gw[idx].copy()
    if ran_w_template is not None:
        rw_t = np.asarray(ran_w_template, dtype=np.float64)
        # Preserve relative angular weight variation around unity if present
        rw_shuf = rw_shuf * (rw_t / max(float(np.mean(rw_t)), 1e-12))
    return ran_shuf, rw_shuf


def build_desi_footprint_model(ran_ra, ran_dec, ran_pos, ran_w, patch_spec, gal_r=None, gal_w=None, ddeg=0.25, n_rbins=25):
    """Extracts a reusable angular occupancy mask, radial selection curve p_sel(r),
    and radial-binned galaxy weight templates from a real DESI DR1 patch catalog.
    """
    ra_edges = np.arange(patch_spec["ra_min"], patch_spec["ra_max"] + 1e-6, ddeg)
    sin_lo = np.sin(np.deg2rad(patch_spec["dec_min"]))
    sin_hi = np.sin(np.deg2rad(patch_spec["dec_max"]))
    n_dec = max(2, int(round((patch_spec["dec_max"] - patch_spec["dec_min"]) / ddeg)))
    sin_edges = np.linspace(sin_lo, sin_hi, n_dec + 1)

    h_ang, _, _ = np.histogram2d(ran_ra, np.sin(np.deg2rad(ran_dec)), bins=[ra_edges, sin_edges])
    ang_mask = h_ang > 0
    p_ang = h_ang / max(float(np.max(h_ang)), 1.0)

    r_ran = np.linalg.norm(ran_pos, axis=1)
    r_min, r_max = float(r_ran.min()), float(r_ran.max())
    r_edges = np.linspace(r_min, r_max, n_rbins + 1)
    r_cen = 0.5 * (r_edges[:-1] + r_edges[1:])
    cnt_r, _ = np.histogram(r_ran, bins=r_edges)
    # Volume element proportional to r^2 dr
    nbar_r = cnt_r / np.maximum((r_cen ** 2) * (r_edges[1:] - r_edges[:-1]), 1e-12)
    p_sel = nbar_r / max(float(np.max(nbar_r)), 1e-12)

    c_patch = 0.5 * (ran_pos.min(axis=0) + ran_pos.max(axis=0))
    ext = ran_pos.max(axis=0) - ran_pos.min(axis=0)

    # Radial-binned empirical galaxy weight pool (falls back to random weights if gal_w absent)
    w_ref_r = r_ran if gal_r is None else np.asarray(gal_r, dtype=np.float64)
    w_ref_w = np.asarray(ran_w if gal_w is None else gal_w, dtype=np.float64)
    w_edges = np.linspace(r_min, r_max, 9)
    w_pools = []
    for bi in range(len(w_edges) - 1):
        mb = (w_ref_r >= w_edges[bi]) & (w_ref_r <= w_edges[bi + 1])
        w_pools.append(w_ref_w[mb] if np.sum(mb) > 10 else w_ref_w)

    return {
        "patch_spec": dict(patch_spec),
        "ra_edges": ra_edges,
        "sin_edges": sin_edges,
        "ang_mask": ang_mask,
        "p_ang": p_ang,
        "r_min": r_min,
        "r_max": r_max,
        "r_cen": r_cen,
        "p_sel": p_sel,
        "c_patch": c_patch,
        "extent": ext,
        "w_edges": w_edges,
        "w_pools": w_pools,
        "ran_pos": np.asarray(ran_pos, dtype=np.float64),
        "ran_w": np.asarray(ran_w, dtype=np.float64),
    }


def make_desi_patch_mock(cfg, fp_model, rng, n_gal_target=None, shuffle_randoms=True):
    """Generates one independent 2LPT+b2+BAO+FoG galaxy mock carved into a real DESI patch
    footprint with matching angular mask, radial n(z), empirical WEIGHT*WEIGHT_FKP weights,
    and optional shuffled-redshift randoms.
    """
    N = int(cfg["N"])
    min_L = float(np.max(fp_model["extent"])) + 120.0
    L = max(float(cfg["L"]), min_L)
    om, s8, z = float(cfg["om"]), float(cfg["s8"]), float(cfg["z"])
    use_wiggle = bool(cfg.get("use_wiggle", True))

    dk = linear_field_k(N, L, om, s8, z, rng, use_wiggle=use_wiggle)
    psi1, psi2 = lpt2_displacements(dk, N, L)

    q = (np.stack(np.meshgrid(*(np.arange(N),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)) * (L / N)
    psi1 = psi1.reshape(-1, 3)
    psi2 = psi2.reshape(-1, 3)
    x = np.mod(q + psi1 + psi2, L).astype(np.float32)

    f1 = float(cfg["f_override"]) if "f_override" in cfg else float(cosmo.growth_f(z, om))
    f2 = float(cosmo.growth_f2(z, om))
    vel = (f1 * psi1 + f2 * psi2).astype(np.float32)
    del psi1, psi2, q

    dm = gaussian_smooth(cic_density(x, N, L), L, cfg["R_bias"])
    idx = np.ravel_multi_index(np.rint(x / (L / N)).astype(np.int64).T % N, (N, N, N))
    dpart = dm.ravel()[idx]
    w_bias = 1.0 + (cfg["b1"] - 1.0) * dpart + 0.5 * cfg["b2"] * (dpart ** 2 - np.mean(dm ** 2))
    w_bias = np.clip(w_bias, 0.0, None)

    nbar_use = float(cfg["nbar"])
    p = nbar_use * (L ** 3 / N ** 3) * (w_bias / max(float(w_bias.mean()), 1e-12))
    counts = rng.poisson(np.maximum(p, 0.0))
    idx_rep = np.repeat(np.arange(len(p)), counts)
    xg_box = x[idx_rep].astype(np.float64)
    vg = vel[idx_rep].astype(np.float64)

    multi = counts[idx_rep] > 1
    if np.any(multi):
        jitter = rng.uniform(-0.1, 0.1, size=(int(np.sum(multi)), 3)) * (L / N)
        xg_box[multi] = np.mod(xg_box[multi] + jitter, L)

    # Translate periodic box center to DESI patch centroid (observer stays at origin [0, 0, 0])
    shift = fp_model["c_patch"] - 0.5 * L
    xg = xg_box + shift[None, :]
    rx = np.linalg.norm(xg, axis=1)
    rhat = xg / np.maximum(rx[:, None], 1e-12)
    vlos = np.sum(vg * rhat, axis=1) + float(cfg["sigma_fog"]) * rng.standard_normal(len(xg))
    sg = xg + vlos[:, None] * rhat

    # Redshift-space spherical coordinates and DESI patch angular + radial footprint cut
    rs = np.linalg.norm(sg, axis=1)
    rhat_s = sg / np.maximum(rs[:, None], 1e-12)
    ra_s = np.mod(np.rad2deg(np.arctan2(rhat_s[:, 1], rhat_s[:, 0])), 360.0)
    sin_dec_s = np.clip(rhat_s[:, 2], -1.0, 1.0)
    dec_s = np.rad2deg(np.arcsin(sin_dec_s))

    ps = fp_model["patch_spec"]
    keep = (
        (ra_s >= ps["ra_min"]) & (ra_s < ps["ra_max"])
        & (dec_s >= ps["dec_min"]) & (dec_s < ps["dec_max"])
        & (rs >= fp_model["r_min"]) & (rs <= fp_model["r_max"])
    )
    idx_keep = np.where(keep)[0]
    if len(idx_keep) > 0:
        ia = np.searchsorted(fp_model["ra_edges"], ra_s[idx_keep], side="right") - 1
        ib = np.searchsorted(fp_model["sin_edges"], sin_dec_s[idx_keep], side="right") - 1
        ia = np.clip(ia, 0, fp_model["ang_mask"].shape[0] - 1)
        ib = np.clip(ib, 0, fp_model["ang_mask"].shape[1] - 1)
        p_ang = fp_model["p_ang"][ia, ib]
        sel_p = np.interp(
            rx[idx_keep], fp_model["r_cen"], fp_model["p_sel"],
            left=float(fp_model["p_sel"][0]), right=float(fp_model["p_sel"][-1]),
        )
        keep_sub = rng.uniform(size=len(idx_keep)) < (p_ang * sel_p)
        idx_keep = idx_keep[keep_sub]

    gal_pos = sg[idx_keep]
    gal_r = rs[idx_keep]
    if n_gal_target is not None and len(gal_pos) > int(1.05 * n_gal_target):
        sub_sel = rng.choice(len(gal_pos), size=int(n_gal_target), replace=False)
        gal_pos = gal_pos[sub_sel]
        gal_r = gal_r[sub_sel]

    # Sample empirical DESI weights matched by radial bin
    gal_w = np.ones(len(gal_pos), dtype=np.float64)
    w_bins = np.clip(np.searchsorted(fp_model["w_edges"], gal_r, side="right") - 1, 0, len(fp_model["w_pools"]) - 1)
    for bi, pool in enumerate(fp_model["w_pools"]):
        mb = w_bins == bi
        if np.any(mb):
            gal_w[mb] = pool[rng.integers(0, len(pool), size=int(np.sum(mb)))]

    if shuffle_randoms:
        ran_pos, ran_w = make_shuffled_randoms(
            gal_pos, fp_model["ran_pos"], np.zeros(3), rng, gal_w=gal_w
        )
    else:
        ran_pos = fp_model["ran_pos"].copy()
        ran_w = fp_model["ran_w"].copy()

    dz = float(cosmo.growth_D(z, om))
    b_eff = effective_bias(xg_box, dk, N, L)
    return {
        "s": gal_pos,
        "w": gal_w,
        "ran_s": ran_pos,
        "ran_w": ran_w,
        "truth": {
            "om": om, "s8": s8, "b1": cfg["b1"], "b2": cfg["b2"], "b_eff": b_eff,
            "f": f1, "fs8": f1 * s8 * dz, "b1s8": cfg["b1"] * s8 * dz, "beffs8": b_eff * s8 * dz, "D": dz,
        },
    }
