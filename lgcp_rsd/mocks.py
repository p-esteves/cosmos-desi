"""Independent forward model for validation: 2LPT + quadratic Eulerian bias + radial RSD + FoG.

This generator shares only the linear power spectrum with the inference model. Dynamics
(2LPT), nonlinear bias (b2), discreteness, fingers of God and the survey mask are absent
from the inference model, so any bias they cause is a genuine misspecification error.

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


def linear_field_k(N, L, om, s8, z, rng):
    """DFT of the linear density at redshift z (rfft layout), complex64."""
    kx, ky, kz = _kgrid(N, L)
    k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    pk = np.zeros_like(k)
    nz = k > 0
    dz = float(cosmo.growth_D(z, om))
    pk[nz] = np.asarray(cosmo.plin(jnp.asarray(k[nz]), om, s8)) * dz ** 2
    noise = rng.standard_normal((N, N, N)).astype(np.float32)
    dk = np.fft.rfftn(noise) * np.sqrt(pk * N ** 3 / L ** 3)
    dk[0, 0, 0] = 0.0
    return dk.astype(np.complex64)


def lpt2_displacements(dk, N, L):
    kx, ky, kz = _kgrid(N, L)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    phi1 = -dk / k2
    ks = (kx, ky, kz)
    # second derivatives phi1_ij = -k_i k_j phi1
    d = {}
    for i in range(3):
        for j in range(i, 3):
            d[(i, j)] = np.fft.irfftn(-ks[i] * ks[j] * phi1, s=(N, N, N)).astype(np.float32)
    src2 = (d[(0, 0)] * d[(1, 1)] + d[(0, 0)] * d[(2, 2)] + d[(1, 1)] * d[(2, 2)]
            - d[(0, 1)] ** 2 - d[(0, 2)] ** 2 - d[(1, 2)] ** 2)
    del d
    phi2 = -np.fft.rfftn(src2) / k2
    phi2[0, 0, 0] = 0.0
    psi1 = np.stack([np.fft.irfftn(-1j * ks[i] * phi1, s=(N, N, N)) for i in range(3)], axis=-1).astype(np.float32)
    psi2 = np.stack([np.fft.irfftn(-(3.0 / 7.0) * 1j * ks[i] * phi2, s=(N, N, N)) for i in range(3)], axis=-1).astype(np.float32)
    return psi1, psi2


def cic_density(pos, N, L):
    """CIC overdensity of particles on an N^3 periodic grid."""
    g = pos / (L / N)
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
    return np.fft.irfftn(np.fft.rfftn(field) * np.exp(-0.5 * k2 * R ** 2), s=field.shape).astype(np.float32)


def make_mock(cfg, survey, rng):
    """Generates one galaxy catalog in redshift space inside `survey`.

    cfg keys: N, L, om, s8, z, b1, b2, nbar, R_bias, sigma_fog
    Returns dict with redshift-space positions `s`, real-space positions `x`,
    the linear field DFT `dk` and the truth values.
    """
    N, L, om, s8, z = cfg["N"], cfg["L"], cfg["om"], cfg["s8"], cfg["z"]
    dk = linear_field_k(N, L, om, s8, z, rng)
    psi1, psi2 = lpt2_displacements(dk, N, L)

    q = (np.stack(np.meshgrid(*(np.arange(N),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)) * (L / N)
    psi1 = psi1.reshape(-1, 3)
    psi2 = psi2.reshape(-1, 3)
    x = np.mod(q + psi1 + psi2, L).astype(np.float32)

    f1 = float(cosmo.growth_f(z, om))
    f2 = float(cosmo.growth_f2(z, om))
    vel = (f1 * psi1 + f2 * psi2).astype(np.float32)  # v / (aH), Mpc/h
    del psi1, psi2, q

    # quadratic Eulerian bias on the smoothed evolved matter field
    dm = gaussian_smooth(cic_density(x, N, L), L, cfg["R_bias"])
    idx = np.ravel_multi_index(np.rint(x / (L / N)).astype(np.int64).T % N, (N, N, N))
    dpart = dm.ravel()[idx]
    w = 1.0 + (cfg["b1"] - 1.0) * dpart + 0.5 * cfg["b2"] * (dpart ** 2 - np.mean(dm ** 2))
    w = np.clip(w, 0.0, None)
    p = cfg["nbar"] * L ** 3 / N ** 3 * w / w.mean()
    if p.max() > 1.0:
        print(f"[mock] warning: max selection prob {p.max():.2f} > 1 (clipped)")
    sel = rng.uniform(size=len(p)) < np.clip(p, 0.0, 1.0)
    xg, vg = x[sel].astype(np.float64), vel[sel].astype(np.float64)

    # radial RSD + FoG along the line of sight
    d = xg - survey.observer[None, :]
    rx = np.linalg.norm(d, axis=1)
    rhat = d / rx[:, None]
    vlos = np.sum(vg * rhat, axis=1) + cfg["sigma_fog"] * rng.standard_normal(len(xg))
    sg = xg + vlos[:, None] * rhat

    # footprint (in redshift space) + radial selection thinning at true distance rx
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
    grid = np.fft.irfftn(dk * filt, s=(N, N, N))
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
        grid_a = np.fft.irfftn(-1j * ks[a] * phi_k, s=(N, N, N))
        psi[:, a] = map_coordinates(grid_a, coords, order=1, mode="grid-wrap")
    return psi
