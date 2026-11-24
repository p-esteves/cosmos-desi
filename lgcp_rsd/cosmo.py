"""Linear-theory cosmology helpers (self-contained; no dependency on `epinn`).

Conventions
-----------
* k in h/Mpc, P(k) in (Mpc/h)^3.
* `plin(k, om, s8)` is the z = 0 linear matter power spectrum (Eisenstein & Hu 1998
  no-wiggle transfer function), normalized to sigma_8 on an 8 Mpc/h top-hat.
* `plin_wiggle(k, om, s8)` uses the full Eisenstein & Hu (1998) transfer function with
  baryonic acoustic oscillations and Silk damping.
* `growth_D(z, om)` is normalized to D(0) = 1 (Carroll, Press & Turner 1992 fit).
* `growth_f(z, om)` uses f = Omega_m(z)^gamma with gamma = 0.55 (Linder 2005).
* `comoving_distance(z, om)` and `radec_to_comoving` return distances in Mpc/h.
"""

import jax.numpy as jnp
import numpy as np

H_FID = 0.674
OB_FID = 0.049
NS_FID = 0.965
GAMMA_GR = 0.55
C_H0_MPCH = 2997.92458  # c / (100 km/s/Mpc) in Mpc/h


def eh_transfer(k, om, ob=OB_FID, h=H_FID):
    """Eisenstein & Hu (1998) zero-baryon ("no-wiggle") transfer function."""
    om = jnp.clip(om, 0.04, 0.9)
    theta = 2.7255 / 2.7
    omh2 = om * h ** 2
    obh2 = ob * h ** 2
    fb = ob / om
    s = 44.5 * jnp.log(9.83 / omh2) / jnp.sqrt(1.0 + 10.0 * obh2 ** 0.75)
    a_g = 1.0 - 0.328 * jnp.log(431.0 * omh2) * fb + 0.38 * jnp.log(22.3 * omh2) * fb ** 2
    gam = om * h * (a_g + (1.0 - a_g) / (1.0 + (0.43 * k * s) ** 4))
    q = k * theta ** 2 / gam
    L0 = jnp.log(2.0 * jnp.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * q ** 2)


def eh_transfer_wiggle(k, om, ob=OB_FID, h=H_FID):
    """Full Eisenstein & Hu (1998, ApJ 496, 605) baryonic matter transfer function.

    Input `k` is in h/Mpc; internal physical scales use k_phys = k * h in Mpc^-1.
    """
    om = jnp.clip(om, 0.04, 0.9)
    ob = jnp.clip(ob, 1e-6, 0.45 * om)
    theta = 2.7255 / 2.7
    omh2 = om * h ** 2
    obh2 = ob * h ** 2
    fb = ob / om
    fc = 1.0 - fb
    k_phys = jnp.maximum(k, 1e-8) * h

    z_eq = 2.50e4 * omh2 * (theta ** -4)
    k_eq = 7.46e-2 * omh2 * (theta ** -2)
    b1 = 0.313 * (omh2 ** -0.419) * (1.0 + 0.607 * (omh2 ** 0.674))
    b2 = 0.238 * (omh2 ** 0.223)
    z_d = 1291.0 * ((omh2 ** 0.251) / (1.0 + 0.659 * (omh2 ** 0.828))) * (1.0 + b1 * (obh2 ** b2))

    R_eq = 31.5 * obh2 * (theta ** -4) * (1000.0 / z_eq)
    R_d = 31.5 * obh2 * (theta ** -4) * (1000.0 / z_d)
    s = (2.0 / (3.0 * k_eq)) * jnp.sqrt(6.0 / R_eq) * jnp.log(
        (jnp.sqrt(1.0 + R_d) + jnp.sqrt(R_d + R_eq)) / (1.0 + jnp.sqrt(R_eq))
    )
    k_silk = 1.6 * (obh2 ** 0.52) * (omh2 ** 0.73) * (1.0 + (10.4 * omh2) ** -0.95)

    a1 = ((46.9 * omh2) ** 0.670) * (1.0 + (32.1 * omh2) ** -0.532)
    a2 = ((12.0 * omh2) ** 0.424) * (1.0 + (45.0 * omh2) ** -0.582)
    alpha_c = (a1 ** (-fb)) * (a2 ** (-(fb ** 3)))

    b1_c = 0.944 / (1.0 + (458.0 * omh2) ** -0.708)
    b2_c = (0.395 * omh2) ** -0.0266
    beta_c = 1.0 / (1.0 + b1_c * ((fc ** b2_c) - 1.0))

    y = (1.0 + z_eq) / (1.0 + z_d)
    sy = jnp.sqrt(1.0 + y)
    G_y = y * (-6.0 * sy + (2.0 + 3.0 * y) * jnp.log((sy + 1.0) / jnp.maximum(sy - 1.0, 1e-12)))
    alpha_b = 2.07 * k_eq * s * ((1.0 + R_d) ** -0.75) * G_y
    beta_b = 0.5 + fb + (3.0 - 2.0 * fb) * jnp.sqrt((17.2 * omh2) ** 2 + 1.0)
    beta_node = 8.41 * (omh2 ** 0.435)

    q = k_phys / (13.41 * k_eq)

    def _t_tilde(ac, bc):
        C = 14.2 / ac + 386.0 / (1.0 + 69.9 * (q ** 1.08))
        L = jnp.log(jnp.e + 1.8 * bc * q)
        return L / (L + C * (q ** 2))

    ks = k_phys * s
    f = 1.0 / (1.0 + (ks / 5.4) ** 4)
    T_c = f * _t_tilde(1.0, beta_c) + (1.0 - f) * _t_tilde(alpha_c, beta_c)

    s_tilde = s / ((1.0 + (beta_node / jnp.maximum(ks, 1e-12)) ** 3) ** (1.0 / 3.0))
    x_s = k_phys * s_tilde
    j0 = jnp.where(x_s > 1e-5, jnp.sin(x_s) / jnp.maximum(x_s, 1e-12), 1.0 - (x_s ** 2) / 6.0)
    T_b = (
        _t_tilde(1.0, 1.0) / (1.0 + (ks / 5.2) ** 2)
        + (alpha_b / (1.0 + (beta_b / jnp.maximum(ks, 1e-12)) ** 3)) * jnp.exp(-((k_phys / k_silk) ** 1.4))
    ) * j0
    return fc * T_c + fb * T_b


def _tophat(x):
    x = jnp.maximum(x, 1e-6)
    return 3.0 * (jnp.sin(x) - x * jnp.cos(x)) / x ** 3


def _normalize_plin(k, om, s8, transfer_fn, ob=OB_FID, h=H_FID, ns=NS_FID):
    """z = 0 linear power spectrum normalized to sigma_8 on an 8 Mpc/h top-hat."""
    lnk = jnp.linspace(jnp.log(1e-4), jnp.log(50.0), 1024)
    kk = jnp.exp(lnk)
    tk_grid = transfer_fn(kk, om, ob=ob, h=h)
    integrand = (kk ** 3) * (kk ** ns) * (tk_grid ** 2) * (_tophat(8.0 * kk) ** 2)
    dlnk = lnk[1] - lnk[0]
    sig2 = jnp.sum(0.5 * (integrand[1:] + integrand[:-1])) * dlnk / (2.0 * jnp.pi ** 2)
    tk = transfer_fn(k, om, ob=ob, h=h)
    return (s8 ** 2) / sig2 * (k ** ns) * (tk ** 2)


def plin(k, om, s8, ns=NS_FID):
    """z = 0 no-wiggle linear matter power spectrum normalized to sigma_8."""
    return _normalize_plin(k, om, s8, eh_transfer, ns=ns)


def plin_wiggle(k, om, s8, ob=OB_FID, h=H_FID, ns=NS_FID):
    """z = 0 full Eisenstein & Hu (1998) linear power spectrum with BAO wiggles."""
    return _normalize_plin(k, om, s8, eh_transfer_wiggle, ob=ob, h=h, ns=ns)


def omega_m_z(z, om):
    a3 = (1.0 + z) ** 3
    return om * a3 / (om * a3 + 1.0 - om)


def growth_D(z, om):
    """Linear growth factor, D(0) = 1, flat LCDM."""
    def g(o):
        lam = 1.0 - o
        return 2.5 * o / (o ** (4.0 / 7.0) - lam + (1.0 + 0.5 * o) * (1.0 + lam / 70.0))
    return g(omega_m_z(z, om)) / g(om) / (1.0 + z)


def growth_f(z, om, gamma=GAMMA_GR):
    return omega_m_z(z, om) ** gamma


def growth_f2(z, om):
    """Second-order growth rate, f2 ~ 2 Omega_m(z)^(6/11) (Bouchet et al. 1995)."""
    return 2.0 * omega_m_z(z, om) ** (6.0 / 11.0)


def comoving_distance(z, om=0.315):
    """Flat-LCDM radial comoving distance in Mpc/h via 64-point Gauss-Legendre quadrature."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    nodes, weights = np.polynomial.legendre.leggauss(64)
    # Map [-1, 1] -> [0, z_i]
    z_grid = 0.5 * z_arr[:, None] * (nodes[None, :] + 1.0)
    ez = np.sqrt(om * (1.0 + z_grid) ** 3 + (1.0 - om))
    chi = C_H0_MPCH * 0.5 * z_arr * np.sum(weights[None, :] / ez, axis=1)
    return float(chi[0]) if np.ndim(z) == 0 else chi


def radec_to_comoving(ra, dec, z, om=0.315):
    """Converts (RA [deg], Dec [deg], z) to Cartesian comoving coordinates (N, 3) in Mpc/h."""
    chi = comoving_distance(z, om=om)
    ra_rad = np.deg2rad(np.asarray(ra, dtype=np.float64))
    dec_rad = np.deg2rad(np.asarray(dec, dtype=np.float64))
    cos_dec = np.cos(dec_rad)
    return np.column_stack([
        chi * cos_dec * np.cos(ra_rad),
        chi * cos_dec * np.sin(ra_rad),
        chi * np.sin(dec_rad),
    ])
