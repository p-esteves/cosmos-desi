"""Linear-theory cosmology helpers (self-contained; no dependency on `epinn`).

Conventions
-----------
* k in h/Mpc, P(k) in (Mpc/h)^3.
* `plin(k, om, s8)` is the z = 0 linear matter power spectrum (Eisenstein & Hu 1998
  no-wiggle transfer function), normalized to sigma_8 on an 8 Mpc/h top-hat.
* `growth_D(z, om)` is normalized to D(0) = 1 (Carroll, Press & Turner 1992 fit).
* `growth_f(z, om)` uses f = Omega_m(z)^gamma with gamma = 0.55 (Linder 2005).
"""

import jax.numpy as jnp

H_FID = 0.674
OB_FID = 0.049
NS_FID = 0.965
GAMMA_GR = 0.55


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


def _tophat(x):
    x = jnp.maximum(x, 1e-6)
    return 3.0 * (jnp.sin(x) - x * jnp.cos(x)) / x ** 3


def plin(k, om, s8, ns=NS_FID):
    """z = 0 linear matter power spectrum normalized to sigma_8."""
    lnk = jnp.linspace(jnp.log(1e-4), jnp.log(50.0), 1024)
    kk = jnp.exp(lnk)
    integrand = kk ** 3 * kk ** ns * eh_transfer(kk, om) ** 2 * _tophat(8.0 * kk) ** 2
    dlnk = lnk[1] - lnk[0]
    sig2 = jnp.sum(0.5 * (integrand[1:] + integrand[:-1])) * dlnk / (2.0 * jnp.pi ** 2)
    return s8 ** 2 / sig2 * k ** ns * eh_transfer(k, om) ** 2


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
