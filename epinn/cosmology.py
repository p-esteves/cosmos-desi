"""
epinn.cosmology - Cosmological background calculations and transformations.
"""

from typing import Tuple, Optional
import numpy as np


class Planck18Fiducial:
    H0: float = 67.4  # km/s/Mpc
    h: float = 0.674
    Omega_m: float = 0.315
    Omega_lambda: float = 0.685
    sigma8: float = 0.811
    c_kms: float = 299792.458  # km/s


def growth_factor(omega_m: float, z: float) -> float:
    """Analytical linear growth factor D(z) for flat LCDM (Carroll et al. 1992).

    Normalized such that D(z=0) = 1.0.

    Args:
        omega_m: Matter density parameter today.
        z: Redshift.

    Returns:
        Normalized linear growth factor D(z).
    """
    if z <= 0.0:
        return 1.0
    a = 1.0 / (1.0 + z)

    def g(om: float) -> float:
        lam = 1.0 - om
        return 2.5 * om / (om ** (4.0 / 7.0) - lam + (1.0 + om / 2.0) * (1.0 + lam / 70.0))

    denom = omega_m * (1.0 + z) ** 3 + (1.0 - omega_m)
    om_z = omega_m * (1.0 + z) ** 3 / denom
    return float(a * g(om_z) / g(omega_m))


def radec_to_comoving(
    ra: np.ndarray,
    dec: np.ndarray,
    z: np.ndarray,
    cosmology=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts spherical observed coordinates (RA, Dec, z) to comoving Cartesian coordinates (x, y, z) in Mpc/h.

    Args:
        ra: Right ascension in degrees.
        dec: Declination in degrees.
        z: Redshift.
        cosmology: Optional astropy.cosmology instance (defaults to astropy.cosmology.Planck18).

    Returns:
        Tuple of (x, y, z) comoving coordinates in Mpc/h.
    """
    if cosmology is None:
        from astropy.cosmology import Planck18
        cosmology = Planck18
    import astropy.units as u

    d_comoving = cosmology.comoving_distance(z).to(u.Mpc).value
    ra_rad = np.radians(ra)
    dec_rad = np.radians(dec)
    h = cosmology.h

    x = d_comoving * np.cos(dec_rad) * np.cos(ra_rad) * h
    y = d_comoving * np.cos(dec_rad) * np.sin(ra_rad) * h
    z_cart = d_comoving * np.sin(dec_rad) * h

    return x.astype(np.float32), y.astype(np.float32), z_cart.astype(np.float32)
