"""
epinn.spectrum - Eisenstein & Hu (1998) analytical power spectrum and transfer functions.
"""

from typing import Tuple
import numpy as np


def top_hat_window(kR: np.ndarray) -> np.ndarray:
    """Fourier transform of spherical top-hat window W(kR) = 3*(sin(kR) - kR*cos(kR)) / (kR)^3."""
    kR = np.maximum(kR, 1e-8)
    return 3.0 * (np.sin(kR) - kR * np.cos(kR)) / (kR ** 3)


def eisenstein_hu_transfer(
    k: np.ndarray,
    omega_m: float = 0.315,
    omega_b: float = 0.049,
    h: float = 0.674,
) -> np.ndarray:
    """Analytical Eisenstein & Hu (1998) zero-baryon transfer function T(k).

    Units of k: h/Mpc.
    """
    theta_cmb = 2.7255 / 2.7  # T_cmb = 2.7255 K
    s = 44.5 * np.log(9.83 / (omega_m * h ** 2)) / np.sqrt(1.0 + 10.0 * (omega_b * h ** 2) ** 0.75)
    alpha_gamma = 1.0 - 0.32 * np.log(431.0 * omega_m * h ** 2) * (omega_b / omega_m) + 0.38 * np.log(22.3 * omega_m * h ** 2) * (omega_b / omega_m) ** 2
    gamma_eff = omega_m * h * (alpha_gamma + (1.0 - alpha_gamma) / (1.0 + (0.43 * k * s) ** 4))

    q = k * (theta_cmb ** 2) / gamma_eff
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * q ** 2)


def linear_matter_power_spectrum(
    k: np.ndarray,
    omega_m: float = 0.315,
    sigma8: float = 0.811,
    h: float = 0.674,
    ns: float = 0.965,
) -> np.ndarray:
    """Computes normalized linear matter power spectrum P(k) in (Mpc/h)^3.

    Normalized to match sigma_8 on an 8 Mpc/h top-hat sphere.
    """
    # Primordial spectrum shape: k^ns * T^2(k)
    t_k = eisenstein_hu_transfer(k, omega_m=omega_m, h=h)
    p_unnorm = (k ** ns) * (t_k ** 2)

    # Compute normalization amplitude A_s to match sigma8:
    # sigma8^2 = (1 / 2*pi^2) * \int k^2 P(k) W^2(k * 8) dk
    k_int = np.logspace(-4, 2, 2048)
    t_int = eisenstein_hu_transfer(k_int, omega_m=omega_m, h=h)
    p_int = (k_int ** ns) * (t_int ** 2)
    w8 = top_hat_window(k_int * 8.0)
    integrand = (k_int ** 2) * p_int * (w8 ** 2)
    trapz_func = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if trapz_func is None:
        from scipy.integrate import trapezoid as trapz_func
    integral = trapz_func(integrand, k_int) / (2.0 * np.pi ** 2)

    norm_factor = (sigma8 ** 2) / (integral + 1e-12)
    return norm_factor * p_unnorm
