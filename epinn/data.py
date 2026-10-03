"""
epinn.data - Data ingestion, kNN density estimation, and mock generators.
"""

from typing import Tuple, Dict, Any, Optional
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from epinn.cosmology import radec_to_comoving


def compute_knn_log_density(
    positions: np.ndarray,
    k: int = 16,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimates local galaxy density contrast and applies stabilizing log-normal transformation.

    Formula:
        rho_hat(x_i) = k / ((4/3) * pi * r_k^3)
        delta_i = rho_hat / mean(rho_hat) - 1
        delta'_i = ln(1 + delta_i)

    Args:
        positions: Coordinate array of shape (N, 3).
        k: Neighbor count for density estimation.
        eps: Small constant to avoid division by zero or log of non-positive numbers.

    Returns:
        Tuple of (delta, delta_prime) as float32 arrays.
    """
    n_nodes = positions.shape[0]
    tree = cKDTree(positions)
    distances, _ = tree.query(positions, k=k + 1)
    r_k = distances[:, -1]
    r_k = np.maximum(r_k, 1e-5)

    volume_k = (4.0 / 3.0) * np.pi * (r_k ** 3)
    rho_hat = k / (volume_k + eps)
    rho_mean = np.mean(rho_hat)

    delta = (rho_hat / rho_mean) - 1.0
    delta_clipped = np.maximum(delta, -1.0 + 1e-4)
    delta_prime = np.log1p(delta_clipped)

    return delta.astype(np.float32), delta_prime.astype(np.float32)


def generate_synthetic_mock(
    n_galaxies: int = 3000,
    box_size: float = 500.0,
    seed: int = 42,
    omega_m_true: float = 0.315,
    sigma8_true: float = 0.811,
    galaxy_bias_true: float = 2.0,
    n_halos: int = 50,
) -> Dict[str, Any]:
    """Generates synthetic point-cloud mock catalog.

    Constructs a mixed point process: background uniform sampling combined with
    Gaussian cluster halos to generate non-trivial spatial density contrast.

    Args:
        n_galaxies: Number of galaxies in the mock.
        box_size: Box side in Mpc/h.
        seed: Random seed for reproducibility.
        omega_m_true: Fiducial Omega_m parameter.
        sigma8_true: Fiducial sigma_8 parameter.
        galaxy_bias_true: Fiducial galaxy bias factor b.
        n_halos: Number of Gaussian cluster centers.

    Returns:
        Dictionary containing positions, tau, delta, delta_prime, phase_space, and ground_truth.
    """
    rng = np.random.RandomState(seed)

    n_bg = n_galaxies // 2
    positions_bg = rng.uniform(0, box_size, size=(n_bg, 3))

    n_cl = n_galaxies - n_bg
    centers = rng.uniform(0.1 * box_size, 0.9 * box_size, size=(n_halos, 3))
    sizes = rng.randint(20, 200, size=n_halos)
    sizes = (sizes / sizes.sum() * n_cl).astype(int)
    sizes[-1] = n_cl - sizes[:-1].sum()

    halos = []
    for c, s in zip(centers, sizes):
        if s > 0:
            spread = rng.uniform(3.0, 15.0)
            halos.append(rng.normal(loc=c, scale=spread, size=(s, 3)))

    positions = np.vstack([positions_bg] + halos) % box_size

    # Scale factor / conformal time proxy tau in [0.1, 0.9]
    tau = rng.uniform(0.1, 0.9, size=n_galaxies).astype(np.float32)

    # Compute raw density & log-transformed density
    delta, delta_prime = compute_knn_log_density(positions, k=16)

    # Normalization scaling factor for amplitude
    target_sigma_m = sigma8_true * 1.0  # D(0) = 1.0 at z=0
    current_sigma = float(np.std(delta)) + 1e-8
    delta_scaled = delta * (target_sigma_m / current_sigma)
    delta_g = (galaxy_bias_true * delta_scaled).astype(np.float32)
    delta_g_prime = np.log1p(np.maximum(delta_g, -0.99)).astype(np.float32)

    phase_space = np.column_stack([positions, tau[:, None]]).astype(np.float32)

    return {
        "positions": positions.astype(np.float32),
        "tau": tau,
        "delta": delta_g,
        "delta_prime": delta_g_prime,
        "phase_space": phase_space,
        "box_size": box_size,
        "ground_truth": {
            "Omega_m": omega_m_true,
            "sigma_8": sigma8_true,
            "galaxy_bias": galaxy_bias_true,
            "Omega_m_over_b": omega_m_true / galaxy_bias_true,
        },
    }


def load_desi_catalog_fits(
    fits_path: str,
    max_rows: Optional[int] = 50000,
    z_min: float = 0.4,
    z_max: float = 1.1,
    seed: int = 42,
    k_density: int = 16,
) -> Dict[str, Any]:
    """Loads DESI DR1 clustering FITS catalog and builds comoving coordinates."""
    from astropy.table import Table

    fits_file = Path(fits_path)
    if not fits_file.exists():
        raise FileNotFoundError(f"DESI FITS file not found: {fits_path}")

    table = Table.read(str(fits_file), format="fits")
    ra = np.array(table["RA"], dtype=np.float64)
    dec = np.array(table["DEC"], dtype=np.float64)
    z = np.array(table["Z"], dtype=np.float64)

    if "WEIGHT" in table.colnames:
        weight = np.array(table["WEIGHT"], dtype=np.float64)
    else:
        weight = np.ones(len(ra), dtype=np.float64)

    mask = (z >= z_min) & (z <= z_max) & np.isfinite(z)
    ra, dec, z, weight = ra[mask], dec[mask], z[mask], weight[mask]

    if max_rows is not None and len(ra) > max_rows:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(ra), size=max_rows, replace=False)
        idx.sort()
        ra, dec, z, weight = ra[idx], dec[idx], z[idx], weight[idx]

    x, y, z_cart = radec_to_comoving(ra, dec, z)
    positions = np.column_stack([x, y, z_cart]).astype(np.float32)

    scale_factor = 1.0 / (1.0 + z)
    tau = (scale_factor - scale_factor.min()) / (scale_factor.max() - scale_factor.min() + 1e-8)
    tau = tau.astype(np.float32)

    phase_space = np.column_stack([positions, tau[:, None]]).astype(np.float32)
    delta, delta_prime = compute_knn_log_density(positions, k=k_density)

    return {
        "positions": positions,
        "ra": ra,
        "dec": dec,
        "z": z,
        "z_mean": float(np.mean(z)),
        "weight": weight,
        "tau": tau,
        "delta": delta,
        "delta_prime": delta_prime,
        "phase_space": phase_space,
    }
