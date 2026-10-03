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


def generate_lognormal_mock(
    n_galaxies: int = 3000,
    box_size: float = 500.0,
    grid_size: int = 64,
    seed: int = 42,
    omega_m_true: float = 0.315,
    sigma8_true: float = 0.811,
    galaxy_bias_true: float = 2.0,
    k_density: int = 16,
) -> Dict[str, Any]:
    """Generates an authentic cosmological log-normal galaxy mock catalog via Poisson point process.

    Unlike naive uniform-noise mock catalogs, galaxy positions here are sampled directly
    from an underlying cosmological matter density field generated from the Eisenstein & Hu
    linear power spectrum P(k; Omega_m, sigma_8) and linear galaxy bias b.

    Args:
        n_galaxies: Target total number of galaxies.
        box_size: Physical box side length in Mpc/h.
        grid_size: FFT grid resolution per dimension (e.g. 64x64x64).
        seed: Random seed for reproducibility.
        omega_m_true: Matter density parameter.
        sigma8_true: Fluctuation amplitude.
        galaxy_bias_true: Linear galaxy bias factor.
        k_density: Neighbor count for local kNN density contrast.

    Returns:
        Dictionary containing positions, phase_space, delta, delta_prime, and ground_truth.
    """
    from epinn.spectrum import linear_matter_power_spectrum

    rng = np.random.RandomState(seed)

    # 1. 3D Fourier grid setup
    dx = box_size / grid_size
    v_cell = dx ** 3
    v_box = box_size ** 3

    kx = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=dx)
    kz = 2.0 * np.pi * np.fft.rfftfreq(grid_size, d=dx)

    k3d = np.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
    k3d[0, 0, 0] = 1e-6  # avoid division by zero at k=0

    # 2. Linear matter power spectrum P(k)
    p_lin = linear_matter_power_spectrum(k3d, omega_m=omega_m_true, sigma8=sigma8_true)
    p_lin[0, 0, 0] = 0.0

    # 3. Gaussian Random Field generation in Fourier space
    n_rfft = kz.shape[0]
    white_noise = (
        rng.normal(0.0, 1.0, size=(grid_size, grid_size, n_rfft))
        + 1j * rng.normal(0.0, 1.0, size=(grid_size, grid_size, n_rfft))
    ) / np.sqrt(2.0)
    white_noise[0, 0, 0] = 0.0

    delta_k = np.sqrt(p_lin * v_box) * white_noise
    delta_gauss = np.fft.irfftn(delta_k, s=(grid_size, grid_size, grid_size)) / v_cell

    # 4. Log-normal transformation of the matter field
    var_gauss = float(np.var(delta_gauss))
    delta_matter = np.exp(delta_gauss - 0.5 * var_gauss) - 1.0

    # 5. Galaxy density with linear bias: delta_g = b * delta_m
    delta_galaxy = np.maximum(galaxy_bias_true * delta_matter, -0.99)
    intensity_grid = 1.0 + delta_galaxy
    intensity_grid = np.maximum(intensity_grid, 0.0)

    # 6. Poisson sampling of galaxies across cells
    mean_count_per_cell = n_galaxies / np.sum(intensity_grid)
    cell_expected_counts = intensity_grid * mean_count_per_cell

    cell_counts = rng.poisson(cell_expected_counts)
    total_sampled = int(np.sum(cell_counts))

    # Cell 3D coordinate grids
    cell_idx = np.indices((grid_size, grid_size, grid_size))
    ix = np.repeat(cell_idx[0].flatten(), cell_counts.flatten())
    iy = np.repeat(cell_idx[1].flatten(), cell_counts.flatten())
    iz = np.repeat(cell_idx[2].flatten(), cell_counts.flatten())

    # Continuous scatter within cell [0, dx)
    offsets = rng.uniform(0.0, dx, size=(total_sampled, 3))
    sampled_positions = np.column_stack([
        ix * dx + offsets[:, 0],
        iy * dx + offsets[:, 1],
        iz * dx + offsets[:, 2],
    ]).astype(np.float32)

    # Subsample or trim to exact n_galaxies requested
    if total_sampled > n_galaxies:
        sub_idx = rng.choice(total_sampled, size=n_galaxies, replace=False)
        positions = sampled_positions[sub_idx]
    elif total_sampled < n_galaxies:
        # Fill shortage with uniform background
        shortage = n_galaxies - total_sampled
        extra = rng.uniform(0.0, box_size, size=(shortage, 3)).astype(np.float32)
        positions = np.vstack([sampled_positions, extra])
    else:
        positions = sampled_positions

    # Conformal time proxy tau in [0.1, 0.9]
    tau = rng.uniform(0.1, 0.9, size=n_galaxies).astype(np.float32)
    phase_space = np.column_stack([positions, tau[:, None]]).astype(np.float32)

    # Compute observed local kNN density contrast
    delta, delta_prime = compute_knn_log_density(positions, k=k_density)

    return {
        "positions": positions,
        "tau": tau,
        "delta": delta,
        "delta_prime": delta_prime,
        "phase_space": phase_space,
        "box_size": box_size,
        "ground_truth": {
            "Omega_m": omega_m_true,
            "sigma_8": sigma8_true,
            "galaxy_bias": galaxy_bias_true,
            "Omega_m_over_b": omega_m_true / galaxy_bias_true,
        },
    }


def measure_power_spectrum(
    positions: np.ndarray,
    box_size: float = 500.0,
    grid_size: int = 64,
    n_bins: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Measures monopole power spectrum P(k) from a continuous point cloud via Cloud-in-Cell (CIC)."""
    dx = box_size / grid_size
    v_cell = dx ** 3
    v_box = box_size ** 3
    n_points = positions.shape[0]

    # Cloud-in-cell assignment
    pos_grid = np.clip(positions / dx, 0.0, grid_size - 1e-4)
    i0 = np.floor(pos_grid).astype(int)
    f1 = pos_grid - i0
    f0 = 1.0 - f1

    density_grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    for dx_idx in [0, 1]:
        for dy_idx in [0, 1]:
            for dz_idx in [0, 1]:
                weight = (
                    (f1[:, 0] if dx_idx else f0[:, 0])
                    * (f1[:, 1] if dy_idx else f0[:, 1])
                    * (f1[:, 2] if dz_idx else f0[:, 2])
                )
                np.add.at(
                    density_grid,
                    (
                        (i0[:, 0] + dx_idx) % grid_size,
                        (i0[:, 1] + dy_idx) % grid_size,
                        (i0[:, 2] + dz_idx) % grid_size,
                    ),
                    weight,
                )

    mean_density = n_points / (grid_size ** 3)
    delta_grid = (density_grid / mean_density) - 1.0

    delta_k = np.fft.rfftn(delta_grid) * v_cell
    pk_3d = (np.abs(delta_k) ** 2) / v_box

    # Shot noise subtraction
    shot_noise = v_box / n_points
    pk_3d = pk_3d - shot_noise

    kx = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=dx)
    kz = 2.0 * np.pi * np.fft.rfftfreq(grid_size, d=dx)
    k3d = np.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)

    k_min = 2.0 * np.pi / box_size
    k_max = np.pi / dx
    k_edges = np.logspace(np.log10(k_min), np.log10(k_max), n_bins + 1)

    k_centers = []
    pk_binned = []
    for b in range(n_bins):
        mask = (k3d >= k_edges[b]) & (k3d < k_edges[b + 1])
        if np.sum(mask) > 0:
            k_centers.append(float(np.mean(k3d[mask])))
            pk_binned.append(float(np.mean(pk_3d[mask])))

    return np.array(k_centers), np.array(pk_binned)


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
