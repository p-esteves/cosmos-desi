"""
epinn: Evidential Physics-Informed Neural Network package for cosmological point clouds.
"""

__version__ = "0.2.0"

from epinn.cosmology import growth_factor, radec_to_comoving, Planck18Fiducial
from epinn.graph import build_knn_graph, graph_laplacian_phi
from epinn.models import PhaseSpaceNet, FourierFeatures, evidential_uncertainties
from epinn.data import (
    generate_synthetic_mock,
    generate_lognormal_mock,
    measure_power_spectrum,
    compute_knn_log_density,
    load_desi_catalog_fits,
)
from epinn.inference import bayesian_epinn_model, create_svi, run_svi_training, sample_posterior
from epinn.utils import load_config, get_git_hash, save_experiment_results

__all__ = [
    "growth_factor",
    "radec_to_comoving",
    "Planck18Fiducial",
    "build_knn_graph",
    "graph_laplacian_phi",
    "PhaseSpaceNet",
    "FourierFeatures",
    "evidential_uncertainties",
    "generate_synthetic_mock",
    "generate_lognormal_mock",
    "measure_power_spectrum",
    "compute_knn_log_density",
    "load_desi_catalog_fits",
    "bayesian_epinn_model",
    "create_svi",
    "run_svi_training",
    "sample_posterior",
    "load_config",
    "get_git_hash",
    "save_experiment_results",
]
