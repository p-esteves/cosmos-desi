"""
epinn.inference - NumPyro generative modeling, SVI compilation, and posterior sampling.
"""

from typing import Tuple, Dict, Any, Optional
import time
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, Predictive, autoguide
from numpyro.contrib.module import flax_module

from epinn.models import PhaseSpaceNet, evidential_uncertainties
from epinn.graph import graph_laplacian_phi
from epinn.cosmology import growth_factor


def bayesian_epinn_model(
    x_batch: jnp.ndarray,
    y_obs: Optional[jnp.ndarray] = None,
    delta_obs: Optional[jnp.ndarray] = None,
    graph_data: Optional[Dict[str, jnp.ndarray]] = None,
    hidden_dims: Tuple[int, ...] = (128, 128),
    num_fourier: int = 128,
    fourier_sigma: float = 10.0,
    omega_m_prior_mean: float = 0.315,
    omega_m_prior_std: float = 0.05,
    sigma8_prior_mean: float = 0.811,
    sigma8_prior_std: float = 0.10,
    galaxy_bias_prior_mean: float = 2.0,
    galaxy_bias_prior_std: float = 0.30,
    H_conf: float = 1.0,
    use_flat_prior: bool = False,
    use_physics: bool = True,
    z_mean: float = 0.0,
):
    """Generative Bayesian model with discrete graph Laplacian Poisson prior."""
    n_nodes = x_batch.shape[0]

    # Cosmological Latent Parameters
    if use_flat_prior:
        omega_m = numpyro.sample("Omega_m", dist.Uniform(0.05, 0.60))
        sigma_8 = numpyro.sample("sigma_8", dist.Uniform(0.30, 1.40))
        galaxy_bias = numpyro.sample("galaxy_bias", dist.Uniform(1.00, 4.00))
    else:
        omega_m = numpyro.sample(
            "Omega_m",
            dist.TruncatedNormal(loc=omega_m_prior_mean, scale=omega_m_prior_std, low=0.05, high=0.60),
        )
        sigma_8 = numpyro.sample(
            "sigma_8",
            dist.TruncatedNormal(loc=sigma8_prior_mean, scale=sigma8_prior_std, low=0.30, high=1.40),
        )
        galaxy_bias = numpyro.sample(
            "galaxy_bias",
            dist.TruncatedNormal(loc=galaxy_bias_prior_mean, scale=galaxy_bias_prior_std, low=1.00, high=4.00),
        )

    # Derived composite parameter directly constrained by Poisson equation
    omega_m_over_b = numpyro.deterministic("Omega_m_over_b", omega_m / galaxy_bias)

    # Neural field parameterized with Flax
    net = flax_module(
        "epinn",
        PhaseSpaceNet(
            hidden_dims=hidden_dims,
            num_fourier=num_fourier,
            fourier_sigma=fourier_sigma,
        ),
        input_shape=(4,),
    )

    f_pred, phi_pred, evid_params = jax.vmap(net)(x_batch)
    gamma, nu, alpha, beta = evid_params

    alpha_safe = jnp.clip(alpha, min=1.01)
    nu_safe = jnp.clip(nu, min=1e-4)
    beta_safe = jnp.clip(beta, min=1e-4)

    aleatoric_var, epistemic_var = evidential_uncertainties(gamma, nu_safe, alpha_safe, beta_safe)

    numpyro.deterministic("f_pred", f_pred.squeeze())
    numpyro.deterministic("phi_pred", phi_pred.squeeze())
    numpyro.deterministic("aleatoric_var", aleatoric_var.squeeze())
    numpyro.deterministic("epistemic_var", epistemic_var.squeeze())

    # Observed log-normal density likelihood: Student-t distribution
    df = 2.0 * alpha_safe.squeeze()
    loc = gamma.squeeze()
    scale_t = jnp.sqrt(
        beta_safe.squeeze() * (1.0 + nu_safe.squeeze()) / (nu_safe.squeeze() * alpha_safe.squeeze()) + 1e-6
    )

    with numpyro.plate("data", n_nodes):
        numpyro.sample(
            "obs",
            dist.StudentT(df=df, loc=loc, scale=scale_t),
            obs=y_obs,
        )

    # Discrete Poisson physical prior factor on graph topology
    if use_physics and delta_obs is not None and graph_data is not None and "senders" in graph_data:
        sigma_physics = numpyro.sample("sigma_physics", dist.HalfCauchy(scale=1.0))
        poisson_source = 1.5 * (omega_m / galaxy_bias) * (H_conf ** 2) * delta_obs

        lap_phi = graph_laplacian_phi(
            phi_pred,
            graph_data["senders"],
            graph_data["receivers"],
            graph_data["edge_dist_sq"],
            n_nodes=n_nodes,
            k=int(graph_data.get("k", 16)),
        )
        physics_residual = lap_phi - poisson_source
        numpyro.factor(
            "poisson_physics",
            -0.5 * jnp.sum(physics_residual ** 2) / (sigma_physics ** 2 + 1e-6),
        )

    # Fluctuation amplitude constraint: std(delta_g) ≈ b * sigma_8 * D(z)
    if delta_obs is not None:
        d_growth = 1.0 if z_mean <= 0.0 else growth_factor(omega_m_prior_mean, z_mean)
        expected_sigma_g = galaxy_bias * sigma_8 * d_growth
        observed_sigma_g = jnp.std(delta_obs)
        numpyro.sample(
            "sigma8_amplitude",
            dist.Normal(expected_sigma_g, 0.30),
            obs=observed_sigma_g,
        )


def create_svi(
    model_fn,
    guide_type: str = "automvn",
    learning_rate: float = 1e-3,
) -> Tuple[SVI, Any]:
    """Builds SVI optimizer with selected variational guide."""
    if guide_type == "automvn":
        guide = autoguide.AutoMultivariateNormal(model_fn)
    elif guide_type == "autonormal":
        guide = autoguide.AutoNormal(model_fn)
    else:
        raise ValueError(f"Unknown guide type: {guide_type}")

    optimizer = numpyro.optim.Adam(step_size=learning_rate)
    svi = SVI(model_fn, guide, optimizer, loss=Trace_ELBO())
    return svi, guide


def run_svi_training(
    svi: SVI,
    rng_key: jnp.ndarray,
    num_steps: int,
    model_kwargs: Dict[str, Any],
    progress_bar: bool = True,
) -> Tuple[Any, np.ndarray, float]:
    """Runs JIT-compiled SVI training loop via svi.run.

    Returns:
        Tuple of (svi_result, losses_array, elapsed_time_seconds).
    """
    t0 = time.time()
    svi_result = svi.run(
        rng_key,
        num_steps,
        progress_bar=progress_bar,
        **model_kwargs,
    )
    elapsed = time.time() - t0
    losses = np.array(svi_result.losses)
    return svi_result, losses, elapsed


def sample_posterior(
    guide,
    svi_result,
    rng_key: jnp.ndarray,
    model_kwargs: Dict[str, Any],
    num_samples: int = 1000,
) -> Dict[str, Any]:
    """Draws posterior samples and computes summary statistics."""
    predictive = Predictive(
        guide,
        params=svi_result.params,
        num_samples=num_samples,
    )
    samples = predictive(rng_key, **model_kwargs)

    samples_np = {}
    summary = {}

    for k, v in samples.items():
        arr = np.array(v)
        samples_np[k] = arr

        # Calculate scalar stats for 1D parameter samples
        if arr.ndim == 1:
            summary[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "q05": float(np.percentile(arr, 5)),
                "q50": float(np.percentile(arr, 50)),
                "q95": float(np.percentile(arr, 95)),
            }

    if "Omega_m" in samples_np and "galaxy_bias" in samples_np:
        ratio = samples_np["Omega_m"] / samples_np["galaxy_bias"]
        samples_np["Omega_m_over_b"] = ratio
        summary["Omega_m_over_b"] = {
            "mean": float(np.mean(ratio)),
            "std": float(np.std(ratio)),
            "q05": float(np.percentile(ratio, 5)),
            "q50": float(np.percentile(ratio, 50)),
            "q95": float(np.percentile(ratio, 95)),
        }

    return {
        "samples": samples_np,
        "summary": summary,
    }
