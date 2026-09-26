"""
svi_inference.py - Inferência Bayesiana e SVI
Integra a restrição física como um prior dentro do modelo NumPyro.
"""

import jax
import jax.core
try:
    import jax.extend.core as _jec
    jax.core.get_opaque_trace_state = _jec.get_opaque_trace_state
    for _attr in dir(_jec):
        if not _attr.startswith("__"):
            try:
                setattr(jax.core, _attr, getattr(_jec, _attr))
            except Exception:
                pass
except Exception:
    pass

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, Predictive
from numpyro.infer.autoguide import AutoNormal, AutoMultivariateNormal
from numpyro.contrib.module import flax_module
from typing import Optional, Tuple, Dict, Any
from functools import partial

from model_physics import (
    PhaseSpaceNet,
    evidential_uncertainties,
    graph_laplacian_phi,
)


def growth_factor(omega_m: float, z: float) -> float:
    """Analytical linear growth factor D(z) for flat LCDM (Carroll et al. 1992).

    Normalized such that D(z=0) = 1.0.
    """
    if z <= 0.0:
        return 1.0
    a = 1.0 / (1.0 + z)
    def g(om):
        lam = 1.0 - om
        return 2.5 * om / (om**(4.0 / 7.0) - lam + (1.0 + om / 2.0) * (1.0 + lam / 70.0))
    om_z = omega_m * (1.0 + z)**3 / (omega_m * (1.0 + z)**3 + (1.0 - omega_m))
    return float(a * g(om_z) / g(omega_m))


# Definição do Modelo Generativo NumPyro

def bayesian_epinn_model(
    x_batch: jnp.ndarray,
    y_obs: Optional[jnp.ndarray] = None,
    delta_obs: Optional[jnp.ndarray] = None,
    graph_data: Optional[Dict[str, jnp.ndarray]] = None,
    hidden_dims: Tuple[int, ...] = (128, 128),
    num_fourier: int = 128,
    fourier_sigma: float = 10.0,
    prior_scale: float = 1.0,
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
    """
    Modelo generativo Bayesiano com restrição discreta de Poisson via Laplaciano de Grafo kNN.
    """
    N = x_batch.shape[0]

    # Variáveis Latentes Cosmológicas
    if use_flat_prior:
        omega_m = numpyro.sample(
            "Omega_m", dist.Uniform(0.05, 0.60)
        )
        sigma_8 = numpyro.sample(
            "sigma_8", dist.Uniform(0.3, 1.4)
        )
        galaxy_bias = numpyro.sample(
            "galaxy_bias", dist.Uniform(1.0, 4.0)
        )
    else:
        omega_m = numpyro.sample(
            "Omega_m",
            dist.TruncatedNormal(
                loc=omega_m_prior_mean, scale=omega_m_prior_std,
                low=0.05, high=0.60,
            ),
        )
        sigma_8 = numpyro.sample(
            "sigma_8",
            dist.TruncatedNormal(
                loc=sigma8_prior_mean, scale=sigma8_prior_std,
                low=0.3, high=1.4,
            ),
        )
        galaxy_bias = numpyro.sample(
            "galaxy_bias",
            dist.TruncatedNormal(
                loc=galaxy_bias_prior_mean, scale=galaxy_bias_prior_std,
                low=1.0, high=4.0,
            ),
        )

    # Razão degenerada diretamente ancorada pelo operador de Poisson
    omega_m_over_b = numpyro.deterministic("Omega_m_over_b", omega_m / galaxy_bias)

    # Rede Neural (pesos Flax otimizados via SVI Adam)
    net = flax_module(
        "epinn",
        PhaseSpaceNet(
            hidden_dims=hidden_dims,
            num_fourier=num_fourier,
            fourier_sigma=fourier_sigma,
        ),
        input_shape=(4,),
    )

    # Forward pass
    f_pred, phi_pred, evid_params = jax.vmap(net)(x_batch)
    gamma, nu, alpha, beta = evid_params

    # Clamp dos parâmetros NIG para estabilidade numérica
    alpha_safe = jnp.clip(alpha, min=1.01)
    nu_safe = jnp.clip(nu, min=0.01)
    beta_safe = jnp.clip(beta, min=0.01)

    # Decomposição de incerteza evidente
    aleatoric_var, epistemic_var = evidential_uncertainties(
        gamma, nu_safe, alpha_safe, beta_safe
    )

    # Registro determinístico
    numpyro.deterministic("f_pred", f_pred.squeeze())
    numpyro.deterministic("phi_pred", phi_pred.squeeze())
    numpyro.deterministic("aleatoric_var", aleatoric_var.squeeze())
    numpyro.deterministic("epistemic_var", epistemic_var.squeeze())

    # Likelihood dos dados observados
    df = 2.0 * alpha_safe.squeeze()
    loc = gamma.squeeze()
    scale_t = jnp.sqrt(
        beta_safe.squeeze() * (1.0 + nu_safe.squeeze()) / (nu_safe.squeeze() * alpha_safe.squeeze()) + 1e-6
    )

    with numpyro.plate("data", N):
        numpyro.sample(
            "obs",
            dist.StudentT(df=df, loc=loc, scale=scale_t),
            obs=y_obs,
        )

    # Discrete Poisson equation on Graph: nabla^2 Phi - (3/2) (Omega_m / b) H^2 delta_g = 0
    if use_physics and delta_obs is not None and graph_data is not None and "senders" in graph_data:
        sigma_physics = numpyro.sample(
            "sigma_physics", dist.HalfCauchy(scale=1.0)
        )
        # Poisson source term: delta_m = delta_g / b
        poisson_source = 1.5 * (omega_m / galaxy_bias) * (H_conf**2) * delta_obs

        lap_phi = graph_laplacian_phi(
            phi_pred,
            graph_data["senders"],
            graph_data["receivers"],
            graph_data["edge_dist_sq"],
            n_nodes=N,
            k=int(graph_data.get("k", 16)),
        )
        physics_residual = lap_phi - poisson_source
        numpyro.factor(
            "poisson_physics",
            -0.5 * jnp.sum(physics_residual**2) / (sigma_physics**2 + 1e-6)
        )

    # Constraint on fluctuation amplitude: std(delta_g) ≈ b * sigma_8 * D(z)
    if delta_obs is not None:
        D_growth = 1.0 if z_mean <= 0.0 else growth_factor(omega_m_prior_mean, z_mean)
        expected_sigma_g = galaxy_bias * sigma_8 * D_growth
        observed_sigma_g = jnp.std(delta_obs)
        numpyro.sample(
            "sigma8_amplitude",
            dist.Normal(expected_sigma_g, 0.05),
            obs=observed_sigma_g,
        )





# Ciclo de Otimização SVI

def create_svi(
    model_fn,
    guide_type: str = "automvn",
    learning_rate: float = 1e-3,
) -> Tuple[SVI, Any]:
    """Create an SVI optimizer with the specified guide.

    The guide q(θ) approximates the true posterior p(θ|D, R=0). Options:

    - "autonormal": Diagonal Gaussian q(θ) = ∏ N(θ_i; μ_i, σ_i²)
      Fast but ignores posterior correlations.

    - "automvn": Full-covariance Gaussian q(θ) = N(θ; μ, Σ)
      Captures correlations but O(d²) memory.

    Args:
        model_fn: The NumPyro model function.
        guide_type: One of "autonormal" or "automvn".
        learning_rate: Adam optimizer learning rate.

    Returns:
        Tuple of (SVI instance, guide).
    """
    if guide_type == "autonormal":
        guide = AutoNormal(model_fn)
    elif guide_type == "automvn":
        guide = AutoMultivariateNormal(model_fn)
    else:
        raise ValueError(f"Unknown guide type: {guide_type}")

    optimizer = numpyro.optim.Adam(step_size=learning_rate)
    svi = SVI(model_fn, guide, optimizer, loss=Trace_ELBO())

    return svi, guide


def train_svi(
    svi: SVI,
    rng_key: jnp.ndarray,
    num_steps: int = 5000,
    x_batch: Optional[jnp.ndarray] = None,
    y_obs: Optional[jnp.ndarray] = None,
    delta_obs: Optional[jnp.ndarray] = None,
    graph_data: Optional[Dict] = None,
    log_every: int = 100,
) -> Tuple[Any, list]:
    """Execute the SVI training loop optimizing the ELBO.
    """
    losses = []

    svi_state = svi.init(rng_key, x_batch, y_obs, delta_obs, graph_data)

    print(f"{'Step':>6} | {'ELBO Loss':>12}")
    print("-" * 25)

    for step in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)

        svi_state, loss = svi.update(svi_state, x_batch, y_obs, delta_obs, graph_data)
        losses.append(float(loss))

        if (step + 1) % log_every == 0 or step == 0:
            print(f"{step+1:>6} | {loss:>12.4f}")

    print(f"\nTraining complete. Final ELBO loss: {losses[-1]:.4f}")
    return svi_state, losses


# Funções Utilitárias para Inferência Posterior

def get_posterior_samples(
    svi: SVI,
    svi_state: Any,
    model_fn,
    guide,
    rng_key: jnp.ndarray,
    x_test: jnp.ndarray,
    delta_test: Optional[jnp.ndarray] = None,
    graph_data: Optional[Dict] = None,
    num_samples: int = 200,
) -> Dict[str, jnp.ndarray]:
    """Draw posterior predictive samples for uncertainty quantification.
    """
    params = svi.get_params(svi_state)
    predictive = Predictive(
        model_fn,
        guide=guide,
        params=params,
        num_samples=num_samples,
        return_sites=["Omega_m", "sigma_8", "galaxy_bias", "f_pred", "phi_pred", "aleatoric_var", "epistemic_var"],
    )

    samples = predictive(rng_key, x_test, delta_obs=delta_test, graph_data=graph_data)
    return samples


def summarize_posterior(
    samples: Dict[str, jnp.ndarray]
) -> Dict[str, Dict[str, float]]:
    """Summarize posterior predictive samples into point estimates.
    """
    summary = {}
    for key in ["f_pred", "phi_pred"]:
        if key in samples:
            vals = samples[key]
            summary[key] = {
                "mean": float(jnp.mean(vals)),
                "std": float(jnp.std(vals)),
                "q05": float(jnp.percentile(vals, 5)),
                "q50": float(jnp.percentile(vals, 50)),
                "q95": float(jnp.percentile(vals, 95)),
            }

    # Cosmological parameters (the main science targets)
    if "Omega_m" in samples:
        om = samples["Omega_m"]
        summary["Omega_m"] = {
            "mean": float(jnp.mean(om)),
            "std": float(jnp.std(om)),
            "q05": float(jnp.percentile(om, 5)),
            "q50": float(jnp.percentile(om, 50)),
            "q95": float(jnp.percentile(om, 95)),
        }
    if "sigma_8" in samples:
        s8 = samples["sigma_8"]
        summary["sigma_8"] = {
            "mean": float(jnp.mean(s8)),
            "std": float(jnp.std(s8)),
            "q05": float(jnp.percentile(s8, 5)),
            "q50": float(jnp.percentile(s8, 50)),
            "q95": float(jnp.percentile(s8, 95)),
        }
    if "galaxy_bias" in samples:
        gb = samples["galaxy_bias"]
        summary["galaxy_bias"] = {
            "mean": float(jnp.mean(gb)),
            "std": float(jnp.std(gb)),
            "q05": float(jnp.percentile(gb, 5)),
            "q50": float(jnp.percentile(gb, 50)),
            "q95": float(jnp.percentile(gb, 95)),
        }

    # Uncertainty decomposition
    if "aleatoric_var" in samples and "epistemic_var" in samples:
        summary["aleatoric_var"] = {
            "mean": float(jnp.mean(samples["aleatoric_var"])),
        }
        summary["epistemic_var"] = {
            "mean": float(jnp.mean(samples["epistemic_var"])),
        }

    return summary

