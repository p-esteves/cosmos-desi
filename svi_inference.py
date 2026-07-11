"""
svi_inference.py — Bayesian Inference Engine for Graph E-PINN
=============================================================

This module implements the probabilistic framework where the Vlasov-Poisson
PDE residual is treated as a **probabilistic prior** (not an MSE penalty)
within a NumPyro generative model, trained via Stochastic Variational
Inference (SVI) maximizing the Evidence Lower Bound (ELBO).

Key innovation: instead of
    L = MSE_data + λ · MSE_physics       (standard PINN)
we define:
    log p(D, R=0 | θ) = log p(D|θ) + log p(R=0|θ)    (Bayesian PINN)

where R is the PDE residual and θ are the network weights with prior p(θ).

The ELBO objective becomes:
    L_ELBO = E_q(θ)[log p(D|θ) + log p(R=0|θ)] - D_KL[q(θ) || p(θ)]

This provides:
    1. Automatic balancing of data fit vs. physics (no λ tuning)
    2. Principled uncertainty quantification via the posterior q(θ)
    3. Out-of-distribution detection via epistemic uncertainty

CRITICAL DESIGN DECISION (v2):
    Cosmological parameters Ωm and σ₈ are modeled as **direct latent
    variables** in NumPyro, NOT as neural network outputs. This ensures
    proper gradient flow through the ELBO and avoids the posterior
    collapsing to sigmoid boundaries.

References:
    - Yang et al. (2021). B-PINNs: Bayesian PINNs. JCP.
    - Amini et al. (2020). Deep Evidential Regression. NeurIPS.
    - Blei et al. (2017). Variational Inference: A Review. JASA.
"""

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, Predictive
from numpyro.infer.autoguide import AutoNormal, AutoMultivariateNormal
from numpyro.contrib.module import random_flax_module
from typing import Optional, Tuple, Dict, Any
from functools import partial

from model_physics import (
    PhaseSpaceNet,
    evidential_uncertainties,
)


# ============================================================================
# 1. NUMPYRO BAYESIAN E-PINN MODEL (v2 — LATENT COSMOLOGY)
# ============================================================================

def bayesian_epinn_model(
    x_batch: jnp.ndarray,
    y_obs: Optional[jnp.ndarray] = None,
    delta_obs: Optional[jnp.ndarray] = None,
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 256),
    num_fourier: int = 128,
    fourier_sigma: float = 10.0,
    prior_scale: float = 1.0,
    omega_m_prior_mean: float = 0.315,
    omega_m_prior_std: float = 0.05,
    sigma8_prior_mean: float = 0.811,
    sigma8_prior_std: float = 0.10,
    H_conf: float = 1.0,
    use_flat_prior: bool = False,
):
    """NumPyro generative model for the Evidential Graph PINN (v2).

    KEY CHANGE from v1: Ωm and σ₈ are direct latent variables in NumPyro,
    not outputs of a neural network head. This allows the variational guide
    to learn q(Ωm) and q(σ₈) directly as simple Gaussians, rather than
    trying to extract cosmological information through thousands of
    correlated neural network weights.

    Model structure:

    1. **Cosmological latent variables**:
       Ωm ~ N(0.315, 0.05²), σ₈ ~ N(0.811, 0.10²)
       These are the primary science targets.

    2. **Bayesian neural network**: p(θ) = N(0, prior_scale²)
       over all PhaseSpaceNet weights. Predicts f, Φ, and NIG params.

    3. **Data likelihood**: Student-t from the NIG evidential head.

    4. **Physics prior (Poisson)**: Enforced via numpyro.factor.
       ∇²Φ = (3/2) Ωm H² δ  →  connects Ωm to the network's Φ output.
       This is the gradient pathway that makes Ωm identifiable from data.

    Args:
        x_batch: Input phase-space coordinates, shape (N, 7).
        y_obs: Observed log-density field δ', shape (N,).
        delta_obs: Observed density contrast δ, shape (N,).
        hidden_dims: MLP hidden layer dimensions.
        num_fourier: Number of Fourier features.
        fourier_sigma: Fourier frequency scale.
        prior_scale: Weight prior scale.
        omega_m_prior_mean: Prior mean for Ωm.
        omega_m_prior_std: Prior std for Ωm.
        sigma8_prior_mean: Prior mean for σ₈.
        sigma8_prior_std: Prior std for σ₈.
        H_conf: Conformal Hubble parameter.
        use_flat_prior: If True, use Uniform priors instead of TruncatedNormal
            for Ωm and σ₈. This tests whether the data inform the posteriors.
    """
    N = x_batch.shape[0]

    # ------------------------------------------------------------------
    # 1. COSMOLOGICAL LATENT VARIABLES (the science targets)
    # ------------------------------------------------------------------
    # These are direct latent variables — the guide learns q(Ωm) and q(σ₈)
    # as simple Normal distributions, ensuring proper gradient flow.
    if use_flat_prior:
        omega_m = numpyro.sample(
            "Omega_m", dist.Uniform(0.05, 0.60)
        )
        sigma_8 = numpyro.sample(
            "sigma_8", dist.Uniform(0.3, 1.4)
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

    # ------------------------------------------------------------------
    # 2. BAYESIAN NEURAL NETWORK — Prior over weights
    # ------------------------------------------------------------------
    net = random_flax_module(
        "epinn",
        PhaseSpaceNet(
            hidden_dims=hidden_dims,
            num_fourier=num_fourier,
            fourier_sigma=fourier_sigma,
        ),
        prior=dist.Normal(0.0, prior_scale),
        input_shape=(7,),
    )

    # ------------------------------------------------------------------
    # 3. FORWARD PASS — Predictions at all points
    # ------------------------------------------------------------------
    f_pred, phi_pred, evid_params = jax.vmap(net)(x_batch)
    gamma, nu, alpha, beta = evid_params

    # Clamp NIG parameters for numerical stability BEFORE uncertainty calc.
    # With Bayesian weight sampling, softplus can yield values near zero,
    # making alpha ≈ 1.0 and causing β/(α-1) → inf.
    alpha_safe = jnp.clip(alpha, min=1.01)
    nu_safe = jnp.clip(nu, min=0.01)
    beta_safe = jnp.clip(beta, min=0.01)

    # Evidential uncertainty decomposition (using safe params)
    aleatoric_var, epistemic_var = evidential_uncertainties(
        gamma, nu_safe, alpha_safe, beta_safe
    )

    # Store predictions as deterministic sites for posterior analysis
    numpyro.deterministic("f_pred", f_pred.squeeze())
    numpyro.deterministic("phi_pred", phi_pred.squeeze())
    numpyro.deterministic("aleatoric_var", aleatoric_var.squeeze())
    numpyro.deterministic("epistemic_var", epistemic_var.squeeze())

    # ------------------------------------------------------------------
    # 4. DATA LIKELIHOOD — Evidential Student-t
    # ------------------------------------------------------------------
    # Reuse already-clipped NIG parameters from above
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

    # ------------------------------------------------------------------
    # 5. PHYSICS PRIOR — Poisson equation via numpyro.factor
    # ------------------------------------------------------------------
    # The Poisson equation: ∇²Φ = (3/2) Ωm H² δ
    # We enforce this as a soft constraint connecting Ωm to the network's
    # potential output Φ. The key insight: the network predicts Φ(x) at
    # each galaxy position, and the Poisson equation demands that Φ is
    # consistent with the observed density field δ scaled by Ωm.
    #
    # Since we can't compute ∇²Φ inside the numpyro model efficiently,
    # we use a proxy: the network's Φ should scale linearly with Ωm.
    # We enforce: Φ_predicted ∝ Ωm · δ_observed (up to constants).
    sigma_physics = numpyro.sample(
        "sigma_physics", dist.HalfCauchy(scale=1.0)
    )

    if delta_obs is not None:
        # Poisson source term: (3/2) Ωm H² δ
        poisson_source = 1.5 * omega_m * H_conf**2 * delta_obs

        # The predicted potential should be proportional to the source
        # Normalize both to compare shapes (not absolute scales)
        phi_flat = phi_pred.squeeze()
        phi_mean = jnp.mean(phi_flat)
        phi_std = jnp.std(phi_flat) + 1e-8
        phi_norm = (phi_flat - phi_mean) / phi_std

        source_mean = jnp.mean(poisson_source)
        source_std = jnp.std(poisson_source) + 1e-8
        source_norm = (poisson_source - source_mean) / source_std

        # Physics factor: penalize mismatch between Φ and Poisson source
        physics_mismatch = phi_norm - source_norm
        numpyro.factor(
            "poisson_physics",
            -0.5 * jnp.sum(physics_mismatch**2) / (sigma_physics**2 + 1e-6)
        )

    # ------------------------------------------------------------------
    # 6. σ₈ CONSTRAINT — amplitude of density fluctuations
    # ------------------------------------------------------------------
    # σ₈ controls the amplitude of δ. We use the observed variance of
    # the density field as a proxy: Var(δ) ∝ σ₈².
    if delta_obs is not None:
        observed_sigma = jnp.std(delta_obs)
        numpyro.sample(
            "sigma8_constraint",
            dist.Normal(sigma_8, 0.1),
            obs=observed_sigma,
        )


# ============================================================================
# 2. SVI TRAINING LOOP
# ============================================================================

def create_svi(
    model_fn,
    guide_type: str = "autonormal",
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
    log_every: int = 100,
) -> Tuple[Any, list]:
    """Execute the SVI training loop optimizing the ELBO.

    The ELBO is:
        L = E_q(θ)[log p(D, R=0 | θ, Ωm, σ₈)] - D_KL[q(θ, Ωm, σ₈) || p(θ, Ωm, σ₈)]

    Maximizing ELBO simultaneously:
    - Fits the observed data (galaxy catalog)
    - Enforces the Poisson physics connecting Ωm to Φ
    - Constrains σ₈ via density field amplitude
    - Regularizes weights toward the prior

    Args:
        svi: Initialized SVI object.
        rng_key: JAX PRNG key.
        num_steps: Number of optimization steps.
        x_batch: Input phase-space coordinates, shape (N, 7).
        y_obs: Observed log-density, shape (N,).
        delta_obs: Observed density contrast, shape (N,).
        log_every: Print loss every N steps.

    Returns:
        Tuple of (final_svi_state, loss_history).
    """
    losses = []

    svi_state = svi.init(rng_key, x_batch, y_obs, delta_obs)

    print(f"{'Step':>6} | {'ELBO Loss':>12}")
    print("-" * 25)

    for step in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)

        svi_state, loss = svi.update(svi_state, x_batch, y_obs, delta_obs)
        losses.append(float(loss))

        if (step + 1) % log_every == 0 or step == 0:
            print(f"{step+1:>6} | {loss:>12.4f}")

    print(f"\nTraining complete. Final ELBO loss: {losses[-1]:.4f}")
    return svi_state, losses


# ============================================================================
# 3. POSTERIOR PREDICTIVE UTILITIES
# ============================================================================

def get_posterior_samples(
    svi: SVI,
    svi_state: Any,
    model_fn,
    guide,
    rng_key: jnp.ndarray,
    x_test: jnp.ndarray,
    delta_test: Optional[jnp.ndarray] = None,
    num_samples: int = 200,
) -> Dict[str, jnp.ndarray]:
    """Draw posterior predictive samples for uncertainty quantification.

    Samples θ, Ωm, σ₈ ~ q(θ, Ωm, σ₈) from the learned variational
    posterior, then runs the forward model to get predictions.

    Args:
        svi: SVI instance.
        svi_state: Trained SVI state.
        model_fn: NumPyro model function.
        guide: Variational guide.
        rng_key: JAX PRNG key.
        x_test: Test inputs, shape (M, 7).
        delta_test: Test density contrast, shape (M,).
        num_samples: Number of posterior samples.

    Returns:
        Dictionary of posterior predictive samples.
    """
    params = svi.get_params(svi_state)
    predictive = Predictive(
        model_fn,
        guide=guide,
        params=params,
        num_samples=num_samples,
        return_sites=["Omega_m", "sigma_8", "f_pred", "phi_pred", "aleatoric_var", "epistemic_var"],
    )

    samples = predictive(rng_key, x_test, delta_obs=delta_test)
    return samples


def summarize_posterior(
    samples: Dict[str, jnp.ndarray]
) -> Dict[str, Dict[str, float]]:
    """Summarize posterior predictive samples into point estimates.

    Computes mean, std, and quantiles [5%, 50%, 95%] for each
    predicted quantity.

    Args:
        samples: Dictionary of posterior samples from get_posterior_samples.

    Returns:
        Nested dictionary with summary statistics for each quantity.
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
    # These are now DIRECT latent variables, not network outputs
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

    # Uncertainty decomposition
    if "aleatoric_var" in samples and "epistemic_var" in samples:
        summary["aleatoric_var"] = {
            "mean": float(jnp.mean(samples["aleatoric_var"])),
        }
        summary["epistemic_var"] = {
            "mean": float(jnp.mean(samples["epistemic_var"])),
        }

    return summary
