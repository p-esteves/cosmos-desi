"""
epinn.models - Flax neural network architectures and evidential heads.
"""

from typing import Tuple, Dict, Any, Optional
import jax
import jax.numpy as jnp
from flax import linen as nn


class FourierFeatures(nn.Module):
    """Random Fourier Feature encoding for high-frequency coordinate mapping (Tancik et al. 2020)."""
    num_features: int = 128
    sigma: float = 10.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        B = self.param(
            "frequency_matrix",
            nn.initializers.normal(stddev=self.sigma),
            (x.shape[-1], self.num_features),
        )
        x_proj = 2.0 * jnp.pi * x @ B
        return jnp.concatenate([jnp.sin(x_proj), jnp.cos(x_proj)], axis=-1)


class PhaseSpaceNet(nn.Module):
    """Continuous coordinate neural network mapping (x, y, z, tau) -> (f, Phi, NIG evidential params).

    Outputs:
        f: Predicted density/phase-space distribution, shape (..., 1)
        phi: Gravitational potential, shape (..., 1)
        evidential_params: Tuple of (gamma, nu, alpha, beta)
            - gamma: predictive mean
            - nu: evidence degrees of freedom (> 0)
            - alpha: inverse-gamma shape parameter (> 1)
            - beta: inverse-gamma scale parameter (> 0)
    """
    hidden_dims: Tuple[int, ...] = (128, 128)
    num_fourier: int = 128
    fourier_sigma: float = 10.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, Tuple[jnp.ndarray, ...]]:
        h = FourierFeatures(
            num_features=self.num_fourier,
            sigma=self.fourier_sigma,
        )(x)

        for i, dim in enumerate(self.hidden_dims):
            h_in = h
            h = nn.Dense(dim, name=f"dense_{i}")(h)
            h = nn.silu(h)
            if h_in.shape[-1] != dim:
                h_in = nn.Dense(dim, name=f"skip_proj_{i}")(h_in)
            h = h + h_in

        f_pred = nn.Dense(1, name="head_f")(h)
        phi_pred = nn.Dense(1, name="head_phi")(h)

        evid_raw = nn.Dense(4, name="head_evidential")(h)
        gamma = evid_raw[..., 0:1]
        nu = nn.softplus(evid_raw[..., 1:2]) + 1e-4
        alpha = nn.softplus(evid_raw[..., 2:3]) + 1.01
        beta = nn.softplus(evid_raw[..., 3:4]) + 1e-4

        return f_pred, phi_pred, (gamma, nu, alpha, beta)


def evidential_uncertainties(
    gamma: jnp.ndarray,
    nu: jnp.ndarray,
    alpha: jnp.ndarray,
    beta: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Decomposes NIG evidential distribution into aleatoric and epistemic uncertainties.

    Aleatoric variance:  E[sigma^2] = beta / (alpha - 1)
    Epistemic variance:  Var[mu]    = beta / (nu * (alpha - 1))
    """
    alpha_safe = jnp.clip(alpha, min=1.01)
    nu_safe = jnp.clip(nu, min=1e-4)
    beta_safe = jnp.clip(beta, min=1e-4)

    aleatoric_var = beta_safe / (alpha_safe - 1.0)
    epistemic_var = beta_safe / (nu_safe * (alpha_safe - 1.0))
    return aleatoric_var, epistemic_var


def create_phase_space_model(
    rng_key: jnp.ndarray,
    hidden_dims: Tuple[int, ...] = (128, 128),
    num_fourier: int = 128,
    fourier_sigma: float = 10.0,
) -> Tuple[PhaseSpaceNet, Dict[str, Any]]:
    """Helper to initialize Flax PhaseSpaceNet weights with dummy 4D input."""
    model = PhaseSpaceNet(
        hidden_dims=hidden_dims,
        num_fourier=num_fourier,
        fourier_sigma=fourier_sigma,
    )
    dummy_input = jnp.zeros(4)
    params = model.init(rng_key, dummy_input)
    return model, params
