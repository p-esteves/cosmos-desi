"""
model_physics.py — Physics Engine for Graph E-PINN Cosmological Emulator
=========================================================================

This module implements:
1. PhaseSpaceNet: A Flax neural network that maps 7D phase-space coordinates
   (x, y, z, vx, vy, vz, τ) to the phase-space distribution f, gravitational
   potential Φ, evidential (NIG) uncertainty parameters, and cosmological
   parameter predictions (Ωm, σ8).

2. Vlasov-Poisson residual computation via composable jax.grad, enforcing
   the collisionless Boltzmann equation in comoving/conformal coordinates:

       ∂f/∂τ + (v/a)·∇_x f − ∇_x Φ · ∇_v f = 0

3. Poisson equation residual:

       ∇²Φ = (3/2) Ωm H_conf² δ

References:
    - Peebles, P.J.E. (1980). The Large-Scale Structure of the Universe.
    - Amini et al. (2020). Deep Evidential Regression. NeurIPS.
    - Raissi et al. (2019). Physics-informed neural networks. JCP.
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from functools import partial
from typing import Tuple, Callable, Optional

# ============================================================================
# 1. FOURIER FEATURE ENCODING
# ============================================================================

class FourierFeatures(nn.Module):
    """Random Fourier Feature encoding for improved high-frequency learning.

    Maps input coordinates x ∈ ℝ^d to:
        γ(x) = [sin(2π B x), cos(2π B x)]  ∈ ℝ^{2·num_features}

    where B is a fixed random matrix sampled from N(0, σ²).
    This helps neural networks learn high-frequency PDE solutions
    (Tancik et al., 2020 — Fourier Features Let Networks Learn
    High Frequency Functions in Low Dimensional Domains).

    Attributes:
        num_features: Number of Fourier basis functions.
        sigma: Standard deviation of the frequency matrix B.
    """
    num_features: int = 128
    sigma: float = 10.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # B is a fixed (non-trainable) random projection matrix
        B = self.param(
            'frequency_matrix',
            nn.initializers.normal(stddev=self.sigma),
            (x.shape[-1], self.num_features)
        )
        # Project and apply sin/cos
        x_proj = 2.0 * jnp.pi * x @ B
        return jnp.concatenate([jnp.sin(x_proj), jnp.cos(x_proj)], axis=-1)


# ============================================================================
# 2. PHASE-SPACE NEURAL NETWORK
# ============================================================================

class PhaseSpaceNet(nn.Module):
    """Neural network mapping 7D phase-space to physical quantities.

    Architecture:
        Input: (x, y, z, vx, vy, vz, τ) ∈ ℝ⁷
          ↓
        [Fourier Feature Encoding] → ℝ^{2·num_fourier}
          ↓
        [Residual MLP] — hidden_dims layers with SiLU + skip connections
          ↓  ↓  ↓
        Head 1: f (phase-space distribution, scalar)
        Head 2: Φ (gravitational potential, scalar)
        Head 3: (γ, ν, α, β) — NIG evidential parameters

    Note: Cosmological parameters (Ωm, σ8) are NOT predicted by this
    network. They are modeled as direct latent variables in the NumPyro
    model for proper gradient flow during SVI.

    The evidential head outputs parameters of a Normal-Inverse-Gamma
    distribution following Amini et al. (2020):
        - γ: predicted mean
        - ν > 0: virtual evidence for the mean (softplus)
        - α > 1: shape of inverse-gamma (softplus + 1)
        - β > 0: scale of inverse-gamma (softplus)

    Aleatoric uncertainty: E[σ²] = β / (α - 1)
    Epistemic uncertainty:  Var[μ] = β / (ν(α - 1))

    Attributes:
        hidden_dims: Sequence of hidden layer widths.
        num_fourier: Number of Fourier features.
        fourier_sigma: Scale of Fourier frequency matrix.
    """
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 256)
    num_fourier: int = 128
    fourier_sigma: float = 10.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, ...]:
        """Forward pass.

        Args:
            x: Input tensor of shape (..., 7) containing
               (x, y, z, vx, vy, vz, τ).

        Returns:
            Tuple of (f, phi, evidential_params):
                - f: phase-space distribution value, shape (..., 1)
                - phi: gravitational potential, shape (..., 1)
                - evidential_params: (γ, ν, α, β), each shape (..., 1)
        """
        # --- Fourier encoding ---
        h = FourierFeatures(
            num_features=self.num_fourier,
            sigma=self.fourier_sigma
        )(x)

        # --- Residual MLP backbone ---
        for i, dim in enumerate(self.hidden_dims):
            h_in = h
            h = nn.Dense(dim, name=f'dense_{i}')(h)
            h = nn.silu(h)
            # Skip connection (project if dimensions differ)
            if h_in.shape[-1] != dim:
                h_in = nn.Dense(dim, name=f'skip_proj_{i}')(h_in)
            h = h + h_in

        # --- Output Head 1: Phase-space distribution f ---
        f = nn.Dense(1, name='head_f')(h)

        # --- Output Head 2: Gravitational potential Φ ---
        phi = nn.Dense(1, name='head_phi')(h)

        # --- Output Head 3: Evidential NIG parameters ---
        evid_raw = nn.Dense(4, name='head_evidential')(h)
        gamma = evid_raw[..., 0:1]                          # mean (unconstrained)
        nu = nn.softplus(evid_raw[..., 1:2])                # ν > 0
        alpha = nn.softplus(evid_raw[..., 2:3]) + 1.0       # α > 1
        beta = nn.softplus(evid_raw[..., 3:4])              # β > 0

        evidential_params = (gamma, nu, alpha, beta)
        return f, phi, evidential_params


# ============================================================================
# 3. VLASOV-POISSON RESIDUAL VIA JAX.GRAD
# ============================================================================

def make_scalar_net_f(apply_fn: Callable, params: dict) -> Callable:
    """Create a scalar-valued function f(x,y,z,vx,vy,vz,τ) → scalar.

    This wraps the network's apply function so that jax.grad can
    differentiate with respect to individual scalar inputs.

    Args:
        apply_fn: The network's apply method (e.g., model.apply).
        params: Frozen parameter dict for the network.

    Returns:
        A function mapping 7 scalar inputs to the scalar f value.
    """
    def net_f(x, y, z, vx, vy, vz, tau):
        inputs = jnp.array([x, y, z, vx, vy, vz, tau])
        f_val, _, _, _ = apply_fn(params, inputs)
        return f_val.squeeze()
    return net_f


def make_scalar_net_phi(apply_fn: Callable, params: dict) -> Callable:
    """Create a scalar-valued function Φ(x,y,z,vx,vy,vz,τ) → scalar.

    Args:
        apply_fn: The network's apply method.
        params: Frozen parameter dict for the network.

    Returns:
        A function mapping 7 scalar inputs to the scalar Φ value.
    """
    def net_phi(x, y, z, vx, vy, vz, tau):
        inputs = jnp.array([x, y, z, vx, vy, vz, tau])
        _, phi_val, _, _ = apply_fn(params, inputs)
        return phi_val.squeeze()
    return net_phi


def vlasov_poisson_residual(
    apply_fn: Callable,
    params: dict,
    x: float, y: float, z: float,
    vx: float, vy: float, vz: float,
    tau: float,
    scale_factor: float = 1.0
) -> float:
    """Compute the Vlasov-Poisson PDE residual at a single phase-space point.

    The collisionless Boltzmann (Vlasov) equation in comoving coordinates
    and conformal time reads:

        R_VP = ∂f/∂τ + (1/a)(v · ∇_x f) − (∇_x Φ) · (∇_v f) = 0

    where:
        - f(x, v, τ) is the phase-space distribution function
        - Φ(x, τ) is the gravitational potential
        - a is the cosmological scale factor
        - v = (vx, vy, vz) is the peculiar velocity
        - ∇_x and ∇_v are gradients w.r.t. position and velocity

    This function computes R_VP using composable jax.grad, treating the
    network output as a differentiable function of its scalar inputs.

    Args:
        apply_fn: Network apply function.
        params: Network parameters.
        x, y, z: Comoving spatial coordinates.
        vx, vy, vz: Peculiar velocity components.
        tau: Conformal time.
        scale_factor: Cosmological scale factor a(τ).

    Returns:
        Scalar residual R_VP (should be ≈ 0 if physics is satisfied).
    """
    net_f = make_scalar_net_f(apply_fn, params)
    net_phi = make_scalar_net_phi(apply_fn, params)

    # ∂f/∂τ — temporal derivative
    df_dtau = jax.grad(net_f, argnums=6)(x, y, z, vx, vy, vz, tau)

    # ∇_x f = (∂f/∂x, ∂f/∂y, ∂f/∂z) — spatial gradient of f
    df_dx = jax.grad(net_f, argnums=0)(x, y, z, vx, vy, vz, tau)
    df_dy = jax.grad(net_f, argnums=1)(x, y, z, vx, vy, vz, tau)
    df_dz = jax.grad(net_f, argnums=2)(x, y, z, vx, vy, vz, tau)

    # ∇_v f = (∂f/∂vx, ∂f/∂vy, ∂f/∂vz) — velocity gradient of f
    df_dvx = jax.grad(net_f, argnums=3)(x, y, z, vx, vy, vz, tau)
    df_dvy = jax.grad(net_f, argnums=4)(x, y, z, vx, vy, vz, tau)
    df_dvz = jax.grad(net_f, argnums=5)(x, y, z, vx, vy, vz, tau)

    # ∇_x Φ = (∂Φ/∂x, ∂Φ/∂y, ∂Φ/∂z) — gravitational force
    dphi_dx = jax.grad(net_phi, argnums=0)(x, y, z, vx, vy, vz, tau)
    dphi_dy = jax.grad(net_phi, argnums=1)(x, y, z, vx, vy, vz, tau)
    dphi_dz = jax.grad(net_phi, argnums=2)(x, y, z, vx, vy, vz, tau)

    # Vlasov equation: ∂f/∂τ + (1/a)(v·∇_x f) − (∇_x Φ)·(∇_v f) = 0
    advection = (1.0 / scale_factor) * (
        vx * df_dx + vy * df_dy + vz * df_dz
    )
    force_term = (
        dphi_dx * df_dvx + dphi_dy * df_dvy + dphi_dz * df_dvz
    )

    residual = df_dtau + advection - force_term
    return residual


def poisson_residual(
    apply_fn: Callable,
    params: dict,
    x: float, y: float, z: float,
    vx: float, vy: float, vz: float,
    tau: float,
    omega_m: float = 0.3,
    H_conf: float = 1.0,
    delta: float = 0.0
) -> float:
    """Compute the Poisson equation residual at a single spatial point.

    The Poisson equation in comoving coordinates relates the gravitational
    potential Φ to the density contrast δ:

        ∇²Φ = (3/2) Ωm H_conf² δ

    where:
        - ∇² = ∂²/∂x² + ∂²/∂y² + ∂²/∂z² is the spatial Laplacian
        - Ωm is the matter density parameter
        - H_conf = aH is the conformal Hubble parameter
        - δ = ρ/ρ̄ − 1 is the density contrast

    Args:
        apply_fn: Network apply function.
        params: Network parameters.
        x, y, z: Comoving spatial coordinates.
        vx, vy, vz: Peculiar velocity (passed for consistent interface).
        tau: Conformal time.
        omega_m: Matter density parameter Ωm.
        H_conf: Conformal Hubble parameter H_conf = aH.
        delta: Local density contrast δ (from data or network).

    Returns:
        Scalar residual R_Poisson (should be ≈ 0).
    """
    net_phi = make_scalar_net_phi(apply_fn, params)

    # ∂²Φ/∂x² — second spatial derivatives (Laplacian components)
    d2phi_dx2 = jax.grad(
        jax.grad(net_phi, argnums=0), argnums=0
    )(x, y, z, vx, vy, vz, tau)

    d2phi_dy2 = jax.grad(
        jax.grad(net_phi, argnums=1), argnums=1
    )(x, y, z, vx, vy, vz, tau)

    d2phi_dz2 = jax.grad(
        jax.grad(net_phi, argnums=2), argnums=2
    )(x, y, z, vx, vy, vz, tau)

    laplacian_phi = d2phi_dx2 + d2phi_dy2 + d2phi_dz2

    # Poisson: ∇²Φ − (3/2) Ωm H² δ = 0
    source = 1.5 * omega_m * H_conf**2 * delta
    residual = laplacian_phi - source
    return residual


# ============================================================================
# 4. BATCHED (VMAPPED) RESIDUAL FUNCTIONS
# ============================================================================

def make_batched_vlasov_residual(
    apply_fn: Callable,
    params: dict,
    scale_factor: float = 1.0
) -> Callable:
    """Create a vmapped Vlasov-Poisson residual for batch evaluation.

    Uses jax.vmap to efficiently compute the residual over N collocation
    points in parallel, critical for GPU utilization on Tesla T4.

    Args:
        apply_fn: Network apply function.
        params: Network parameters.
        scale_factor: Cosmological scale factor a(τ).

    Returns:
        Function mapping (N, 7) input array to (N,) residual array.
    """
    def single_residual(inputs):
        x, y, z, vx, vy, vz, tau = inputs
        return vlasov_poisson_residual(
            apply_fn, params, x, y, z, vx, vy, vz, tau,
            scale_factor=scale_factor
        )
    return jax.vmap(single_residual)


def make_batched_poisson_residual(
    apply_fn: Callable,
    params: dict,
    omega_m: float = 0.3,
    H_conf: float = 1.0
) -> Callable:
    """Create a vmapped Poisson residual for batch evaluation.

    Args:
        apply_fn: Network apply function.
        params: Network parameters.
        omega_m: Matter density parameter.
        H_conf: Conformal Hubble parameter.

    Returns:
        Function mapping (N, 7) inputs and (N,) deltas to (N,) residuals.
    """
    def single_residual(inputs, delta):
        x, y, z, vx, vy, vz, tau = inputs
        return poisson_residual(
            apply_fn, params, x, y, z, vx, vy, vz, tau,
            omega_m=omega_m, H_conf=H_conf, delta=delta
        )
    return jax.vmap(single_residual)


# ============================================================================
# 5. EVIDENTIAL UNCERTAINTY UTILITIES
# ============================================================================

def evidential_uncertainties(
    gamma: jnp.ndarray,
    nu: jnp.ndarray,
    alpha: jnp.ndarray,
    beta: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute aleatoric and epistemic uncertainties from NIG parameters.

    Given the Normal-Inverse-Gamma (NIG) posterior predicted by the
    evidential head, decompose the total predictive uncertainty into:

        Aleatoric:  E[σ²] = β / (α − 1)
        Epistemic:  Var[μ] = β / (ν · (α − 1))

    The aleatoric component captures irreducible data noise, while the
    epistemic component captures model uncertainty that decreases with
    more training data — critical for OOD detection in SBI.

    Args:
        gamma: Predicted mean, shape (..., 1).
        nu: Virtual evidence for mean (> 0), shape (..., 1).
        alpha: Inverse-gamma shape (> 1), shape (..., 1).
        beta: Inverse-gamma scale (> 0), shape (..., 1).

    Returns:
        Tuple of (aleatoric_var, epistemic_var), each shape (..., 1).
    """
    aleatoric_var = beta / (alpha - 1.0)
    epistemic_var = beta / (nu * (alpha - 1.0))
    return aleatoric_var, epistemic_var


# ============================================================================
# 6. CONVENIENCE: MODEL INITIALIZATION
# ============================================================================

def create_model(
    rng_key: jnp.ndarray,
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 256),
    num_fourier: int = 128,
    fourier_sigma: float = 10.0
) -> Tuple[PhaseSpaceNet, dict]:
    """Initialize the PhaseSpaceNet model and its parameters.

    Args:
        rng_key: JAX PRNG key for parameter initialization.
        hidden_dims: Tuple of hidden layer widths.
        num_fourier: Number of Fourier features.
        fourier_sigma: Scale of Fourier frequency matrix.

    Returns:
        Tuple of (model_instance, initialized_params).
    """
    model = PhaseSpaceNet(
        hidden_dims=hidden_dims,
        num_fourier=num_fourier,
        fourier_sigma=fourier_sigma
    )
    # Dummy input: single 7D phase-space point
    dummy_input = jnp.zeros(7)
    params = model.init(rng_key, dummy_input)
    return model, params
