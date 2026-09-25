"""
model_physics.py - Mecanismo físico para o emulador cosmológico Graph E-PINN.
Implementa a rede neural com cabeça evidencial NIG e operador de Laplaciano de Grafo.
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from functools import partial
from typing import Tuple, Callable, Optional

class FourierFeatures(nn.Module):
    """
    Random Fourier Feature encoding para otimizar o aprendizado de altas frequências.
    Baseado no mapeamento proposto por Tancik et al. (2020).
    """
    num_features: int = 128
    sigma: float = 10.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # B is a trainable random projection matrix initialized with standard deviation sigma
        B = self.param(
            'frequency_matrix',
            nn.initializers.normal(stddev=self.sigma),
            (x.shape[-1], self.num_features)
        )
        # Project and apply sin/cos
        x_proj = 2.0 * jnp.pi * x @ B
        return jnp.concatenate([jnp.sin(x_proj), jnp.cos(x_proj)], axis=-1)


# Arquitetura da Rede Neural

class PhaseSpaceNet(nn.Module):
    """
    Mapeia as coordenadas 4D (x, y, z, τ) para as predições físicas (f, phi) e 
    parâmetros da distribuição Normal-Inverse-Gamma.
    Os parâmetros cosmológicos (Ωm, σ8) são definidos diretamente no NumPyro 
    como variáveis latentes para preservar o fluxo do gradiente.
    """
    hidden_dims: Tuple[int, ...] = (128, 128)
    num_fourier: int = 128
    fourier_sigma: float = 10.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, Tuple[jnp.ndarray, ...]]:
        """Forward pass.

        Args:
            x: Input tensor of shape (..., 4) containing
               (x, y, z, τ).

        Returns:
            Tuple of (f, phi, evidential_params):
                - f: phase-space/density distribution value, shape (..., 1)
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

        # --- Output Head 1: Distribution/density value f ---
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


# Alias para retrocompatibilidade
CosmologyNet = PhaseSpaceNet


# Laplaciano de Grafo Discreto (Mesh-Free Discrete Poisson Operator)

def graph_laplacian_phi(
    phi: jnp.ndarray,
    senders: jnp.ndarray,
    receivers: jnp.ndarray,
    edge_dist_sq: jnp.ndarray,
    n_nodes: int,
    k: int = 16,
    n_dim: int = 3,
) -> jnp.ndarray:
    """Calcula o Laplaciano de Grafo discreto para o potencial gravitacional Φ.

    Fórmula: ∇²Φ_i ≈ (2d / k) * Σ_{j ∈ N(i)} (Φ_j - Φ_i) / ||x_j - x_i||²

    Args:
        phi: Potencial gravitacional em cada nó, shape (N, 1) ou (N,).
        senders: Índices dos nós de origem das arestas kNN, shape (E,).
        receivers: Índices dos nós de destino das arestas kNN, shape (E,).
        edge_dist_sq: Distância ao quadrado de cada aresta, shape (E,).
        n_nodes: Número total de nós N.
        k: Número de vizinhos mais próximos.
        n_dim: Dimensão espacial (default: 3).

    Returns:
        Laplaciano (∇²Φ) em cada nó, shape (N,).
    """
    phi_flat = phi.squeeze()
    phi_diff = phi_flat[receivers] - phi_flat[senders]
    weights = phi_diff / (edge_dist_sq + 1e-8)

    lap = jnp.zeros(n_nodes).at[senders].add(weights)
    lap = (2.0 * n_dim / float(k)) * lap
    return lap


# Funções Auxiliares Escalares (Autodiff 4D Referência)

def make_scalar_net_f(apply_fn: Callable, params: dict) -> Callable:
    """Create a scalar-valued function f(x,y,z,τ) → scalar.

    Args:
        apply_fn: The network's apply method (e.g., model.apply).
        params: Frozen parameter dict for the network.

    Returns:
        A function mapping 4 scalar inputs to the scalar f value.
    """
    def net_f(x, y, z, tau):
        inputs = jnp.array([x, y, z, tau])
        f_val, _, _ = apply_fn(params, inputs)
        return f_val.squeeze()
    return net_f


def make_scalar_net_phi(apply_fn: Callable, params: dict) -> Callable:
    """Create a scalar-valued function Φ(x,y,z,τ) → scalar.

    Args:
        apply_fn: The network's apply method.
        params: Frozen parameter dict for the network.

    Returns:
        A function mapping 4 scalar inputs to the scalar Φ value.
    """
    def net_phi(x, y, z, tau):
        inputs = jnp.array([x, y, z, tau])
        _, phi_val, _ = apply_fn(params, inputs)
        return phi_val.squeeze()
    return net_phi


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


def create_model(
    rng_key: jnp.ndarray,
    hidden_dims: Tuple[int, ...] = (128, 128),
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
    # Dummy input: single 4D coordinate point (x, y, z, tau)
    dummy_input = jnp.zeros(4)
    params = model.init(rng_key, dummy_input)
    return model, params

