"""
epinn.graph - Point-cloud kNN graph topology and discrete differential operators.
"""

from typing import Dict, Any, Optional
import numpy as np
import jax
import jax.numpy as jnp
from scipy.spatial import cKDTree


def build_knn_graph(
    positions: np.ndarray,
    k: int = 16,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """Builds a directed k-Nearest Neighbors graph from 3D comoving positions.

    Args:
        positions: Galaxy Cartesian coordinates, shape (N, 3) in Mpc/h.
        k: Number of nearest neighbors per node.
        eps: Small constant to avoid zero distances.

    Returns:
        Dictionary with senders, receivers, squared edge distances, and metadata.
    """
    n_nodes = positions.shape[0]
    tree = cKDTree(positions)
    # Query k+1 neighbors because the closest is the point itself
    distances, indices = tree.query(positions, k=k + 1)

    neighbor_distances = distances[:, 1:]
    neighbor_indices = indices[:, 1:]

    senders = np.repeat(np.arange(n_nodes, dtype=np.int32), k)
    receivers = neighbor_indices.flatten().astype(np.int32)
    edge_distances = neighbor_distances.flatten().astype(np.float32)
    edge_dist_sq = (edge_distances ** 2).astype(np.float32)
    edge_vectors = (positions[receivers] - positions[senders]).astype(np.float32)

    return {
        "senders": senders,
        "receivers": receivers,
        "edge_dist_sq": edge_dist_sq,
        "edge_distances": edge_distances,
        "edge_vectors": edge_vectors,
        "k": k,
        "n_nodes": n_nodes,
        "n_edges": n_nodes * k,
    }


def graph_laplacian_phi(
    phi: jnp.ndarray,
    senders: jnp.ndarray,
    receivers: jnp.ndarray,
    edge_dist_sq: jnp.ndarray,
    n_nodes: int,
    k: int = 16,
    n_dim: int = 3,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """Computes the discrete mesh-free Graph Laplacian for scalar field Phi.

    Formula:
        (nabla^2 Phi)_i = (2 * n_dim / k) * sum_{j in N(i)} (Phi_j - Phi_i) / (||x_j - x_i||^2 + eps)

    Args:
        phi: Scalar field at each node, shape (N,) or (N, 1).
        senders: Source node indices of kNN edges, shape (E,).
        receivers: Target node indices of kNN edges, shape (E,).
        edge_dist_sq: Squared distance for each edge, shape (E,).
        n_nodes: Total number of nodes N.
        k: Neighbor count per node.
        n_dim: Spatial dimensionality (default: 3).
        eps: Regularization constant preventing division by zero.

    Returns:
        Laplacian (nabla^2 Phi) at each node, shape (N,).
    """
    phi_flat = phi.squeeze()
    phi_diff = phi_flat[receivers] - phi_flat[senders]
    weights = phi_diff / (edge_dist_sq + eps)

    lap = jnp.zeros(n_nodes, dtype=phi.dtype).at[senders].add(weights)
    lap = (2.0 * float(n_dim) / float(k)) * lap
    return lap
