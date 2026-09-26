"""
kaggle_script.py - Pipeline Graph E-PINN completo em GPU (Kaggle T4/P100)
Roda:
 1. Modelo Principal (10.000 galáxias, 2.000 steps SVI)
 2. Ablação sem física (--no-physics)
 3. Ablação com prior uniforme (--flat-prior)
 4. Teste de Validação / Coverage (5 realizações mock)
 5. Geração de figuras em PDF
"""

import os
import sys

# Auto-install dependencies on Kaggle GPU / Colab if needed
if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or "COLAB_GPU" in os.environ:
    os.system("pip install numpyro flax corner scipy --quiet")

import json
import time
import argparse
import numpy as np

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
from functools import partial
from typing import Tuple, Callable, Optional, Dict, Any

from scipy.spatial import cKDTree
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

import flax.linen as nn
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, autoguide
from numpyro.handlers import seed, trace, condition
from numpyro.contrib.module import flax_module

print("=" * 60)
print("  Graph E-PINN — Execucao em GPU Kaggle")
print(f"  JAX Version: {jax.__version__}")
print(f"  JAX Devices: {jax.devices()}")
print("=" * 60)

# Configure Matplotlib publication style
rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# ==========================================
# 1. DATA LOADER & SYNTHETIC MOCK GENERATION
# ==========================================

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


def generate_synthetic_catalog(
    n_galaxies: int = 3000,
    box_size: float = 500.0,
    seed: int = 42,
    omega_m_true: float = 0.315,
    sigma8_true: float = 0.811,
    galaxy_bias_true: float = 2.0,
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    pos = rng.uniform(0, box_size, size=(n_galaxies, 3))
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    tau = rng.uniform(0.1, 0.9, size=n_galaxies)

    # Gaussian Random Field density contrast (z = 0 simulation box -> D = 1.0)
    k_grid = np.fft.fftfreq(32, d=box_size / 32)
    kx, ky, kz = np.meshgrid(k_grid, k_grid, k_grid, indexing="ij")
    k_sq = kx**2 + ky**2 + kz**2
    k_sq[0, 0, 0] = 1.0

    D_growth = 1.0  # Comoving box at z=0 has D(0) = 1.0
    target_sigma_m = sigma8_true * D_growth
    pk = target_sigma_m**2 * (k_sq**(-1.5))
    pk[0, 0, 0] = 0.0

    random_phase = rng.normal(0, 1, size=(32, 32, 32)) + 1j * rng.normal(0, 1, size=(32, 32, 32))
    field_k = np.sqrt(pk) * random_phase
    field_3d = np.real(np.fft.ifftn(field_k))

    if np.std(field_3d) > 0:
        field_3d = (field_3d - np.mean(field_3d)) / np.std(field_3d) * target_sigma_m

    ix = np.clip((x / box_size * 32).astype(int), 0, 31)
    iy = np.clip((y / box_size * 32).astype(int), 0, 31)
    iz = np.clip((z / box_size * 32).astype(int), 0, 31)
    delta_m_nodes = field_3d[ix, iy, iz]

    noise = rng.normal(0, 0.05, size=n_galaxies)
    delta_g_nodes = galaxy_bias_true * delta_m_nodes + noise

    return {
        "x": x, "y": y, "z": z, "tau": tau,
        "delta": delta_g_nodes,
        "delta_m": delta_m_nodes,
        "box_size": box_size,
    }


def estimate_knn_density(
    pos: np.ndarray, k: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(pos)
    distances, _ = tree.query(pos, k=k + 1)
    r_k = distances[:, -1]
    r_k = np.maximum(r_k, 1e-5)
    vol = (4.0 / 3.0) * np.pi * (r_k**3)
    rho = k / vol
    mean_rho = np.mean(rho)
    delta = (rho / mean_rho) - 1.0
    delta_transformed = np.log1p(np.maximum(delta, -0.99))
    return delta, delta_transformed


def build_knn_graph(
    pos: np.ndarray, k: int = 16
) -> Dict[str, Any]:
    N = pos.shape[0]
    tree = cKDTree(pos)
    distances, indices = tree.query(pos, k=k + 1)
    senders = np.repeat(np.arange(N), k)
    receivers = indices[:, 1:].flatten()
    edge_dist_sq = (distances[:, 1:] ** 2).flatten()
    return {
        "senders": senders,
        "receivers": receivers,
        "edge_dist_sq": edge_dist_sq,
        "k": k,
        "n_nodes": N,
    }

# ==========================================
# 2. NEURAL NETWORK & GRAPH LAPLACIAN
# ==========================================

class FourierFeatures(nn.Module):
    num_features: int = 64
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
    hidden_dims: Tuple[int, ...] = (128, 128)
    num_fourier: int = 64
    fourier_sigma: float = 10.0

    @nn.compact
    def __call__(self, x_tau: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        h = FourierFeatures(num_features=self.num_fourier, sigma=self.fourier_sigma)(x_tau)
        for dim in self.hidden_dims:
            h = nn.Dense(features=dim)(h)
            h = nn.silu(h)

        f_pred = nn.Dense(features=1, name="f_head")(h)
        phi_pred = nn.Dense(features=1, name="phi_head")(h)

        gamma = nn.Dense(features=1, name="gamma_head")(h)
        nu = nn.softplus(nn.Dense(features=1, name="nu_head")(h)) + 1e-6
        alpha = nn.softplus(nn.Dense(features=1, name="alpha_head")(h)) + 1.01
        beta = nn.softplus(nn.Dense(features=1, name="beta_head")(h)) + 1e-6

        return f_pred, phi_pred, (gamma, nu, alpha, beta)


def create_model(
    rng_key: jnp.ndarray,
    hidden_dims: Tuple[int, ...] = (128, 128),
    num_fourier: int = 64,
) -> Tuple[PhaseSpaceNet, Dict]:
    net = PhaseSpaceNet(hidden_dims=hidden_dims, num_fourier=num_fourier)
    dummy_input = jnp.zeros((1, 4))
    params = net.init(rng_key, dummy_input)
    return net, params


def graph_laplacian_phi(
    phi: jnp.ndarray,
    senders: jnp.ndarray,
    receivers: jnp.ndarray,
    edge_dist_sq: jnp.ndarray,
    n_nodes: int,
    k: int = 16,
    eps: float = 1e-5,
) -> jnp.ndarray:
    phi_i = phi[senders].squeeze()
    phi_j = phi[receivers].squeeze()
    diff = phi_j - phi_i
    weights = 2.0 * 3.0 / (edge_dist_sq + eps)
    weighted_diff = diff * weights
    lap = jax.ops.segment_sum(weighted_diff, senders, num_segments=n_nodes) / k
    return lap

# ==========================================
# 3. NUMPYRO BAYESIAN SVI INFERENCE
# ==========================================

def bayesian_epinn_model(
    x_batch: jnp.ndarray,
    y_obs: jnp.ndarray,
    delta_obs: Optional[jnp.ndarray] = None,
    graph_data: Optional[Dict[str, Any]] = None,
    use_physics: bool = True,
    use_flat_prior: bool = False,
    hidden_dims: Tuple[int, ...] = (128, 128),
    num_fourier: int = 64,
    fourier_sigma: float = 10.0,
    omega_m_prior_mean: float = 0.315,
    omega_m_prior_std: float = 0.05,
    sigma8_prior_mean: float = 0.811,
    sigma8_prior_std: float = 0.10,
    galaxy_bias_prior_mean: float = 2.0,
    galaxy_bias_prior_std: float = 0.30,
    H0: float = 100.0,
    z_mean: float = 0.0,
):
    N = x_batch.shape[0]
    # Adimensional units: H_conf = 1.0 ensures Poisson source term has O(1) magnitude
    # (previously H0/c ≈ 3.3e-4, making source term ~1e-8 and numerically irrelevant)
    H_conf = 1.0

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
            dist.TruncatedNormal(loc=sigma8_prior_mean, scale=sigma8_prior_std, low=0.3, high=1.4),
        )
        galaxy_bias = numpyro.sample(
            "galaxy_bias",
            dist.TruncatedNormal(loc=galaxy_bias_prior_mean, scale=galaxy_bias_prior_std, low=1.0, high=4.0),
        )

    # Derived composite parameter directly constrained by Poisson equation
    omega_m_over_b = numpyro.deterministic("Omega_m_over_b", omega_m / galaxy_bias)

    net = flax_module(
        "epinn",
        PhaseSpaceNet(hidden_dims=hidden_dims, num_fourier=num_fourier, fourier_sigma=fourier_sigma),
        input_shape=(4,),
    )

    f_pred, phi_pred, evid_params = jax.vmap(net)(x_batch)
    gamma, nu, alpha, beta = evid_params

    alpha_safe = jnp.clip(alpha, min=1.01)
    nu_safe = jnp.clip(nu, min=0.01)
    beta_safe = jnp.clip(beta, min=0.01)

    aleatoric_var = beta_safe / (alpha_safe - 1.0)
    epistemic_var = beta_safe / (nu_safe * (alpha_safe - 1.0))

    numpyro.deterministic("f_pred", f_pred.squeeze())
    numpyro.deterministic("phi_pred", phi_pred.squeeze())
    numpyro.deterministic("aleatoric_var", aleatoric_var.squeeze())
    numpyro.deterministic("epistemic_var", epistemic_var.squeeze())

    df = 2.0 * alpha_safe.squeeze()
    loc = gamma.squeeze()
    scale_t = jnp.sqrt(beta_safe.squeeze() * (1.0 + nu_safe.squeeze()) / (nu_safe.squeeze() * alpha_safe.squeeze()) + 1e-6)

    with numpyro.plate("data", N):
        numpyro.sample("obs", dist.StudentT(df=df, loc=loc, scale=scale_t), obs=y_obs)

    if use_physics and delta_obs is not None and graph_data is not None and "senders" in graph_data:
        sigma_physics = numpyro.sample("sigma_physics", dist.HalfCauchy(scale=1.0))
        poisson_source = 1.5 * (omega_m / galaxy_bias) * (H_conf**2) * delta_obs
        lap_phi = graph_laplacian_phi(
            phi_pred, graph_data["senders"], graph_data["receivers"],
            graph_data["edge_dist_sq"], n_nodes=N, k=int(graph_data.get("k", 16))
        )
        physics_residual = lap_phi - poisson_source
        numpyro.factor("poisson_physics", -0.5 * jnp.sum(physics_residual**2) / (sigma_physics**2 + 1e-6))

    if delta_obs is not None:
        D_growth = 1.0 if z_mean <= 0.0 else growth_factor(omega_m_prior_mean, z_mean)
        expected_sigma_g = galaxy_bias * sigma_8 * D_growth
        observed_sigma_g = jnp.std(delta_obs)
        numpyro.sample("sigma8_amplitude", dist.Normal(expected_sigma_g, 0.30), obs=observed_sigma_g)


def train_svi_experiment(
    n_galaxies: int = 3000,
    num_steps: int = 800,
    use_physics: bool = True,
    use_flat_prior: bool = False,
    seed: int = 42,
    z_mean: float = 0.0,
    save_tag: Optional[str] = None,
) -> Dict[str, Any]:
    print(f"\n[RUN] n_galaxies={n_galaxies}, steps={num_steps}, physics={use_physics}, flat_prior={use_flat_prior}, seed={seed}")
    start_t = time.time()

    synth = generate_synthetic_catalog(n_galaxies=n_galaxies, seed=seed)
    pos = np.column_stack([synth["x"], synth["y"], synth["z"]])

    delta_raw, delta_log = estimate_knn_density(pos, k=16)
    graph_raw = build_knn_graph(pos, k=16)

    x_full = np.column_stack([synth["x"], synth["y"], synth["z"], synth["tau"]])
    x_mean, x_std = x_full.mean(axis=0), x_full.std(axis=0) + 1e-6
    x_norm = (x_full - x_mean) / x_std

    N = n_galaxies
    rng = np.random.RandomState(seed)
    perm = rng.permutation(N)
    n_train = int(0.8 * N)
    train_idx, test_idx = perm[:n_train], perm[n_train:]

    graph_data = {
        "senders": jnp.array(graph_raw["senders"]),
        "receivers": jnp.array(graph_raw["receivers"]),
        "edge_dist_sq": jnp.array(graph_raw["edge_dist_sq"]),
        "k": graph_raw["k"],
    }

    model_args = {
        "x_batch": jnp.array(x_norm[train_idx]),
        "y_obs": jnp.array(delta_log[train_idx]),
        "delta_obs": jnp.array(delta_raw[train_idx]),
        "graph_data": graph_data,
        "use_physics": use_physics,
        "use_flat_prior": use_flat_prior,
        "z_mean": z_mean,
    }

    # Full-rank multivariate normal variational guide (captures correlations & covariance)
    guide = autoguide.AutoMultivariateNormal(bayesian_epinn_model)
    optimizer = numpyro.optim.Adam(step_size=1e-3)
    svi = SVI(bayesian_epinn_model, guide, optimizer, loss=Trace_ELBO())

    rng_key = jax.random.PRNGKey(seed)
    rng_key, init_key = jax.random.split(rng_key)
    svi_state = svi.init(init_key, **model_args)

    losses = []
    print("  Training SVI with AutoMultivariateNormal guide...")
    for step in range(1, num_steps + 1):
        rng_key, step_key = jax.random.split(rng_key)
        svi_state, loss = svi.update(svi_state, **model_args)
        losses.append(float(loss))
        if step % 200 == 0 or step == 1 or step == num_steps:
            print(f"    Step {step:4d}/{num_steps} | Loss: {loss:.4f}")

    # Draw posterior predictive samples (1,000 samples for high-quality corner plots)
    params_svi = svi.get_params(svi_state)
    predictive = numpyro.infer.Predictive(guide, params=params_svi, num_samples=1000)
    rng_key, sample_key = jax.random.split(rng_key)

    test_args = model_args.copy()
    test_args["x_batch"] = jnp.array(x_norm[test_idx])
    test_args["y_obs"] = jnp.array(delta_log[test_idx])
    test_args["delta_obs"] = jnp.array(delta_raw[test_idx])

    samples = predictive(sample_key, **test_args)

    # Derived composite parameter directly constrained by Poisson equation
    if "Omega_m" in samples and "galaxy_bias" in samples:
        samples["Omega_m_over_b"] = np.array(samples["Omega_m"]) / np.array(samples["galaxy_bias"])

    summary = {}
    for pkey in ["Omega_m", "sigma_8", "galaxy_bias", "Omega_m_over_b"]:
        if pkey in samples:
            vals = np.array(samples[pkey])
            summary[pkey] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "q05": float(np.percentile(vals, 5)),
                "q50": float(np.percentile(vals, 50)),
                "q95": float(np.percentile(vals, 95)),
            }
            print(f"  -> {pkey}: {summary[pkey]['mean']:.4f} +/- {summary[pkey]['std']:.4f} (90% CI: [{summary[pkey]['q05']:.4f}, {summary[pkey]['q95']:.4f}])")

    elapsed = time.time() - start_t
    print(f"  Done in {elapsed:.1f}s")

    # Save raw posterior samples for authentic empirical corner plots
    if save_tag:
        npz_dict = {
            "Omega_m": np.array(samples["Omega_m"]),
            "sigma_8": np.array(samples["sigma_8"]),
            "galaxy_bias": np.array(samples["galaxy_bias"]),
        }
        if "Omega_m_over_b" in samples:
            npz_dict["Omega_m_over_b"] = np.array(samples["Omega_m_over_b"])
        np.savez(f"samples_{save_tag}.npz", **npz_dict)
        print(f"  Saved raw samples to: samples_{save_tag}.npz")

    return {
        "n_galaxies": n_galaxies,
        "steps": num_steps,
        "time_s": round(elapsed, 1),
        "summary": summary,
        "losses": losses,
        "samples": samples,
        "guide": guide,
        "svi": svi,
        "svi_state": svi_state,
        "test_idx": test_idx,
        "x_norm": x_norm,
        "delta_raw": delta_raw,
        "delta_log": delta_log,
        "synth": synth,
    }


# ==========================================
# 4. MAIN EXECUTION (GPU BATCH EXPERIMENTS)
# ==========================================

def main():
    print("\n--- Starting GPU Batch Experiments (Journal Calibration Suite) ---")
    start_all = time.time()

    # 1. Full Model (3,000 galaxies, 800 steps, AutoMultivariateNormal)
    print("\n>>> Run 1: Full Physics-Informed Model (MVN)")
    res_full = train_svi_experiment(
        n_galaxies=3000, num_steps=800, use_physics=True, use_flat_prior=False, seed=42, save_tag="synthetic"
    )
    with open("results_synthetic.json", "w") as f:
        json.dump(res_full["summary"], f, indent=2)
    with open("losses_synthetic.json", "w") as f:
        json.dump(res_full["losses"], f)

    # 2. Ablation: No Physics (3,000 galaxies, 800 steps)
    print("\n>>> Run 2: No-Physics Baseline Ablation")
    res_no_phys = train_svi_experiment(
        n_galaxies=3000, num_steps=800, use_physics=False, use_flat_prior=False, seed=42, save_tag="synthetic_no_physics"
    )
    with open("results_synthetic_no_physics.json", "w") as f:
        json.dump(res_no_phys["summary"], f, indent=2)

    # 3. Ablation: Flat Prior (3,000 galaxies, 800 steps)
    print("\n>>> Run 3: Flat-Prior Baseline Ablation")
    res_flat = train_svi_experiment(
        n_galaxies=3000, num_steps=800, use_physics=True, use_flat_prior=True, seed=42, save_tag="synthetic_flat_prior"
    )
    with open("results_synthetic_flat_prior.json", "w") as f:
        json.dump(res_flat["summary"], f, indent=2)

    # 4. Model Misspecification & OOD Diagnostics
    print("\n>>> Run 4: OOD Misspecification Diagnostics")
    test_idx = res_full["test_idx"]
    synth = res_full["synth"]
    pos_test = np.column_stack([synth["x"][test_idx], synth["y"][test_idx], synth["z"][test_idx]])
    delta_test = res_full["delta_raw"][test_idx]

    rng_ood = np.random.RandomState(999)
    eta = rng_ood.normal(0, 1, size=len(test_idx))
    delta_ood = delta_test * (1.0 + 0.35 * np.sin(pos_test[:, 0] / 50.0)) + 0.20 * eta
    delta_prime_ood = np.log1p(np.maximum(delta_ood, -0.99))

    # Compute standard test epistemic uncertainty via Predictive
    pred_std = numpyro.infer.Predictive(
        bayesian_epinn_model,
        guide=res_full["guide"],
        params=res_full["svi"].get_params(res_full["svi_state"]),
        num_samples=200,
        return_sites=["epistemic_var"],
    )
    samples_std = pred_std(
        jax.random.PRNGKey(999),
        x_batch=jnp.array(res_full["x_norm"][test_idx]),
        y_obs=jnp.array(res_full["delta_log"][test_idx]),
        delta_obs=jnp.array(res_full["delta_raw"][test_idx]),
        graph_data=None,
        use_physics=True,
    )
    epist_standard = np.array(samples_std["epistemic_var"]).mean(axis=0)

    # Compute OOD epistemic uncertainty & parameter recovery with Physics
    pred_ood = numpyro.infer.Predictive(
        bayesian_epinn_model,
        guide=res_full["guide"],
        params=res_full["svi"].get_params(res_full["svi_state"]),
        num_samples=500,
        return_sites=["Omega_m", "epistemic_var"],
    )
    samples_ood = pred_ood(
        jax.random.PRNGKey(888),
        x_batch=jnp.array(res_full["x_norm"][test_idx]),
        y_obs=jnp.array(delta_prime_ood),
        delta_obs=jnp.array(delta_ood),
        graph_data=None,
        use_physics=True,
    )
    epist_ood = np.array(samples_ood["epistemic_var"]).mean(axis=0)
    om_samples_pinn_ood = np.array(samples_ood["Omega_m"])

    # Compute OOD parameter recovery without Physics
    pred_ood_nophys = numpyro.infer.Predictive(
        bayesian_epinn_model,
        guide=res_no_phys["guide"],
        params=res_no_phys["svi"].get_params(res_no_phys["svi_state"]),
        num_samples=500,
        return_sites=["Omega_m"],
    )
    samples_ood_nophys = pred_ood_nophys(
        jax.random.PRNGKey(777),
        x_batch=jnp.array(res_full["x_norm"][test_idx]),
        y_obs=jnp.array(delta_prime_ood),
        delta_obs=jnp.array(delta_ood),
        graph_data=None,
        use_physics=False,
    )
    om_samples_nophys_ood = np.array(samples_ood_nophys["Omega_m"])

    spike_ratio = float(np.mean(epist_ood) / np.maximum(np.mean(epist_standard), 1e-12))
    ood_results = {
        "var_standard": epist_standard.tolist(),
        "var_ood": epist_ood.tolist(),
        "spike_ratio": spike_ratio,
        "om_pinn_mean": float(np.mean(om_samples_pinn_ood)),
        "om_pinn_std": float(np.std(om_samples_pinn_ood)),
        "om_nophys_mean": float(np.mean(om_samples_nophys_ood)),
        "om_nophys_std": float(np.std(om_samples_nophys_ood)),
    }
    with open("results_ood.json", "w") as f:
        json.dump(ood_results, f, indent=2)
    print(f"  OOD results saved: spike_ratio={spike_ratio:.2f}, PINN Om={ood_results['om_pinn_mean']:.3f}, No-Phys Om={ood_results['om_nophys_mean']:.3f}")

    # 5. Mock Coverage Calibration (10 independent realizations x 3,000 galaxies)
    print("\n>>> Run 5: Calibration Coverage Test (10 realizations)")
    seeds = [100, 110, 120, 130, 140, 150, 160, 170, 180, 190]
    om_true = 0.315
    s8_true = 0.811
    b_true = 2.000
    ratio_true = om_true / b_true  # 0.1575

    mock_results = []
    om_cov_count = 0
    s8_cov_count = 0
    b_cov_count = 0
    ratio_cov_count = 0

    for s in seeds:
        res = train_svi_experiment(n_galaxies=3000, num_steps=800, use_physics=True, use_flat_prior=False, seed=s)
        om_s = res["summary"].get("Omega_m", {})
        s8_s = res["summary"].get("sigma_8", {})
        b_s = res["summary"].get("galaxy_bias", {})
        ratio_s = res["summary"].get("Omega_m_over_b", {})

        om_cov = (om_s.get("q05", 0) <= om_true <= om_s.get("q95", 0))
        s8_cov = (s8_s.get("q05", 0) <= s8_true <= s8_s.get("q95", 0))
        b_cov = (b_s.get("q05", 0) <= b_true <= b_s.get("q95", 0))
        ratio_cov = (ratio_s.get("q05", 0) <= ratio_true <= ratio_s.get("q95", 0))

        if om_cov: om_cov_count += 1
        if s8_cov: s8_cov_count += 1
        if b_cov: b_cov_count += 1
        if ratio_cov: ratio_cov_count += 1

        mock_results.append({
            "seed": s,
            "Omega_m": om_s,
            "sigma_8": s8_s,
            "galaxy_bias": b_s,
            "Omega_m_over_b": ratio_s,
            "om_covered": om_cov,
            "s8_covered": s8_cov,
            "b_covered": b_cov,
            "ratio_covered": ratio_cov,
        })

    coverage_summary = {
        "n_realizations": len(seeds),
        "Omega_m_coverage": om_cov_count / len(seeds),
        "sigma_8_coverage": s8_cov_count / len(seeds),
        "galaxy_bias_coverage": b_cov_count / len(seeds),
        "Omega_m_over_b_coverage": ratio_cov_count / len(seeds),
        "realizations": mock_results,
    }
    with open("mock_validation_results.json", "w") as f:
        json.dump(coverage_summary, f, indent=2)
    print(f"  Coverage Summary (10 seeds):")
    print(f"    Omega_m:        {om_cov_count}/{len(seeds)} ({coverage_summary['Omega_m_coverage']*100:.1f}%)")
    print(f"    sigma_8:        {s8_cov_count}/{len(seeds)} ({coverage_summary['sigma_8_coverage']*100:.1f}%)")
    print(f"    galaxy_bias:    {b_cov_count}/{len(seeds)} ({coverage_summary['galaxy_bias_coverage']*100:.1f}%)")
    print(f"    Omega_m_over_b: {ratio_cov_count}/{len(seeds)} ({coverage_summary['Omega_m_over_b_coverage']*100:.1f}%)")

    # 6. Generate Publication Figures with True Empirical Samples
    print("\n>>> Run 6: Generating Publication Figures")
    if os.path.exists("generate_figures.py"):
        os.system("python generate_figures.py --results results_synthetic.json --losses losses_synthetic.json --results-no-physics results_synthetic_no_physics.json --results-flat-prior results_synthetic_flat_prior.json --results-ood results_ood.json")

    total_time = (time.time() - start_all) / 60.0
    print("\n" + "=" * 60)
    print(f"  ALL KAGGLE GPU EXPERIMENTS COMPLETED SUCCESSFULLY IN {total_time:.1f} MINUTES!")
    print("=" * 60)


if __name__ == "__main__":
    main()
