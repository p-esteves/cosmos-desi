"""
main.py - Unified CLI entry point for Graph E-PINN Cosmological Emulator.

Supports reproducible YAML configs, automated train/test graph reconstruction,
JIT-compiled SVI training, and comprehensive artifact serialization.
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

import epinn
from epinn.utils import load_config, save_experiment_results, get_git_hash
from epinn.data import generate_synthetic_mock, load_desi_catalog_fits
from epinn.graph import build_knn_graph
from epinn.inference import bayesian_epinn_model, create_svi, run_svi_training, sample_posterior


def parse_args():
    parser = argparse.ArgumentParser(description="Graph E-PINN Cosmological Emulator (epinn v0.2.0)")
    parser.add_argument(
        "--config", type=str, default="configs/synthetic_default.yaml",
        help="Path to YAML configuration file (default: configs/synthetic_default.yaml)"
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Force synthetic mock catalog mode regardless of config"
    )
    parser.add_argument(
        "--n-galaxies", type=int, default=None,
        help="Override number of galaxies in synthetic catalog"
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Override number of SVI training steps"
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override Adam learning rate"
    )
    parser.add_argument(
        "--guide", type=str, default=None, choices=["automvn", "autonormal"],
        help="Override variational guide type"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed"
    )
    parser.add_argument(
        "--no-physics", action="store_true",
        help="Disable Poisson equation physical prior constraint (ablation)"
    )
    parser.add_argument(
        "--flat-prior", action="store_true",
        help="Use uniform flat priors for cosmological parameters (ablation)"
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="Custom output tag prefix for serialized results"
    )
    parser.add_argument(
        "--out-dir", type=str, default=None,
        help="Output directory for saved artifacts"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Load configuration
    config = {}
    if args.config and Path(args.config).exists():
        print(f"[epinn] Loading configuration from: {args.config}")
        config = load_config(args.config)
    else:
        print(f"[epinn] Config file {args.config} not found. Using defaults.")

    # Apply CLI overrides
    data_cfg = config.get("data", {})
    net_cfg = config.get("network", {})
    phys_cfg = config.get("physics", {})
    priors_cfg = config.get("priors", {})
    train_cfg = config.get("training", {})
    out_cfg = config.get("output", {})

    mode = "synthetic" if args.synthetic else data_cfg.get("mode", "synthetic")
    seed = args.seed if args.seed is not None else data_cfg.get("seed", 42)
    n_galaxies = args.n_galaxies if args.n_galaxies is not None else data_cfg.get("n_galaxies", 3000)
    steps = args.steps if args.steps is not None else train_cfg.get("steps", 800)
    lr = args.lr if args.lr is not None else train_cfg.get("learning_rate", 1e-3)
    guide_type = args.guide if args.guide is not None else train_cfg.get("guide", "automvn")
    use_physics = False if args.no_physics else phys_cfg.get("use_physics", True)
    use_flat_prior = True if args.flat_prior else priors_cfg.get("use_flat_prior", False)
    num_samples = train_cfg.get("num_posterior_samples", 1000)
    tag = args.tag or out_cfg.get("tag", "run")
    out_dir = args.out_dir or out_cfg.get("output_dir", ".")

    # Adjust tag if ablation is enabled
    if not use_physics and "_no_physics" not in tag:
        tag += "_no_physics"
    if use_flat_prior and "_flat_prior" not in tag:
        tag += "_flat_prior"

    print("=" * 65)
    print(f"  Graph E-PINN Pipeline (epinn v{epinn.__version__})")
    print(f"  Git commit: {get_git_hash()[:8]}")
    print(f"  Device:     {jax.devices()[0]}")
    print(f"  Mode:       {mode} (N = {n_galaxies})")
    print(f"  SVI Steps:  {steps} | Guide: {guide_type} | lr = {lr}")
    print(f"  Physics:    {use_physics} | Flat Prior: {use_flat_prior}")
    print("=" * 65)

    rng_key = jax.random.PRNGKey(seed)

    # 2. Data Loading & Sub-graph construction
    t0 = time.time()
    if mode == "synthetic":
        print(f"\n[1/4] Generating synthetic catalog (N={n_galaxies}, seed={seed})...")
        mock = generate_synthetic_mock(
            n_galaxies=n_galaxies,
            box_size=data_cfg.get("box_size", 500.0),
            seed=seed,
            omega_m_true=data_cfg.get("ground_truth", {}).get("omega_m", 0.315),
            sigma8_true=data_cfg.get("ground_truth", {}).get("sigma_8", 0.811),
            galaxy_bias_true=data_cfg.get("ground_truth", {}).get("galaxy_bias", 2.0),
        )
        pos = mock["positions"]
        delta_raw = mock["delta"]
        delta_log = mock["delta_prime"]
        phase_space = mock["phase_space"]
        z_mean = 0.0
    else:
        fits_path = data_cfg.get("fits_path", "data/LRG_NGC_clustering.dat.fits")
        print(f"\n[1/4] Loading observational DESI catalog: {fits_path}...")
        desi_data = load_desi_catalog_fits(
            fits_path=fits_path,
            max_rows=data_cfg.get("max_rows", 5000),
            z_min=data_cfg.get("z_min", 0.4),
            z_max=data_cfg.get("z_max", 1.1),
            seed=seed,
            k_density=data_cfg.get("k_neighbors", 16),
        )
        pos = desi_data["positions"]
        delta_raw = desi_data["delta"]
        delta_log = desi_data["delta_prime"]
        phase_space = desi_data["phase_space"]
        z_mean = desi_data["z_mean"]

    n_total = pos.shape[0]
    train_split = data_cfg.get("train_split", 0.8)
    n_train = int(train_split * n_total)

    # Deterministic split
    perm = np.random.RandomState(seed).permutation(n_total)
    train_idx, test_idx = perm[:n_train], perm[n_train:]

    # Normalize 4D coordinates
    ps_mean, ps_std = phase_space.mean(axis=0), phase_space.std(axis=0) + 1e-6
    ps_norm = (phase_space - ps_mean) / ps_std

    # Build kNN graph STRICTLY over training nodes (avoids out-of-bounds indexing!)
    k_neighbors = data_cfg.get("k_neighbors", 16)
    print(f"  Building kNN graph strictly on training nodes (N_train={n_train}, k={k_neighbors})...")
    train_graph = build_knn_graph(pos[train_idx], k=k_neighbors)

    graph_data_train = {
        "senders": jnp.array(train_graph["senders"]),
        "receivers": jnp.array(train_graph["receivers"]),
        "edge_dist_sq": jnp.array(train_graph["edge_dist_sq"]),
        "k": k_neighbors,
    }

    train_kwargs = {
        "x_batch": jnp.array(ps_norm[train_idx]),
        "y_obs": jnp.array(delta_log[train_idx]),
        "delta_obs": jnp.array(delta_raw[train_idx]),
        "graph_data": graph_data_train,
        "hidden_dims": tuple(net_cfg.get("hidden_dims", [128, 128])),
        "num_fourier": net_cfg.get("num_fourier", 128),
        "fourier_sigma": net_cfg.get("fourier_sigma", 10.0),
        "use_physics": use_physics,
        "use_flat_prior": use_flat_prior,
        "H_conf": phys_cfg.get("H_conf", 1.0),
        "z_mean": z_mean,
    }
    print(f"  Data preparation completed in {time.time() - t0:.2f}s")

    # 3. Model & SVI Initialization
    print(f"\n[2/4] Initializing SVI with {guide_type} variational guide...")
    svi, guide = create_svi(
        bayesian_epinn_model,
        guide_type=guide_type,
        learning_rate=lr,
    )

    # 4. JIT-compiled SVI Optimization
    print(f"\n[3/4] Running SVI optimization ({steps} steps via JIT)...")
    rng_key, train_key = jax.random.split(rng_key)
    svi_result, losses, elapsed = run_svi_training(
        svi=svi,
        rng_key=train_key,
        num_steps=steps,
        model_kwargs=train_kwargs,
        progress_bar=train_cfg.get("progress_bar", True),
    )
    print(f"\n  Training completed in {elapsed:.2f}s ({elapsed/steps*1000:.1f} ms/step).")
    print(f"  Initial ELBO: {losses[0]:.2f} | Final ELBO: {losses[-1]:.2f}")

    # 5. Posterior Sampling
    print(f"\n[4/4] Drawing {num_samples} posterior predictive samples...")
    t0 = time.time()
    rng_key, sample_key = jax.random.split(rng_key)

    test_kwargs = train_kwargs.copy()
    test_kwargs["x_batch"] = jnp.array(ps_norm[test_idx])
    test_kwargs["y_obs"] = jnp.array(delta_log[test_idx])
    test_kwargs["delta_obs"] = jnp.array(delta_raw[test_idx])
    test_kwargs["graph_data"] = None

    posterior = sample_posterior(
        guide=guide,
        svi_result=svi_result,
        rng_key=sample_key,
        model_kwargs=test_kwargs,
        num_samples=num_samples,
    )
    summary = posterior["summary"]
    samples = posterior["samples"]
    print(f"  Posterior sampling completed in {time.time() - t0:.2f}s.")

    # 6. Display Results
    print("\n" + "=" * 65)
    print("  POSTERIOR PARAMETER ESTIMATES")
    print("=" * 65)
    for pkey in ["Omega_m", "sigma_8", "galaxy_bias", "Omega_m_over_b"]:
        if pkey in summary:
            s = summary[pkey]
            print(f"  {pkey:<15}: {s['mean']:.4f} +/- {s['std']:.4f}  (90% CI: [{s['q05']:.4f}, {s['q95']:.4f}])")
    print("=" * 65)

    # 7. Serialization
    saved_files = save_experiment_results(
        output_dir=out_dir,
        tag=tag,
        summary=summary,
        losses=losses,
        samples=samples,
        config=config,
        elapsed_time=elapsed,
        device=str(jax.devices()[0]),
    )
    print(f"\n[epinn] Artifacts saved:")
    for k, v in saved_files.items():
        print(f"  -> {k}: {v}")


if __name__ == "__main__":
    main()
