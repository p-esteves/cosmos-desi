"""
main.py — Orchestrator for Graph E-PINN Cosmological Emulator
===============================================================

End-to-end pipeline:
    1. Load/generate galaxy catalog
    2. Build phase-space graph
    3. Initialize PhaseSpaceNet
    4. Run Bayesian SVI training (physics as prior, Ωm/σ₈ as latent)
    5. Extract posterior cosmological parameters
    6. Report uncertainties (aleatoric + epistemic)

Usage:
    # Synthetic test run (no download required):
    python main.py --synthetic --n-galaxies 2000 --steps 1000

    # Real DESI DR1 data (auto-download LRG NGC, 50k galaxias):
    python main.py --tracer LRG_NGC --max-rows 50000 --steps 2000

    # Full DESI LRG catalog:
    python main.py --tracer LRG_NGC --max-rows 0 --steps 5000
"""

import argparse
import time
import json
import jax
import jax.numpy as jnp
import numpy as np

from data_loader import (
    generate_synthetic_catalog,
    prepare_desi_data,
    AVAILABLE_TRACERS,
)
from model_physics import create_model
from svi_inference import (
    bayesian_epinn_model,
    create_svi,
    train_svi,
    get_posterior_samples,
    summarize_posterior,
)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Graph E-PINN Cosmological Emulator"
    )
    parser.add_argument(
        "--tracer", type=str, default="LRG_NGC",
        choices=list(AVAILABLE_TRACERS.keys()),
        help="DESI DR1 tracer type (auto-downloads)"
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use synthetic mock catalog (no download)"
    )
    parser.add_argument(
        "--max-rows", type=int, default=50000,
        help="Max galaxies to load (0=all). 50k recommended for testing."
    )
    parser.add_argument(
        "--data-dir", type=str, default="data",
        help="Directory to cache downloaded FITS files"
    )
    parser.add_argument(
        "--n-galaxies", type=int, default=2000,
        help="Number of galaxies in synthetic catalog"
    )
    parser.add_argument(
        "--k-neighbors", type=int, default=16,
        help="Number of kNN neighbors for graph"
    )
    parser.add_argument(
        "--hidden-dims", type=int, nargs="+", default=[256, 256, 256, 256],
        help="Hidden layer dimensions for PhaseSpaceNet"
    )
    parser.add_argument(
        "--num-fourier", type=int, default=128,
        help="Number of Fourier features"
    )
    parser.add_argument(
        "--steps", type=int, default=2000,
        help="Number of SVI training steps"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate for Adam optimizer"
    )
    parser.add_argument(
        "--guide", type=str, default="autonormal",
        choices=["autonormal", "automvn"],
        help="Variational guide type"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--num-posterior-samples", type=int, default=200,
        help="Number of posterior predictive samples"
    )
    parser.add_argument(
        "--log-every", type=int, default=100,
        help="Log training loss every N steps"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rng_key = jax.random.PRNGKey(args.seed)

    print("=" * 60)
    print("  Graph E-PINN Cosmological Emulator (v2)")
    print("  Evidential Physics-Informed Neural Network")
    print("  Ωm and σ₈ as direct latent variables")
    print("=" * 60)
    print(f"  Device: {jax.devices()[0]}")
    print(f"  JAX version: {jax.__version__}")
    print()

    # ------------------------------------------------------------------
    # STEP 1: DATA LOADING
    # ------------------------------------------------------------------
    print("[1/4] Loading data...")
    t0 = time.time()

    if args.synthetic:
        print(f"  -> Generating synthetic catalog: {args.n_galaxies} galaxies")
        data = generate_synthetic_catalog(
            n_galaxies=args.n_galaxies,
            seed=args.seed,
        )
        x_batch = jnp.array(data["phase_space"])
        y_obs = jnp.array(data["delta_prime"])
        delta_obs = jnp.array(data["delta"])
    else:
        max_rows = args.max_rows if args.max_rows > 0 else None
        data = prepare_desi_data(
            tracer=args.tracer,
            data_dir=args.data_dir,
            k_neighbors=args.k_neighbors,
            max_rows=max_rows,
        )
        x_batch = jnp.array(data["phase_space"])
        y_obs = jnp.array(data["delta_prime"])
        delta_obs = jnp.array(data["delta"])

    N = x_batch.shape[0]
    print(f"  -> Data shape: {x_batch.shape}")
    print(f"  -> delta range: [{float(delta_obs.min()):.3f}, {float(delta_obs.max()):.3f}]")
    print(f"  -> delta std: {float(jnp.std(delta_obs)):.4f}")
    print(f"  -> Time: {time.time() - t0:.2f}s")

    # ------------------------------------------------------------------
    # STEP 2: MODEL INITIALIZATION
    # ------------------------------------------------------------------
    print("\n[2/4] Initializing PhaseSpaceNet...")
    t0 = time.time()

    rng_key, init_key = jax.random.split(rng_key)
    hidden_dims = tuple(args.hidden_dims)

    model, params = create_model(
        init_key,
        hidden_dims=hidden_dims,
        num_fourier=args.num_fourier,
    )

    n_params = sum(p.size for p in jax.tree.leaves(params))
    print(f"  -> Network parameters: {n_params:,}")
    print(f"  -> Hidden dims: {hidden_dims}")
    print(f"  -> Fourier features: {args.num_fourier}")
    print(f"  -> Time: {time.time() - t0:.2f}s")

    # ------------------------------------------------------------------
    # STEP 3: SVI TRAINING (Ωm, σ₈ as latent variables)
    # ------------------------------------------------------------------
    print(f"\n[3/4] Running SVI training ({args.steps} steps)...")
    print("  -> Ωm prior: N(0.315, 0.05²) truncated to [0.05, 0.60]")
    print("  -> σ₈ prior: N(0.811, 0.10²) truncated to [0.30, 1.40]")
    print("  -> Physics: Poisson equation connects Ωm to Φ")
    t0 = time.time()

    svi, guide = create_svi(
        bayesian_epinn_model,
        guide_type=args.guide,
        learning_rate=args.lr,
    )

    rng_key, train_key = jax.random.split(rng_key)
    svi_state, losses = train_svi(
        svi=svi,
        rng_key=train_key,
        num_steps=args.steps,
        x_batch=x_batch,
        y_obs=y_obs,
        delta_obs=delta_obs,
        log_every=args.log_every,
    )

    train_time = time.time() - t0
    print(f"  -> Training time: {train_time:.2f}s")

    # ------------------------------------------------------------------
    # STEP 4: POSTERIOR ANALYSIS
    # ------------------------------------------------------------------
    print(f"\n[4/4] Drawing {args.num_posterior_samples} posterior samples...")
    t0 = time.time()

    rng_key, pred_key = jax.random.split(rng_key)
    # Use a subset of data for posterior predictions (save memory)
    n_test = min(N, 500)
    samples = get_posterior_samples(
        svi=svi,
        svi_state=svi_state,
        model_fn=bayesian_epinn_model,
        guide=guide,
        rng_key=pred_key,
        x_test=x_batch[:n_test],
        delta_test=delta_obs[:n_test],
        num_samples=args.num_posterior_samples,
    )

    summary = summarize_posterior(samples)
    print(f"  -> Time: {time.time() - t0:.2f}s")

    # ------------------------------------------------------------------
    # RESULTS
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  POSTERIOR COSMOLOGICAL PARAMETERS")
    print("=" * 60)

    if "Omega_m" in summary:
        om = summary["Omega_m"]
        print(f"  Omega_m = {om['mean']:.4f} +/- {om['std']:.4f}  (Planck: 0.315)")
        print(f"       90% CI: [{om['q05']:.4f}, {om['q95']:.4f}]")

    if "sigma_8" in summary:
        s8 = summary["sigma_8"]
        print(f"  sigma_8 = {s8['mean']:.4f} +/- {s8['std']:.4f}  (Planck: 0.811)")
        print(f"       90% CI: [{s8['q05']:.4f}, {s8['q95']:.4f}]")

    print("=" * 60)

    # ------------------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------------------
    tracer_name = "synthetic" if args.synthetic else args.tracer
    results = {
        "tracer": tracer_name,
        "n": N,
        "steps": args.steps,
        "time_s": round(train_time, 1),
        "device": str(jax.devices()[0]),
    }
    if "Omega_m" in summary:
        results["Omega_m"] = summary["Omega_m"]
    if "sigma_8" in summary:
        results["sigma_8"] = summary["sigma_8"]

    results_file = f"results_{tracer_name}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    return svi_state, losses, samples, summary


if __name__ == "__main__":
    main()
