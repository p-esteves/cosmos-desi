"""
main.py - Pipeline Principal de Execução (Graph E-PINN)

Fluxo principal:
1. Carregamento dos catálogos (DESI ou sintéticos).
2. Construção da representação em espaço de fase.
3. Inicialização e treinamento SVI.
4. Extração da distribuição posterior dos parâmetros cosmológicos.
"""

import argparse
import time
import json
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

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
        "--hidden-dims", type=int, nargs="+", default=[128, 128],
        help="Hidden layer dimensions for PhaseSpaceNet"
    )
    parser.add_argument(
        "--num-fourier", type=int, default=128,
        help="Number of Fourier features"
    )
    parser.add_argument(
        "--steps", type=int, default=1000,
        help="Number of SVI training steps"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate for Adam optimizer"
    )
    parser.add_argument(
        "--guide", type=str, default="automvn",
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
    parser.add_argument(
        "--flat-prior", action="store_true",
        help="Use flat (uniform) priors instead of informative priors (ablation)"
    )
    parser.add_argument(
        "--no-physics", action="store_true",
        help="Disable Poisson physics constraint (ablation study)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rng_key = jax.random.PRNGKey(args.seed)

    print("\n[Inicializando Pipeline SVI - Graph E-PINN]")
    print(f"  Device: {jax.devices()[0]}")
    print(f"  JAX version: {jax.__version__}")
    print()

    # 1. Carregamento de Dados
    print("[1/4] Loading data...")
    t0 = time.time()

    if args.synthetic:
        print(f"  -> Generating synthetic catalog: {args.n_galaxies} galaxies")
        data = generate_synthetic_catalog(
            n_galaxies=args.n_galaxies,
            seed=args.seed,
        )
    else:
        max_rows = args.max_rows if args.max_rows > 0 else None
        data = prepare_desi_data(
            tracer=args.tracer,
            data_dir=args.data_dir,
            k_neighbors=args.k_neighbors,
            max_rows=max_rows,
        )

    x_full = jnp.array(data["phase_space"])
    y_full = jnp.array(data["delta_prime"])
    delta_full = jnp.array(data["delta"])

    # Dados do Grafo kNN para o Laplaciano discreto
    graph_raw = data["graph"]
    graph_data_full = {
        "senders": jnp.array(graph_raw["senders"]),
        "receivers": jnp.array(graph_raw["receivers"]),
        "edge_dist_sq": jnp.array(graph_raw["edge_dist_sq"]),
        "k": graph_raw["k"],
    }

    N_total = x_full.shape[0]

    # Split Treino/Teste (80% / 20%)
    n_train = int(0.8 * N_total)
    perm = np.random.RandomState(args.seed).permutation(N_total)
    train_idx, test_idx = perm[:n_train], perm[n_train:]

    x_batch = x_full[train_idx]
    y_obs = y_full[train_idx]
    delta_obs = delta_full[train_idx]

    # Reconstrução parcial do grafo para treino (nós de treino)
    # Para consistência de índices no subgrafo de treino:
    idx_map = {int(orig): i for i, orig in enumerate(train_idx)}
    senders_raw = np.array(graph_raw["senders"])
    receivers_raw = np.array(graph_raw["receivers"])
    edge_dist_sq_raw = np.array(graph_raw["edge_dist_sq"])

    mask_edges = np.isin(senders_raw, train_idx) & np.isin(receivers_raw, train_idx)
    senders_train = np.array([idx_map[s] for s in senders_raw[mask_edges]], dtype=np.int32)
    receivers_train = np.array([idx_map[r] for r in receivers_raw[mask_edges]], dtype=np.int32)
    edge_dist_sq_train = edge_dist_sq_raw[mask_edges]

    graph_data_train = {
        "senders": jnp.array(senders_train),
        "receivers": jnp.array(receivers_train),
        "edge_dist_sq": jnp.array(edge_dist_sq_train),
        "k": graph_raw["k"],
    }

    print(f"  -> Total galaxies: {N_total} (Train: {n_train}, Test: {N_total - n_train})")
    print(f"  -> Input 4D shape: {x_batch.shape}")
    print(f"  -> delta range: [{float(delta_obs.min()):.3f}, {float(delta_obs.max()):.3f}]")
    print(f"  -> delta std: {float(jnp.std(delta_obs)):.4f}")
    print(f"  -> Time: {time.time() - t0:.2f}s")

    # 2. Inicialização da Rede e Parâmetros
    print("\n[2/4] Initializing CosmologyNet (4D)...")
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

    # 3. Otimização SVI (Evidência Bayesiana com Laplaciano de Grafo)
    print(f"\n[3/4] Running SVI training ({args.steps} steps)...")
    print("  -> Omega_m prior: N(0.315, 0.05^2) truncated to [0.05, 0.60]")
    print("  -> sigma_8 prior: N(0.811, 0.10^2) truncated to [0.30, 1.40]")
    print("  -> Galaxy bias prior: N(2.0, 0.30^2) truncated to [1.0, 4.0]")
    print("  -> Physics: Discrete Graph Laplacian Poisson constraint (Laplacian(Phi) = 3/2 Omega_m H^2 delta)")

    t0 = time.time()

    model_fn = partial(
        bayesian_epinn_model,
        hidden_dims=hidden_dims,
        num_fourier=args.num_fourier,
        use_flat_prior=args.flat_prior,
        use_physics=(not args.no_physics),
    )

    svi, guide = create_svi(
        model_fn,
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
        graph_data=graph_data_train,
        log_every=args.log_every,
    )

    train_time = time.time() - t0
    print(f"  -> Training time: {train_time:.2f}s")

    # 4. Amostragem da Distribuição Posterior nos dados de TESTE
    print(f"\n[4/4] Drawing {args.num_posterior_samples} posterior samples on TEST set...")
    t0 = time.time()

    x_test = x_full[test_idx[:500]]
    delta_test = delta_full[test_idx[:500]]

    rng_key, pred_key = jax.random.split(rng_key)
    samples = get_posterior_samples(
        svi=svi,
        svi_state=svi_state,
        model_fn=model_fn,
        guide=guide,
        rng_key=pred_key,
        x_test=x_test,
        delta_test=delta_test,
        graph_data=None,
        num_samples=args.num_posterior_samples,
    )

    summary = summarize_posterior(samples)
    print(f"  -> Time: {time.time() - t0:.2f}s")

    # Compilação de Resultados
    print("\n[Parâmetros Cosmológicos Inferidos (Distribuição Posterior)]")

    if "Omega_m" in summary:
        om = summary["Omega_m"]
        print(f"  Omega_m = {om['mean']:.4f} +/- {om['std']:.4f}  (Planck: 0.315)")
        print(f"       90% CI: [{om['q05']:.4f}, {om['q95']:.4f}]")

    if "sigma_8" in summary:
        s8 = summary["sigma_8"]
        print(f"  sigma_8 = {s8['mean']:.4f} +/- {s8['std']:.4f}  (Planck: 0.811)")
        print(f"       90% CI: [{s8['q05']:.4f}, {s8['q95']:.4f}]")

    if "galaxy_bias" in summary:
        gb = summary["galaxy_bias"]
        print(f"  galaxy_bias (b) = {gb['mean']:.4f} +/- {gb['std']:.4f}  (Fiducial LRG: ~2.0)")
        print(f"       90% CI: [{gb['q05']:.4f}, {gb['q95']:.4f}]")

    print("=" * 60)

    # Exportação de Dados
    tracer_name = "synthetic" if args.synthetic else args.tracer
    if args.no_physics:
        tracer_name += "_no_physics"
    elif args.flat_prior:
        tracer_name += "_flat_prior"
    results = {
        "tracer": tracer_name,
        "n_train": n_train,
        "n_test": len(test_idx),
        "steps": args.steps,
        "time_s": round(train_time, 1),
        "device": str(jax.devices()[0]),
    }
    if "Omega_m" in summary:
        results["Omega_m"] = summary["Omega_m"]
    if "sigma_8" in summary:
        results["sigma_8"] = summary["sigma_8"]
    if "galaxy_bias" in summary:
        results["galaxy_bias"] = summary["galaxy_bias"]

    results_file = f"results_{tracer_name}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    # Save raw posterior samples for corner plot and correlation analysis
    samples_file = f"samples_{tracer_name}.npz"
    np.savez_compressed(
        samples_file,
        Omega_m=np.array(samples["Omega_m"]) if "Omega_m" in samples else np.array([]),
        sigma_8=np.array(samples["sigma_8"]) if "sigma_8" in samples else np.array([]),
        galaxy_bias=np.array(samples["galaxy_bias"]) if "galaxy_bias" in samples else np.array([]),
        aleatoric_var=np.array(samples["aleatoric_var"]) if "aleatoric_var" in samples else np.array([]),
        epistemic_var=np.array(samples["epistemic_var"]) if "epistemic_var" in samples else np.array([]),
    )
    print(f"Posterior samples saved to {samples_file}")

    # Save losses for ELBO plot
    losses_file = f"losses_{tracer_name}.json"
    with open(losses_file, "w") as f:
        json.dump(losses, f)
    print(f"Losses saved to {losses_file}")

    return svi_state, losses, samples, summary


if __name__ == "__main__":
    main()

