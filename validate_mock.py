"""
validate_mock.py - Validação Bayesiana em Catálogos Sintéticos (Coverage Test)

Este script gera N realizações sintéticas com valores conhecidos de (Omega_m, sigma_8)
e executa o pipeline SVI para verificar se a distribuição posterior recupera os
parâmetros verdadeiros dentro do intervalo de credibilidade (90% CI).
"""

import argparse
import time
import json
import jax
import jax.numpy as jnp
import numpy as np

from data_loader import generate_synthetic_catalog
from model_physics import create_model
from svi_inference import (
    bayesian_epinn_model,
    create_svi,
    train_svi,
    get_posterior_samples,
    summarize_posterior,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Validação Bayesiana (Mock Coverage Test)")
    parser.add_argument("--n-realizations", type=int, default=5, help="Número de realizações mock")
    parser.add_argument("--n-galaxies", type=int, default=2000, help="Galáxias por catálogo sintético")
    parser.add_argument("--steps", type=int, default=1000, help="Passos de otimização SVI por realização")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taxa de aprendizado Adam")
    parser.add_argument("--omega-m-true", type=float, default=0.315, help="Ωm real para validação")
    parser.add_argument("--sigma8-true", type=float, default=0.811, help="σ8 real para validação")
    parser.add_argument("--galaxy-bias", type=float, default=2.0, help="Viés de galáxia b real")
    parser.add_argument("--num-posterior-samples", type=int, default=200, help="Amostras da posterior")
    return parser.parse_args()


def run_single_realization(seed: int, args):
    rng_key = jax.random.PRNGKey(seed)
    
    # 1. Gerar catálogo sintético calibrado com ground truth
    data = generate_synthetic_catalog(
        n_galaxies=args.n_galaxies,
        seed=seed,
        omega_m_true=args.omega_m_true,
        sigma8_true=args.sigma8_true,
        galaxy_bias=args.galaxy_bias,
    )

    x_full = jnp.array(data["phase_space"])
    y_full = jnp.array(data["delta_prime"])
    delta_full = jnp.array(data["delta"])

    graph_raw = data["graph"]
    graph_data = {
        "senders": jnp.array(graph_raw["senders"]),
        "receivers": jnp.array(graph_raw["receivers"]),
        "edge_dist_sq": jnp.array(graph_raw["edge_dist_sq"]),
        "k": graph_raw["k"],
    }

    # 2. Inicializar modelo
    rng_key, init_key = jax.random.split(rng_key)
    model, params = create_model(init_key, hidden_dims=(128, 128), num_fourier=64)

    # 3. Treinar SVI
    svi, guide = create_svi(bayesian_epinn_model, learning_rate=args.lr)

    rng_key, train_key = jax.random.split(rng_key)
    svi_state, losses = train_svi(
        svi=svi,
        rng_key=train_key,
        num_steps=args.steps,
        x_batch=x_full,
        y_obs=y_full,
        delta_obs=delta_full,
        graph_data=graph_data,
        log_every=args.steps,
    )

    # 4. Amostrar posterior
    rng_key, pred_key = jax.random.split(rng_key)
    n_test = min(x_full.shape[0], 400)
    samples = get_posterior_samples(
        svi=svi,
        svi_state=svi_state,
        model_fn=bayesian_epinn_model,
        guide=guide,
        rng_key=pred_key,
        x_test=x_full[:n_test],
        delta_test=delta_full[:n_test],
        graph_data=None,
        num_samples=args.num_posterior_samples,
    )

    summary = summarize_posterior(samples)

    # Verificação de cobertura (se a verdade está no 90% CI [q05, q95])
    om_cov = False
    if "Omega_m" in summary:
        om = summary["Omega_m"]
        om_cov = (om["q05"] <= args.omega_m_true <= om["q95"])

    s8_cov = False
    if "sigma_8" in summary:
        s8 = summary["sigma_8"]
        s8_cov = (s8["q05"] <= args.sigma8_true <= s8["q95"])

    return {
        "seed": seed,
        "summary": summary,
        "omega_m_covered": om_cov,
        "sigma8_covered": s8_cov,
        "final_loss": float(losses[-1]),
    }


def main():
    args = parse_args()
    print("=" * 60)
    print("  Validacao em Mocks (Coverage Test - Ground Truth)")
    print(f"  Ground Truth: Omega_m = {args.omega_m_true}, sigma_8 = {args.sigma8_true}, b = {args.galaxy_bias}")
    print(f"  Realizacoes: {args.n_realizations}, Galaxias: {args.n_galaxies}, Steps: {args.steps}")
    print("=" * 60)

    results = []
    om_covered_count = 0
    s8_covered_count = 0

    t0 = time.time()
    for i in range(args.n_realizations):
        seed = 100 + i * 7
        print(f"\n--- Realizacao {i+1}/{args.n_realizations} (Seed {seed}) ---")
        res = run_single_realization(seed, args)
        results.append(res)

        if res["omega_m_covered"]:
            om_covered_count += 1
        if res["sigma8_covered"]:
            s8_covered_count += 1

        om = res["summary"].get("Omega_m", {})
        s8 = res["summary"].get("sigma_8", {})
        print(f"  Omega_m: {om.get('mean', 0):.4f} +/- {om.get('std', 0):.4f} (90% CI: [{om.get('q05', 0):.4f}, {om.get('q95', 0):.4f}]) -> Coberto: {res['omega_m_covered']}")
        print(f"  sigma_8: {s8.get('mean', 0):.4f} +/- {s8.get('std', 0):.4f} (90% CI: [{s8.get('q05', 0):.4f}, {s8.get('q95', 0):.4f}]) -> Coberto: {res['sigma8_covered']}")

    total_time = time.time() - t0
    om_coverage_pct = (om_covered_count / args.n_realizations) * 100
    s8_coverage_pct = (s8_covered_count / args.n_realizations) * 100

    print("\n" + "=" * 60)
    print("  RESUMO DE VALIDACAO (COVERAGE TEST)")
    print("=" * 60)
    print(f"  Tempo Total: {total_time:.1f}s")
    print(f"  Cobertura Omega_m (90% CI Esperado): {om_coverage_pct:.1f}% ({om_covered_count}/{args.n_realizations})")
    print(f"  Cobertura sigma_8 (90% CI Esperado): {s8_coverage_pct:.1f}% ({s8_covered_count}/{args.n_realizations})")
    print("=" * 60)


    output = {
        "omega_m_true": args.omega_m_true,
        "sigma8_true": args.sigma8_true,
        "galaxy_bias": args.galaxy_bias,
        "n_realizations": args.n_realizations,
        "omega_m_coverage_pct": om_coverage_pct,
        "sigma8_coverage_pct": s8_coverage_pct,
        "realizations": results,
    }

    with open("mock_validation_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Resultados salvos em mock_validation_results.json")


if __name__ == "__main__":
    main()
