"""
data_loader.py - Ingestao de Dados DESI DR1 e Construcao de Grafo
==================================================================

Pipeline completo: Download DESI DR1 -> (RA, DEC, z) -> (x,y,z) comoving
-> kNN Graph -> delta' = ln(1+delta)

Fontes oficiais:
    - LSS Catalogs: https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/
    - Tracers disponiveis: LRG, QSO, ELG_LOPnotqso, BGS_BRIGHT, BGS_ANY

Referencia: DESI Collaboration, Ross et al. (2025). DESI DR1 LSS Catalogs.
"""

import os
import sys
import logging
import urllib.request
from pathlib import Path
from typing import Tuple, Dict, Optional, Literal

import numpy as np
from scipy.spatial import cKDTree
from astropy.table import Table
from astropy.cosmology import Planck18
import astropy.units as u

logger = logging.getLogger(__name__)

# ============================================================================
# CONSTANTES DO DESI DR1
# ============================================================================

DESI_BASE_URL = (
    "https://data.desi.lbl.gov/public/dr1/survey/catalogs/"
    "dr1/LSS/iron/LSScats/v1.5"
)

#: Tracers disponiveis e seus arquivos clustering (dados reais, NAO randoms)
#: Formato: {tracer_key: (filename, tamanho_aprox_MB)}
AVAILABLE_TRACERS: Dict[str, Tuple[str, int]] = {
    "LRG_NGC":  ("LRG_NGC_clustering.dat.fits", 143),
    "LRG_SGC":  ("LRG_SGC_clustering.dat.fits", 64),
    "QSO_NGC":  ("QSO_NGC_clustering.dat.fits", 83),
    "QSO_SGC":  ("QSO_SGC_clustering.dat.fits", 45),
    "ELG_NGC":  ("ELG_LOPnotqso_NGC_clustering.dat.fits", 206),
    "ELG_SGC":  ("ELG_LOPnotqso_SGC_clustering.dat.fits", 69),
    "BGS_NGC":  ("BGS_BRIGHT_NGC_clustering.dat.fits", 340),
    "BGS_SGC":  ("BGS_BRIGHT_SGC_clustering.dat.fits", 123),
}

DEFAULT_TRACER = "LRG_NGC"


# ============================================================================
# 1. DOWNLOAD DO CATALOGO DESI DR1
# ============================================================================

def download_desi_catalog(
    tracer: str = DEFAULT_TRACER,
    data_dir: str = "data",
    force: bool = False,
) -> str:
    """Baixa um catalogo clustering do DESI DR1 (se ainda nao existe localmente).

    Faz download de apenas UM arquivo de tracer por vez para
    eficiencia de memoria, conforme recomendado pela colaboracao DESI.

    Args:
        tracer: Chave do tracer (ex: 'LRG_NGC', 'QSO_SGC').
                Use AVAILABLE_TRACERS.keys() para ver opcoes.
        data_dir: Diretorio local para salvar o arquivo.
        force: Se True, re-baixa mesmo se o arquivo ja existe.

    Returns:
        Caminho absoluto para o arquivo .fits baixado.

    Raises:
        ValueError: Se o tracer nao esta em AVAILABLE_TRACERS.
    """
    if tracer not in AVAILABLE_TRACERS:
        raise ValueError(
            f"Tracer '{tracer}' nao disponivel. "
            f"Opcoes: {list(AVAILABLE_TRACERS.keys())}"
        )

    filename, size_mb = AVAILABLE_TRACERS[tracer]
    local_dir = Path(data_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / filename

    if local_path.exists() and not force:
        logger.info(f"Catalogo ja existe: {local_path}")
        return str(local_path)

    url = f"{DESI_BASE_URL}/{filename}"
    print(f"[DESI DR1] Baixando {tracer}: {filename} (~{size_mb} MB)")
    print(f"  URL: {url}")
    print(f"  Destino: {local_path}")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb_down = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            sys.stdout.write(
                f"\r  Progresso: {pct:.1f}% ({mb_down:.1f}/{mb_total:.1f} MB)"
            )
            sys.stdout.flush()

    urllib.request.urlretrieve(url, str(local_path), reporthook=_progress)
    print(f"\n  Download completo: {local_path}")
    return str(local_path)


# ============================================================================
# 2. LEITURA DO FITS COM CONTROLE DE MEMORIA
# ============================================================================

def load_desi_fits(
    fits_path: str,
    max_rows: Optional[int] = None,
    z_min: float = 0.0,
    z_max: float = 10.0,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Carrega um catalogo DESI DR1 clustering .fits.

    Colunas extraidas do formato DESI LSS:
        - RA: Ascensao Reta (graus)
        - DEC: Declinacao (graus)
        - Z: Redshift espectroscopico
        - WEIGHT: Peso total (WEIGHT_SYS * WEIGHT_COMP * WEIGHT_ZFAIL)

    Args:
        fits_path: Caminho para o arquivo .fits.
        max_rows: Numero maximo de galaxias a carregar.
                  Se None, carrega tudo. Recomendado: 50000 para testes.
        z_min: Redshift minimo (filtragem).
        z_max: Redshift maximo (filtragem).
        seed: Semente para subamostragem reproduzivel.

    Returns:
        Dicionario com arrays: 'ra', 'dec', 'z', 'weight'.
    """
    print(f"[FITS] Lendo: {fits_path}")
    table = Table.read(fits_path, format="fits")
    print(f"  Colunas: {table.colnames}")
    print(f"  Total de linhas: {len(table)}")

    # Extrair colunas essenciais
    ra = np.array(table["RA"], dtype=np.float64)
    dec = np.array(table["DEC"], dtype=np.float64)
    z = np.array(table["Z"], dtype=np.float64)

    # Peso total (produto dos pesos sistematicos)
    if "WEIGHT" in table.colnames:
        weight = np.array(table["WEIGHT"], dtype=np.float64)
    elif "WEIGHT_SYS" in table.colnames:
        weight = np.ones(len(ra), dtype=np.float64)
        for wcol in ["WEIGHT_SYS", "WEIGHT_COMP", "WEIGHT_ZFAIL"]:
            if wcol in table.colnames:
                weight *= np.array(table[wcol], dtype=np.float64)
    else:
        weight = np.ones(len(ra), dtype=np.float64)

    # Filtro de redshift
    mask = (z >= z_min) & (z <= z_max) & np.isfinite(z)
    ra, dec, z, weight = ra[mask], dec[mask], z[mask], weight[mask]
    print(f"  Apos filtro z=[{z_min}, {z_max}]: {len(ra)} galaxias")

    # Subamostragem para controle de memoria
    if max_rows is not None and len(ra) > max_rows:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(ra), size=max_rows, replace=False)
        idx.sort()
        ra, dec, z, weight = ra[idx], dec[idx], z[idx], weight[idx]
        print(f"  Subamostra (max_rows={max_rows}): {len(ra)} galaxias")

    return {"ra": ra, "dec": dec, "z": z, "weight": weight}


# ============================================================================
# 3. CONVERSAO COSMOLOGICA: (RA, DEC, z) -> (x, y, z) COMOVEL
# ============================================================================

def radec_to_comoving(
    ra: np.ndarray,
    dec: np.ndarray,
    z: np.ndarray,
    cosmology=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converte coordenadas esfericas observadas em cartesianas comoveis.

    A distancia comovel d_C(z) e calculada via:
        d_C(z) = c * integral_0^z dz' / H(z')

    Projecao cartesiana:
        x = d_C * cos(dec) * cos(ra)
        y = d_C * cos(dec) * sin(ra)
        z_cart = d_C * sin(dec)

    Unidades: Mpc/h (onde h = H0 / 100 km/s/Mpc).

    Args:
        ra: Ascensao Reta em graus, shape (N,).
        dec: Declinacao em graus, shape (N,).
        z: Redshift espectroscopico, shape (N,).
        cosmology: Instancia astropy.cosmology (default: Planck18).

    Returns:
        Tupla (x, y, z_cart) em Mpc/h, cada um shape (N,).
    """
    if cosmology is None:
        cosmology = Planck18

    print(f"[COSMO] Calculando distancias comoveis para {len(z)} galaxias...")
    d_comoving = cosmology.comoving_distance(z).to(u.Mpc).value

    ra_rad = np.radians(ra)
    dec_rad = np.radians(dec)

    h = cosmology.h
    x = d_comoving * np.cos(dec_rad) * np.cos(ra_rad) * h
    y = d_comoving * np.cos(dec_rad) * np.sin(ra_rad) * h
    z_cart = d_comoving * np.sin(dec_rad) * h

    print(f"  Distancia comovel: [{d_comoving.min():.1f}, {d_comoving.max():.1f}] Mpc")
    print(f"  Box: x=[{x.min():.0f}, {x.max():.0f}], "
          f"y=[{y.min():.0f}, {y.max():.0f}], "
          f"z=[{z_cart.min():.0f}, {z_cart.max():.0f}] Mpc/h")

    return x, y, z_cart


# ============================================================================
# 4. CONSTRUCAO DO GRAFO kNN
# ============================================================================

def build_knn_graph(
    positions: np.ndarray,
    k: int = 16,
    node_features: Optional[np.ndarray] = None,
) -> Dict:
    """Constroi um grafo k-Nearest Neighbors a partir de posicoes de galaxias.

    Cada galaxia e um no. Arestas conectam cada galaxia aos k vizinhos
    mais proximos no espaco comovel. Isso cria uma representacao mesh-free
    que se adapta naturalmente a densidade local.

    Complexidade: O(N log N) via cKDTree.

    Args:
        positions: Posicoes das galaxias, shape (N, 3) em Mpc/h.
        k: Numero de vizinhos mais proximos por no.
        node_features: Features opcionais dos nos, shape (N, d).

    Returns:
        Dicionario com arrays do grafo prontos para JAX.
    """
    N = positions.shape[0]
    print(f"[GRAPH] Construindo grafo kNN: {N} nos, k={k}...")

    tree = cKDTree(positions)
    distances, indices = tree.query(positions, k=k + 1)

    # Remove self-loops (primeiro vizinho = ele mesmo)
    neighbor_distances = distances[:, 1:]
    neighbor_indices = indices[:, 1:]

    senders = np.repeat(np.arange(N), k).astype(np.int32)
    receivers = neighbor_indices.flatten().astype(np.int32)
    edge_vectors = (positions[receivers] - positions[senders]).astype(np.float32)
    edge_distances = neighbor_distances.flatten().astype(np.float32)

    print(f"  Arestas: {len(senders)}")
    print(f"  Distancia media: {edge_distances.mean():.2f} Mpc/h")
    print(f"  Distancia mediana: {np.median(edge_distances):.2f} Mpc/h")

    return {
        "senders": senders,
        "receivers": receivers,
        "edge_features": edge_vectors,
        "edge_distances": edge_distances,
        "node_features": node_features,
        "n_node": N,
        "n_edge": N * k,
    }


# ============================================================================
# 5. ESTIMACAO DE DENSIDADE E TRANSFORMACAO LOG-NORMAL
# ============================================================================

def compute_log_density(
    positions: np.ndarray,
    k: int = 16,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estima densidade local e aplica a transformacao log-normal.

    Estimador kNN de densidade:
        rho_hat(x_i) ~ k / V_k(x_i)
    onde V_k e o volume da esfera contendo os k vizinhos mais proximos.

    Contraste de densidade:
        delta = rho_hat / rho_mean - 1

    Transformacao log-normal estabilizadora (Coles & Jones, 1991):
        delta' = ln(1 + delta)

    Motivacao: o campo de densidade cosmologico e bem aproximado por
    uma distribuicao log-normal em escalas mildly nonlinear (5-50 Mpc/h).
    A transformacao comprime a faixa dinamica de ~5 ordens de magnitude
    (voids a halos), estabilizando o treinamento da rede neural.

    Args:
        positions: Posicoes, shape (N, 3) em Mpc/h.
        k: Numero de vizinhos para estimacao.
        eps: Constante para evitar log(0).

    Returns:
        (delta, delta_prime): contraste bruto e transformado, cada (N,).
    """
    print(f"[DENSITY] Estimando densidade local (k={k})...")
    tree = cKDTree(positions)
    distances, _ = tree.query(positions, k=k + 1)

    r_k = distances[:, -1]
    volume_k = (4.0 / 3.0) * np.pi * r_k**3
    rho_hat = k / (volume_k + eps)

    rho_mean = np.mean(rho_hat)
    delta = rho_hat / rho_mean - 1.0

    delta_clipped = np.maximum(delta, -1.0 + eps)
    delta_prime = np.log1p(delta_clipped)

    print(f"  delta: [{delta.min():.2f}, {delta.max():.2f}], "
          f"mean={delta.mean():.4f}")
    print(f"  delta': [{delta_prime.min():.2f}, {delta_prime.max():.2f}], "
          f"mean={delta_prime.mean():.4f}, std={delta_prime.std():.4f}")

    return delta.astype(np.float32), delta_prime.astype(np.float32)


# ============================================================================
# 6. GERADOR DE CATALOGO SINTETICO (PARA TESTES SEM DOWNLOAD)
# ============================================================================

def generate_synthetic_catalog(
    n_galaxies: int = 10000,
    box_size: float = 500.0,
    seed: int = 42,
    n_halos: int = 50,
    halo_mass_range: Tuple[int, int] = (100, 500),
) -> Dict[str, np.ndarray]:
    """Gera um catalogo mock log-normal sintetico para testes rapidos.

    Args:
        n_galaxies: Numero total de galaxias.
        box_size: Lado da caixa de simulacao em Mpc/h.
        seed: Semente para reprodutibilidade.
        n_halos: Numero de centros de clusters Gaussianos.
        halo_mass_range: Range de galaxias por halo.

    Returns:
        Dicionario com 'positions', 'velocities', 'tau',
        'delta', 'delta_prime', 'phase_space'.
    """
    rng = np.random.RandomState(seed)

    n_bg = n_galaxies // 2
    positions_bg = rng.uniform(0, box_size, size=(n_bg, 3))

    n_cl = n_galaxies - n_bg
    centers = rng.uniform(0.1 * box_size, 0.9 * box_size, size=(n_halos, 3))
    sizes = rng.randint(halo_mass_range[0], halo_mass_range[1], size=n_halos)
    sizes = (sizes / sizes.sum() * n_cl).astype(int)
    sizes[-1] = n_cl - sizes[:-1].sum()

    parts = []
    for c, s in zip(centers, sizes):
        if s > 0:
            spread = rng.uniform(2.0, 15.0)
            parts.append(rng.normal(loc=c, scale=spread, size=(s, 3)))

    positions = np.vstack([positions_bg] + parts) % box_size
    velocities = rng.normal(0, 300.0, size=(len(positions), 3))
    tau = rng.uniform(0.5, 1.0, size=len(positions))
    delta, delta_prime = compute_log_density(positions)

    phase_space = np.column_stack([positions, velocities, tau])

    return {
        "positions": positions.astype(np.float32),
        "velocities": velocities.astype(np.float32),
        "tau": tau.astype(np.float32),
        "delta": delta,
        "delta_prime": delta_prime,
        "phase_space": phase_space.astype(np.float32),
    }


# ============================================================================
# 7. PIPELINE COMPLETO: DESI DR1 -> GRAFO PRONTO PARA JAX
# ============================================================================

def prepare_desi_data(
    tracer: str = DEFAULT_TRACER,
    data_dir: str = "data",
    k_neighbors: int = 16,
    max_rows: Optional[int] = 50000,
    z_min: float = 0.0,
    z_max: float = 4.0,
    cosmology=None,
) -> Dict:
    """Pipeline completo: download DESI DR1 -> grafo pronto para a rede.

    Etapas:
        1. Download do catalogo clustering .fits (se nao existe)
        2. Leitura com controle de memoria (max_rows)
        3. (RA, DEC, z) -> (x, y, z) cartesiano comovel via Planck18
        4. Construcao do grafo kNN
        5. Estimacao de densidade e transformacao ln(1+delta)
        6. Montagem do vetor de espaco de fase (x,y,z,vx,vy,vz,tau)

    Args:
        tracer: Tipo de tracer DESI ('LRG_NGC', 'QSO_SGC', etc).
        data_dir: Diretorio local para cache dos FITS.
        k_neighbors: Numero de vizinhos para grafo e densidade.
        max_rows: Maximo de galaxias (None = todas). 50k recomendado p/ teste.
        z_min: Redshift minimo.
        z_max: Redshift maximo.
        cosmology: Instancia astropy cosmology (default: Planck18).

    Returns:
        Dicionario com todas as estruturas prontas para o Modulo 2 (JAX).
    """
    print("=" * 60)
    print("  DESI DR1 Data Pipeline")
    print(f"  Tracer: {tracer}")
    print("=" * 60)

    # 1. Download
    fits_path = download_desi_catalog(tracer, data_dir)

    # 2. Leitura
    catalog = load_desi_fits(fits_path, max_rows=max_rows,
                             z_min=z_min, z_max=z_max)

    # 3. Conversao cosmologica
    if cosmology is None:
        cosmology = Planck18
    x, y, z_cart = radec_to_comoving(
        catalog["ra"], catalog["dec"], catalog["z"], cosmology
    )
    positions = np.column_stack([x, y, z_cart]).astype(np.float32)

    # 4. Densidade + log-normal
    delta, delta_prime = compute_log_density(positions, k=k_neighbors)

    # 5. Grafo kNN
    graph = build_knn_graph(positions, k=k_neighbors)

    # 6. Velocidades peculiares (nao disponiveis no clustering catalog;
    #    inicializamos a zero — serao inferidas pela rede via Vlasov)
    n = len(positions)
    velocities = np.zeros((n, 3), dtype=np.float32)

    # Tempo conforme tau: derivado do redshift via a(z) = 1/(1+z)
    # tau ~ integral de dt/a, aqui normalizamos para [0, 1]
    z_arr = catalog["z"]
    scale_factor = 1.0 / (1.0 + z_arr)
    tau = (scale_factor - scale_factor.min()) / (
        scale_factor.max() - scale_factor.min() + 1e-8
    )
    tau = tau.astype(np.float32)

    # Vetor de espaco de fase: (x, y, z, vx, vy, vz, tau)
    phase_space = np.column_stack([
        positions, velocities, tau[:, None]
    ]).astype(np.float32)

    # Scale factor medio (para o residuo de Vlasov)
    a_mean = float(scale_factor.mean())

    print(f"\n[PRONTO] Dados preparados:")
    print(f"  Galaxias: {n}")
    print(f"  Phase-space shape: {phase_space.shape}")
    print(f"  Scale factor medio: a = {a_mean:.4f}")
    print(f"  Grafo: {graph['n_edge']} arestas")
    print("=" * 60)

    return {
        "catalog": catalog,
        "positions": positions,
        "velocities": velocities,
        "redshift": z_arr,
        "scale_factor": scale_factor,
        "scale_factor_mean": a_mean,
        "tau": tau,
        "delta": delta,
        "delta_prime": delta_prime,
        "phase_space": phase_space,
        "graph": graph,
        "tracer": tracer,
        "cosmology": cosmology,
    }


# ============================================================================
# CLI: Execucao direta para teste
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DESI DR1 Data Loader")
    parser.add_argument(
        "--tracer", type=str, default="LRG_NGC",
        choices=list(AVAILABLE_TRACERS.keys()),
        help="Tipo de tracer DESI"
    )
    parser.add_argument(
        "--max-rows", type=int, default=50000,
        help="Maximo de galaxias (None=todas)"
    )
    parser.add_argument(
        "--k", type=int, default=16,
        help="Vizinhos kNN"
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Usar catalogo sintetico (sem download)"
    )
    parser.add_argument(
        "--data-dir", type=str, default="data",
        help="Diretorio para cache dos FITS"
    )
    args = parser.parse_args()

    if args.synthetic:
        print("Gerando catalogo sintetico...")
        data = generate_synthetic_catalog(n_galaxies=args.max_rows or 5000)
        print(f"Phase-space: {data['phase_space'].shape}")
        print(f"delta' stats: mean={data['delta_prime'].mean():.3f}, "
              f"std={data['delta_prime'].std():.3f}")
    else:
        data = prepare_desi_data(
            tracer=args.tracer,
            data_dir=args.data_dir,
            max_rows=args.max_rows,
            k_neighbors=args.k,
        )
