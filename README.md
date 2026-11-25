# A Mesh-Free Point-Process Likelihood for Linear Field-Level Redshift-Space Distortion Inference (`lgcp_rsd`)

Mesh-free Bayesian field-level inference of redshift-space distortions (RSD) from unbinned 3D galaxy catalogs, using an exact radial Kaiser operator, spatial point-process sufficient statistics via Campbell's theorem, and analytical Rao--Blackwellized marginalization on a $\mu^2$-stratified Slepian basis.

Full manuscript: [`paper_recon/main.pdf`](paper_recon/main.pdf) ([LaTeX source](paper_recon/main.tex)).

---

## Overview

Standard galaxy clustering analyses either compress catalogs into two-point multipoles or paint galaxies and randoms onto a Cartesian mesh before evaluating a field-level likelihood. `lgcp_rsd` evaluates the linear Kaiser operator with an exact radial line of sight (including the radial selection $\alpha(r)/r$ term) directly at the continuous positions of galaxies and randoms:

1. **Unbinned sufficient statistics (`lgcp_rsd/basis.py`, `lgcp_rsd/geometry.py`):** accumulates $(\mathbf{d}_{\rm net}, \mathbf{e}_{\rm net})$, rank-1 integral-constraint window matrices $(\mathsf{C}_{DD}, \mathsf{C}_{DE}, \mathsf{C}_{EE})$, and exact quadratic-weight ($w^2$) shot-noise covariance matrices for survey systematic and FKP weights in $\mathcal{O}(\text{chunk}\cdot M)$ memory.
2. **Rao--Blackwellized Slepian marginal likelihood (`lgcp_rsd/model.py`):** projects onto $\mu^2$-stratified Slepian modes in $[k_{\min,\rm fit}, k_{\rm fit}]$ and marginalizes all $2M$ latent Fourier modes analytically, eliminating hierarchical funnel geometry. Chebyshev-16 Gram precomputation over $\Omega_m \in [0.10, 0.60]$ accelerates HMC/NUTS (`NumPyro`) and batched forward Student-$t_4$ independence Metropolis--Hastings (`jax.vmap`).
3. **Conditional Wiener velocity reconstruction (`lgcp_rsd/model.py`):** draws joint posterior realizations of the 3D peculiar-velocity displacement field $f\boldsymbol{\psi}(\mathbf{x})$ and pointwise credible intervals at arbitrary positions, including near survey boundaries and inside masked angular holes.
4. **Independent validation & DESI DR1 application (`lgcp_rsd/mocks.py`, `lgcp_rsd/diagnostics.py`, `lgcp_rsd/desi.py`):** validated on independent 2LPT + quadratic bias ($b_2$) + BAO wiggle + Fingers-of-God mocks with simultaneous 95% ECDF uniformity bands (Säilynoja, Bürkner & Vehtari 2022) and applied to three spatially disjoint sub-volumes of the DESI DR1 LRG NGC catalog ($0.40 \le z \le 0.60$).

---

## Summary of Results (NVIDIA A100, JAX 0.11.1)

All outputs are stored in [`outputs/lgcp_rsd/`](outputs/lgcp_rsd/) and plotted in [`paper_recon/figs/`](paper_recon/figs/).

### 1. Controlled $2 \times 2$ Comparison & Multipole Baselines ($N=30$ 2LPT Mocks, `exp2_fiducial_2lpt.json`)

| Method | $\langle\sigma(f\sigma_8)\rangle$ | bias$/\sigma$ | $r_\sigma$ | 68%/95% Cov. | CRPS ($\downarrow$) | LogS ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`U-rad` (unbinned radial, ours)** | $0.218$ | $+0.18$ | **$0.98$** | $73\% / 93\%$ | **$0.1207$** | $-0.019$ |
| `U-pp` (unbinned plane-parallel) | $0.210$ | $+0.01$ | $1.11$ | $63\% / 97\%$ | $0.1351$ | $-0.117$ |
| `M-rad` (CIC mesh radial) | $0.209$ | $+0.10$ | $1.00$ | $73\% / 90\%$ | $0.1176$ | $+0.017$ |
| `M-pp` (B2: CIC mesh plane-parallel) | $0.201$ | $-0.10$ | $1.09$ | $63\% / 97\%$ | $0.1309$ | $-0.169$ |
| `B1` (multipoles, analytic Wick) | $0.151$ | $-0.41$ | $1.48$ | $43\% / 83\%$ | $0.1399$ | $-0.344$ |
| `B1` (multipoles, 40-mock Hartlap) | $0.215$ | $+0.08$ | $1.02$ | $70\% / 97\%$ | $0.1276$ | $+0.094$ |

* **Key takeaway:** modeling the exact radial LOS lowers $f\sigma_8$ CRPS by $10\text{--}11\%$ and moves $r_\sigma$ from $\sim 1.10$ to $0.98\text{--}1.00$. At $k_{\rm fit}=0.055\,h\,\mathrm{Mpc}^{-1}$ with a $12\,h^{-1}\mathrm{Mpc}$ cell, unbinned and CIC radial variants perform equivalently on $f\sigma_8$. Analytic-Wick multipoles are strongly overconfident ($r_\sigma=1.48$, 43% coverage); `U-rad` achieves calibrated posteriors without auxiliary covariance mocks.

### 2. Simulation-Based Calibration (`exp3_sbc_selftest.json`, `exp3_sbc_2lpt.json`)

| Suite | Parameter | bias$/\sigma$ | $r_\sigma$ | 68%/95% Cov. | $p_{\rm ECDF}$ (Säilynoja) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Linear-Cox ($N_{\rm SBC}=100$) | $\Omega_m$ | $+0.13$ | $1.06$ | $69\% / 95\%$ | $0.206$ |
| Linear-Cox ($N_{\rm SBC}=100$) | $\sigma_8$ | $-0.13$ | $1.08$ | $60\% / 92\%$ | $0.353$ |
| Linear-Cox ($N_{\rm SBC}=100$) | $f\sigma_8$ | $-0.07$ | $1.06$ | $64\% / 94\%$ | $0.228$ |
| 2LPT+$b_2$+BAO+FoG ($N_{\rm SBC}=200$) | $f\sigma_8$ | $+0.10$ | $1.05$ | $62\% / 91\%$ | $0.002$ |
| 2LPT+$b_2$+BAO+FoG ($N_{\rm SBC}=200$) | $\Omega_m$ | $-0.69$ | $1.09$ | $55\% / 85\%$ | $<0.001$ |

### 3. Unblinded DESI DR1 LRG1 NGC (`exp5_desi_lrg.json`, $0.40 \le z \le 0.60$, 4-chain NUTS, 0 divergences, $\hat{R} \le 1.0075$)

| Sub-volume | $N_g$ | $z_{\rm eff}$ | $K$ | $f\sigma_8$ (free) | $b\sigma_8$ (free) | $\Omega_m$ (free) | $f\sigma_8$ (GR) | $f\sigma_8$ (B1 Wick) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NGC-West` | $39{,}967$ | $0.510$ | $517$ | $0.460 \pm 0.211$ | $1.353 \pm 0.238$ | $0.341 \pm 0.101$ | $0.442 \pm 0.130$ | $0.514 \pm 0.232$ |
| `NGC-Mid` | $31{,}668$ | $0.508$ | $322$ | $0.773 \pm 0.263$ | $1.344 \pm 0.257$ | $0.395 \pm 0.113$ | $0.525 \pm 0.136$ | $0.704 \pm 0.271$ |
| `NGC-East` | $58{,}335$ | $0.510$ | $666$ | $0.646 \pm 0.196$ | $1.389 \pm 0.205$ | $0.411 \pm 0.096$ | $0.543 \pm 0.129$ | $0.656 \pm 0.235$ |
| **Combined** | **$129{,}970$** | **$0.509$** | — | **$0.600 \pm 0.126$** | **$1.354 \pm 0.132$** | **$0.376 \pm 0.059$** | **$0.503 \pm 0.076$** | **$0.611 \pm 0.140$** |

* **Inter-patch consistency:** $\chi^2/\mathrm{dof} = 1.84/6$ ($p = 0.934$) for free growth and $\chi^2/\mathrm{dof} = 0.57/6$ ($p = 0.997$) for GR.
* **Planck 2018 $\Lambda$CDM reference at $z_{\rm eff}=0.509$:** $f\sigma_8 = 0.475$ ($+0.37\sigma$ difference vs.\ combined GR result).

---

## Repository Layout

* `lgcp_rsd/`: core Python package (`cosmo.py`, `geometry.py`, `basis.py`, `mocks.py`, `model.py`, `diagnostics.py`, `desi.py`).
* `tests/test_lgcp_rsd.py`: 13 unit tests covering ODE growth, Eisenstein & Hu transfer functions, `astropy` comoving coordinates, radial Kaiser derivatives, CIC conservation, exact marginal likelihood, Chebyshev-16 accuracy, $w^2$ shot noise, B1 window/Wick covariance, Säilynoja ECDF bands, and IMH vs.\ NUTS agreement.
* `run_lgcp_experiments.py`: reproducible runner for Experiments 1--5 (`--exp {1,2,3,4,5,all}`, `--fast` smoke mode).
* `generate_lgcp_figures.py`: regenerates all five vector PDF figures in `paper_recon/figs/` directly from `outputs/lgcp_rsd/*.json`.
* `colab_lgcp_rsd.ipynb`: self-contained Google Colab GPU notebook.
* `outputs/lgcp_rsd/`: saved A100 experimental JSON outputs (`exp1`--`exp5`).
* `paper_recon/`: REVTeX 4.2 manuscript (`main.tex`, `main.pdf`, `figs/`).

*(Note: legacy files under `epinn/`, `main.py`, and root-level `*.json`/`*.pdf` belong to an earlier exploratory Graph E-PINN prototype that was superseded by the `lgcp_rsd` formulation documented here.)*

---

## Quickstart & Reproducibility

```bash
# Install dependencies (Python >= 3.10)
pip install -e ".[dev]"

# 1. Verify mathematical unit tests (13/13)
pytest -v tests/test_lgcp_rsd.py

# 2. Run experiments (use --fast for a quick CPU smoke test; full suite ~2.3 h on A100)
python -u run_lgcp_experiments.py --exp all --outdir outputs/lgcp_rsd

# 3. Regenerate publication figures from JSON outputs
python -u generate_lgcp_figures.py --indir outputs/lgcp_rsd --outdir paper_recon/figs

# 4. Compile manuscript
cd paper_recon && pdflatex main.tex && pdflatex main.tex
```

The analysis protocol (scale cuts, priors, Slepian basis, and DESI sub-volumes) was frozen prior to unblinding DESI DR1 at git commit `f28a557`, with only non-model engineering updates in `fdc9367` (automated DESI downloader / `--fast` flag) and `7866aef` (3×3 GR covariance slice for inter-patch $\chi^2$).

---

## Data Acknowledgment

This work uses public Data Release 1 (DR1) LSS clustering catalogs (`v1.5`) from the **Dark Energy Spectroscopic Instrument (DESI)**, downloaded directly from NERSC (`data.desi.lbl.gov`).
