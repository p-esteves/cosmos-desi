# A Mesh-Free Point-Process Likelihood for Linear Field-Level Redshift-Space Distortion Inference (`lgcp_rsd`)

Mesh-free Bayesian field-level inference of redshift-space distortions (RSD) from unbinned 3D galaxy catalogs, using an exact radial Kaiser operator (with rank-$B$ radial integral constraint), spatial point-process summary statistics via Campbell's theorem, and analytical Rao--Blackwellized marginalization on a $\mu^2$-stratified Slepian basis.

Full manuscript: [`paper_recon/main.pdf`](paper_recon/main.pdf) ([LaTeX source](paper_recon/main.tex)).

---

## Overview

Standard galaxy clustering analyses either compress catalogs into two-point multipoles or paint galaxies and randoms onto a Cartesian mesh before evaluating a field-level likelihood. `lgcp_rsd` evaluates the linear Kaiser operator with an exact radial line of sight (including the radial selection $\alpha(r)/r$ term and rank-$B$ radial integral constraint) directly at the continuous positions of galaxies and randoms:

1. **Unbinned summary statistics (`lgcp_rsd/basis.py`, `lgcp_rsd/geometry.py`):** accumulates $(\mathbf{d}_{\rm net}, \mathbf{e}_{\rm net})$, rank-$B$ radial integral-constraint window matrices $(\mathsf{C}_{DD}, \mathsf{C}_{DE}, \mathsf{C}_{EE})$, and exact quadratic-weight ($w^2$) shot-noise covariance matrices for survey systematic and FKP weights in $\mathcal{O}(\text{chunk}\cdot M)$ memory.
2. **Rao--Blackwellized Slepian marginal likelihood (`lgcp_rsd/model.py`):** projects onto $\mu^2$-stratified Slepian modes in $[k_{\min,\rm fit}, k_{\rm fit}]$ and marginalizes all $2M$ latent Fourier modes analytically, eliminating hierarchical funnel geometry. Chebyshev-16 Gram precomputation over $\Omega_m \in [0.10, 0.60]$ accelerates HMC/NUTS (`NumPyro`) and PSIS-$\hat k$-certified batched Student-$t_4$ independence Metropolis--Hastings (`jax.vmap`) with automatic NUTS fallback.
3. **Conditional Wiener velocity reconstruction (`lgcp_rsd/model.py`):** draws joint posterior realizations of the 3D peculiar-velocity displacement field $f\boldsymbol{\psi}(\mathbf{x})$ and pointwise credible intervals at arbitrary positions, including near survey boundaries and inside masked angular holes.
4. **Independent validation & DESI DR1 application (`lgcp_rsd/mocks.py`, `lgcp_rsd/diagnostics.py`, `lgcp_rsd/desi.py`):** validated on independent 2LPT + quadratic bias ($b_2$) + BAO wiggle + Fingers-of-God mocks with simultaneous 95% ECDF uniformity bands (Säilynoja, Bürkner & Vehtari 2022), a two-arm Stein's-lemma zero-truncation SBC suite, shuffled-random RIC validation, DESI-geometry 2LPT mocks, T4 GPU scaling benchmarks, and single-prior joint multi-patch NUTS on three spatially disjoint sub-volumes of the DESI DR1 LRG NGC catalog ($0.40 \le z \le 0.60$).

---

## Summary of Results (Protocol v2 — NVIDIA A100 / T4 GPUs, JAX 0.11.1)

All outputs are stored in [`outputs/lgcp_rsd/`](outputs/lgcp_rsd/) and plotted in [`paper_recon/figs/`](paper_recon/figs/).

### 1. Controlled $2 \times 2$ Comparison & Multipole Baselines ($N=60$ 2LPT Mocks, `exp2_fiducial_2lpt.json`)

| Method | $\langle\sigma(f\sigma_8)\rangle$ | bias$/\sigma$ | $r_\sigma$ [95% CI] | 68%/95% Cov. | CRPS ($\downarrow$) | LogS ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`U-rad` (unbinned radial, ours)** | $0.213$ | $+0.09$ | **$0.96$** $[0.72, 1.16]$ | $70\% / 95\%$ | **$0.1185$** | $+0.041$ |
| `U-pp` (unbinned plane-parallel) | $0.214$ | $+0.00$ | $0.97$ $[0.74, 1.19]$ | $65\% / 97\%$ | $0.1232$ | $-0.003$ |
| `M-rad` (CIC mesh radial) | $0.205$ | $-0.01$ | $0.95$ $[0.70, 1.17]$ | $72\% / 93\%$ | $0.1139$ | $+0.086$ |
| `M-pp` (B2: CIC mesh plane-parallel) | $0.206$ | $-0.08$ | $0.99$ $[0.74, 1.22]$ | $65\% / 95\%$ | $0.1228$ | $+0.004$ |
| `B1-Wick` (multipoles, analytic Wick) | $0.154$ | $-0.50$ | $1.32$ $[0.98, 1.62]$ | $45\% / 83\%$ | $0.1365$ | $-0.734$ |
| `B1-Hartlap` (multipoles, 40-mock Hartlap) | $0.219$ | $-0.01$ | $0.93$ $[0.73, 1.12]$ | $68\% / 97\%$ | $0.1237$ | $+0.095$ |

* **Key takeaway:** `U-rad` matches mock-calibrated `B1-Hartlap` ($\Delta\mathrm{CRPS}=-4.3\%$, $p_{\rm Wil}=0.233$) without auxiliary covariance mocks, while eliminating `B1-Wick` overconfidence ($\Delta r_\sigma=-0.36$, $p_{\rm boot}=0.005$). Radial vs.\ plane-parallel CRPS shifts ($-3.9\%$ unbinned, $-7.2\%$ CIC) are directionally favorable but non-significant after Holm correction ($p_{\rm Holm}=0.41$). Across all Protocol v2 mock suites ($1022$ unique posteriors), PSIS-$\hat k$ + automatic NUTS fallback certifies $1021/1022$ ($99.9\%$).

### 2. Simulation-Based Calibration (`exp3_sbc_*.json`)

| Suite | Parameter | bias$/\sigma$ | $r_\sigma$ | 68%/95% Cov. | $p_{\rm ECDF}$ (Säilynoja) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Linear-Cox baseline ($N=100$) | $f\sigma_8$ | $+0.00$ | $1.00$ | $70\% / 97\%$ | $0.947$ |
| Linear-Cox baseline ($N=100$) | $b\sigma_8$ | $-0.45$ | $1.23$ | $64\% / 92\%$ | $0.002$ |
| Arm A: low-var.\ prior ($N=100$) | all 5 params | $+0.00\text{--}+0.13$ | $0.98\text{--}1.12$ | $61\text{--}79\% / 92\text{--}97\%$ | $0.266\text{--}0.933$ |
| Arm B: full prior + Stein corr.\ ($N=100$) | all 5 params | $+0.02\text{--}+0.10$ | $0.98\text{--}1.09$ | $61\text{--}69\% / 93\text{--}96\%$ | $0.350\text{--}0.780$ |
| 2LPT+$b_2$+BAO+FoG ($N=200$) | $f\sigma_8$ | $+0.10$ | $1.04$ | $62\% / 90\%$ | **$0.059$** |
| 2LPT+$b_2$+BAO+FoG ($N=200$) | $\Omega_m$ | $-0.69$ | $1.07$ | $52\% / 85\%$ | $<0.001$ |

* **30-mock random NUTS rank audit on 2LPT SBC:** $\mathrm{KS} \in [0.067, 0.100]$, $p_{\rm KS} \ge 0.999$ across all five parameters.

### 3. Shuffled-Random RIC Validation & DESI-Geometry Mocks (`exp5_ric_validation.json`, `exp5_desi_mocks.json`)

* **Exp. 5a ($N=30$ fiducial 2LPT mocks with shuffled randoms):** rank-$10$ RIC eliminates $f\sigma_8$ bias from $-0.17\sigma$ ($B=1$, $\mathrm{CRPS}=0.1271$) to $-0.01\sigma$ ($B=10$, $r_\sigma=0.99$, $\mathrm{CRPS}=0.1232$).
* **Exp. 5b ($N=24$ DESI-geometry 2LPT mocks/patch, $B=12$ RIC):** continuous $0.25^\circ$ angular completeness, empirical $n(z)$, and DESI weights give $r_\sigma(f\sigma_8) = 0.88, 0.91, 1.14$ across `NGC-West/Mid/East` ($0/72$ uncertified) and empirical `B1-Hartlap` covariances ($\alpha_H = 0.435$).

### 4. Unblinded DESI DR1 LRG1 NGC (`exp5_desi_lrg.json`, $0.40 \le z \le 0.60$, 4-chain NUTS, 0 divergences, $\hat{R} \le 1.017$)

| Sub-volume | $N_g$ | $z_{\rm eff}$ | $K$ | $f\sigma_8$ (free) | $b\sigma_8$ (free) | $\Omega_m$ (free) | $f\sigma_8$ (GR) | $f\sigma_8$ (B1-Hartlap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NGC-West` ($B=12$) | $39{,}967$ | $0.510$ | $517$ | $0.481 \pm 0.213$ | $1.348 \pm 0.238$ | $0.340 \pm 0.100$ | $0.447 \pm 0.128$ | $0.577 \pm 0.332$ |
| `NGC-Mid` ($B=12$) | $31{,}668$ | $0.508$ | $322$ | $0.945 \pm 0.261$ | $1.356 \pm 0.261$ | $0.396 \pm 0.112$ | $0.578 \pm 0.120$ | $0.838 \pm 0.322$ |
| `NGC-East` ($B=12$) | $58{,}335$ | $0.510$ | $666$ | $0.670 \pm 0.208$ | $1.459 \pm 0.201$ | $0.446 \pm 0.092$ | $0.554 \pm 0.129$ | $0.717 \pm 0.332$ |
| **Joint NUTS ($B=12$)** | **$129{,}970$** | **$0.509$** | — | **$0.645 \pm 0.144$** | **$1.344 \pm 0.163$** | **$0.372 \pm 0.074$** | **$0.573 \pm 0.103$** | **$0.764 \pm 0.254$** |
| Joint NUTS ($B=1$) | $129{,}970$ | $0.509$ | — | $0.549 \pm 0.134$ | $1.285 \pm 0.146$ | $0.340 \pm 0.064$ | $0.522 \pm 0.112$ | $0.656 \pm 0.248$ |
| IVW ($B=12$, ref.) | $129{,}970$ | $0.509$ | — | $0.656 \pm 0.129$ | $1.387 \pm 0.132$ | $0.390 \pm 0.057$ | $0.533 \pm 0.072$ | — |

* **Inter-patch consistency ($B=12$, 4-dof $(b\sigma_8,f\sigma_8)$):** free $\chi^2/\mathrm{dof} = 1.91/4$ ($p = 0.752$, max non-Gaussian pairwise tension $1.19\sigma$); GR $\chi^2/\mathrm{dof} = 0.65/4$ ($p = 0.957$, max tension $0.65\sigma$).
* **Prior triple-counting check:** Gaussian IVW shrinks GR $\sigma(f\sigma_8)$ by $30\%$ ($0.072$ vs.\ $0.103$ for exact single-prior joint NUTS).
* **Planck 2018 $\Lambda$CDM reference at $z_{\rm eff}=0.509$:** $f\sigma_8 = 0.475$ ($+0.95\sigma$ vs.\ $B=12$ joint GR; $+0.42\sigma$ at $B=1$).

### 5. GPU Scaling Benchmarks (`exp6_scaling.json`, NVIDIA T4)

* $N_r$ sweep ($M=1622$): `U-rad` scales as $N_r^{0.98}$ ($15.6\text{--}582.1\,\mathrm{s}$, constant $976\,\mathrm{MB}$ peak chunked RAM) vs.\ flat `M-rad` CIC ($29.7\text{--}33.3\,\mathrm{s}$, $17.7\times$ faster at $N_r=2\times 10^6$).
* $k_{\max}\in[0.050, 0.100]\,h\,\mathrm{Mpc}^{-1}$ ($M: 592\to 4717$, $K: 160\to 1327$): moments scale as $M^{1.67}$, single `ll` $0.50\text{--}4.16\,\mathrm{ms}$ ($K^{1.02}$), `IMH` $3.9\text{--}7.0\,\mathrm{s}$, 1-chain `NUTS` $11.2\text{--}56.1\,\mathrm{s}$. Extrapolation to $k_{\max}=0.20\,h\,\mathrm{Mpc}^{-1}$ ($M\approx 37{,}700$, $K\approx 10{,}600$) yields $127\,\mathrm{GB}$ dense moments and $2.1\,\mathrm{s}$ per $\mathcal O(K^3)$ Cholesky step.

---

## Repository Layout

* `lgcp_rsd/`: core Python package (`cosmo.py`, `geometry.py`, `basis.py`, `mocks.py`, `model.py`, `diagnostics.py`, `desi.py`).
* `tests/test_lgcp_rsd.py`: 24 unit tests covering ODE growth, Eisenstein & Hu transfer functions, `astropy` comoving coordinates, radial Kaiser derivatives, rank-$B$ RIC projection, Stein's-lemma truncation correction, CIC conservation, exact marginal likelihood, Chebyshev-16 accuracy, $w^2$ shot noise, B1 window/Wick covariance, PSIS-$\hat k$ fallback, Säilynoja ECDF bands, joint multi-patch likelihood, and IMH vs.\ NUTS agreement.
* `run_lgcp_experiments.py` & `scripts/benchmark_scaling.py`: reproducible runners for Experiments 1--6.
* `generate_lgcp_figures.py`: regenerates all six vector PDF figures in `paper_recon/figs/` directly from `outputs/lgcp_rsd/*.json`.
* `kaggle_v2_part{1,2,2b,3}.ipynb` & `colab_lgcp_rsd.ipynb`: reproducible GPU notebooks.
* `outputs/lgcp_rsd/`: saved experimental JSON outputs (`exp1`--`exp6`).
* `paper_recon/`: REVTeX 4.2 manuscript (`main.tex`, `main.pdf`, `figs/`) and journal submission packages in `paper_recon/submissions/` (including self-contained *Astronomy and Computing* package).

*(Note: legacy files under `epinn/`, `main.py`, and root-level `*.json`/`*.pdf` belong to an earlier exploratory Graph E-PINN prototype that was superseded by the `lgcp_rsd` formulation documented here.)*

---

## Quickstart & Reproducibility

```bash
# Install dependencies (Python >= 3.10)
pip install -e ".[dev]"

# 1. Verify mathematical unit tests (24/24)
pytest -v tests/test_lgcp_rsd.py

# 2. Run experiments (use --fast for a quick CPU smoke test)
python -u run_lgcp_experiments.py --exp all --outdir outputs/lgcp_rsd
python -u scripts/benchmark_scaling.py --outdir outputs/lgcp_rsd

# 3. Regenerate publication figures from JSON outputs
python -u generate_lgcp_figures.py --indir outputs/lgcp_rsd --outdir paper_recon/figs

# 4. Compile manuscript
cd paper_recon && pdflatex main.tex && pdflatex main.tex
```

The analysis protocol (scale cuts, priors, Slepian basis, and DESI sub-volumes) was frozen prior to unblinding DESI DR1 at git commit `f28a557`, with non-model engineering updates in `fdc9367`/`7866aef` and the Protocol v2 validation expansion in `b4772ea`--`fca15e7`.

---

## Data Acknowledgment

This work uses public Data Release 1 (DR1) LSS clustering catalogs (`v1.5`) from the **Dark Energy Spectroscopic Instrument (DESI)**, downloaded directly from NERSC (`data.desi.lbl.gov`).
