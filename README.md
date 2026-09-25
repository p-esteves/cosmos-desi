# Graph E-PINN Cosmological Emulator for DESI DR1

Cosmological emulator based on **Evidential Graph Physics-Informed Neural Networks (Graph E-PINN)** for field-level parameter extraction ($\Omega_m, \sigma_8, b$) directly from three-dimensional galaxy catalogs of the Dark Energy Spectroscopic Instrument (DESI Data Release 1).

---

## Premise and Methodology

Traditional cosmological inference relies on compressing galaxy catalogs into summary statistics (such as the 2-point correlation function or power spectrum $P(k)$), which discards non-Gaussian information in non-linear regimes. Modern Simulation-Based Inference (SBI) bypasses compression but suffers from severe vulnerability to model misspecification when confronted with out-of-distribution (OOD) observational systematics.

The **Graph E-PINN** pipeline addresses these challenges via:

1. **Mesh-Free Graph Topology ($k$NN):** Structures galaxy spatial distribution into a continuous $k$-nearest neighbor graph ($k=16$) in comoving coordinates $(x, y, z, \tau)$, avoiding lossy grid interpolations or voxelization.
2. **Log-Normal Density Transformation:** Stabilizes the dynamic range between cosmic voids and dense halos via $\delta' = \ln(1 + \delta)$.
3. **Discrete Graph Laplacian Poisson Prior:** Computes spatial second derivatives $\nabla^2 \Phi$ directly on the mesh-free graph topology:
   $$\nabla^2 \Phi_i \approx \frac{2 d_{\text{dim}}}{k} \sum_{j \in \mathcal{N}(i)} \frac{\Phi_j - \Phi_i}{\|x_j - x_i\|^2}$$
   and enforces the Poisson equation ($\nabla^2 \Phi = \frac{3}{2}\Omega_m H^2 \delta$) as a probabilistic factor prior within NumPyro Stochastic Variational Inference (SVI).
4. **Evidential Uncertainty Decomposition (NIG Head):** Employs a Normal-Inverse-Gamma output head to compute closed-form aleatoric ($\mathbb{E}[\sigma^2] = \frac{\beta}{\alpha-1}$) and epistemic ($\text{Var}[\mu] = \frac{\beta}{\nu(\alpha-1)}$) uncertainties in a single forward pass, providing intrinsic OOD diagnostics.
5. **Latent Galaxy Bias Integration:** Models galaxy bias $b$ as an explicit Bayesian latent variable ($b \sim \text{TruncatedNormal}(2.0, 0.3)$) to properly constrain $\sigma_8$ via $\text{Var}(\delta_g) \approx (b \, \sigma_8 \, D(z))^2$.

---

## Repository Structure

* `model_physics.py`: Neural network architecture (`CosmologyNet` / `PhaseSpaceNet`) with Fourier features, residual backbone, evidential NIG head, and mesh-free Graph Laplacian operator (`graph_laplacian_phi`).
* `svi_inference.py`: NumPyro generative model (`bayesian_epinn_model`), SVI optimization loop with Flax modules, and posterior sampling utilities.
* `data_loader.py`: Ingestion of DESI DR1 LSS catalogs (FITS), astropy comoving coordinate transformations, kNN graph construction with squared edge distances, log-normal density estimation, and mock catalog generation with ground truth.
* `main.py`: Command-line entrypoint managing data loading, 80/20 train/test split, SVI optimization, and posterior parameter extraction.
* `validate_mock.py`: Autonomous Bayesian coverage test script evaluating 90% credible intervals against known synthetic ground truth parameters ($\Omega_m^{\text{true}}, \sigma_8^{\text{true}}, b^{\text{true}}$).
* `main.tex` / `main.pdf`: Complete RevTeX 4-2 academic manuscript aligned with the code implementation and compiled with full citations.

---

## Installation & Setup

Set up a Python environment (Python 3.10+):

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a compatible JAX version with CUDA support per official JAX guidelines.

---

## Usage

### 1. Training & Inference on Synthetic Mock

```bash
python main.py --synthetic --n-galaxies 2000 --steps 1000
```

### 2. Training & Inference on DESI DR1 Catalog

For Luminous Red Galaxies (LRG) from the North Galactic Cap (NGC):

```bash
python main.py --tracer LRG_NGC --max-rows 50000 --steps 2000
```

### 3. Bayesian Coverage Test (Ground Truth Validation)

To run autonomous validation of posterior coverage across multiple mock realizations:

```bash
python validate_mock.py --n-realizations 5 --n-galaxies 2000 --steps 1000
```

### 4. Compiling the LaTeX Manuscript

```bash
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## Citation & Reference

```bibtex
@article{esteves2026graph_epinn,
  title={Bayesian Spatial Modeling of Galaxy Density Fields via Evidential Graph Networks and Discrete Poisson Priors},
  author={Esteves, Pietro de Oliveira},
  journal={Department of Statistics and Applied Mathematics, Federal University of Cear\'a},
  year={2026}
}
```
