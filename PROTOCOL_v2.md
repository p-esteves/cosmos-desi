# Analysis Protocol v2 (Preregistered Revision Plan for *Astronomy and Computing*)

This document freezes the statistical tests, validation experiments, sampler certification
thresholds, Radial Integral Constraint (RIC) parameterization, DESI DR1 reanalysis rules,
and reporting decision rules **prior to executing the consolidated GPU campaign**.
Because the DESI DR1 LRG1 NGC sub-volumes were previously unblinded under Protocol v1
(commit `f28a557`), all v2 additions (RIC shell correction, joint multi-patch likelihood,
DESI-geometry mocks, and B1-Hartlap comparison) are frozen here with explicit decision rules
covering every possible outcome.

---

## 1. Fixed Experimental Configuration (v2 Campaign)

| Experiment | Output file | Configuration | Purpose |
| :--- | :--- | :--- | :--- |
| **Exp. 2 (v2)** | `outputs/lgcp_rsd/exp2_fiducial_2lpt.json` | $N=100$ independent 2LPT+$b_2$+BAO+FoG mocks ($N_{\rm recon}=20$), $2\times 2$ (`U-rad`, `U-pp`, `M-rad`, `M-pp`) + `B1-Wick` + `B1-Hartlap` (40 aux mocks) + `B3-FFT`; per-mock metrics saved; paired bootstrap ($10^4$) + Wilcoxon + Holm–Bonferroni across the 3 primary contrasts (`U-rad vs U-pp`, `M-rad vs M-pp`, `U-rad vs M-rad`). | Establish statistical significance and 95% CIs for $\Delta\mathrm{CRPS}$, $\Delta\mathrm{LogS}$, $\Delta r_\sigma$, and coverage. |
| **Exp. 3 (v2)** | `outputs/lgcp_rsd/exp3_sbc_selftest.json`, `exp3_sbc_2lpt.json` | Matched-prior SBC ($N=100$ linear-Cox, $N=200$ 2LPT) using certified `sampler="auto"` (IMH with PSIS-$\hat k$ fallback to 2-chain NUTS whenever $\hat k > 0.7$ or $\mathrm{ESS}_{\rm IS} < 50$), plus a 30-catalog random 2-chain NUTS rank audit (`ks_2samp` on SBC ranks). | Certify every ensemble posterior and quantify any IMH-vs-NUTS rank discrepancy. |
| **Exp. 3b (Truncation)** | `outputs/lgcp_rsd/exp3_sbc_truncation.json` | Two-arm linear-Cox SBC ($N=100$ each): **Arm A** restricts prior to $\Omega_m\in[0.15,0.50]$, $\sigma_8\in[0.35,0.55]$, $b\in[0.80,1.25]$ ($\sigma_\delta \lesssim 0.28$, $P(1+\delta<0)<10^{-3}$); **Arm B** retains full `SBC_GR_BOUNDS` with analytical Stein-lemma attenuation factor $c_{\rm Stein}(\sigma_\delta(\bm\theta))$ in the likelihood. | Test the zero-truncation explanation for the $b\sigma_8$ shift in well-specified linear-Cox SBC. |
| **Exp. 5a (RIC check)** | `outputs/lgcp_rsd/exp5_ric_validation.json` | $N=30$ fiducial 2LPT mocks paired with **shuffled-redshift randoms**; compares $B \in \{1, 10, 15\}$ radial shells (`n_ric_shells`). | Validate rank-$B$ RIC before applying to DESI DR1. |
| **Exp. 5b (DESI mocks)** | `outputs/lgcp_rsd/exp5_desi_mocks.json` | $N=50$ independent $128^3$ ($L=1280\,h^{-1}\mathrm{Mpc}$) 2LPT mocks per DESI patch (`NGC-West`, `NGC-Mid`, `NGC-East`) carved into real DR1 angular masks, empirical $n(z)$, `WEIGHT*WEIGHT_FKP`, and shuffled randoms. | Quantify `U-rad` (RIC) calibration in real DESI geometry and build 50-mock Hartlap covariance for B1 on DESI. |
| **Exp. 5 (DESI DR1 v2)** | `outputs/lgcp_rsd/exp5_desi_lrg.json` | Unblinded DESI DR1 LRG1 NGC with `n_ric_shells=12` (primary) and `n_ric_shells=1` (legacy comparison), **joint 3-patch 4-chain NUTS** (single uniform prior, free-$f$ and GR), `B1-Hartlap` (from Exp. 5b), restricted $(b\sigma_8, f\sigma_8)$ 4-dof $\chi^2$, non-Gaussian sample-based inter-patch tension, and prior-boundary checks. | Remove prior triple-counting, incorporate RIC, and compare against calibrated B1-Hartlap. |
| **Exp. 6 (Scaling)** | `outputs/lgcp_rsd/exp6_scaling.json` | Wall-clock time & memory across $N_r \in [5\times 10^4, 2\times 10^6]$ (`U-rad` vs `M-rad`) and $k_{\max}\in[0.050, 0.115]\,h\,\mathrm{Mpc}^{-1}$, power-law fits, and extrapolation to $k_{\max}=0.20\,h\,\mathrm{Mpc}^{-1}$. | Quantify computational complexity and scaling limits for *Astronomy and Computing*. |

---

## 2. Preregistered Decision Rules

Every empirical claim in the revised manuscript follows these rules strictly regardless of outcome:

| Empirical Outcome | Preregistered Reporting Rule |
| :--- | :--- |
| Paired $\Delta\mathrm{CRPS}(f\sigma_8)$ (`U-rad` vs. `U-pp`) has Holm-adjusted $p < 0.05$ and 95% CI excluding $0$ | Report the exact percentage reduction and 95% paired bootstrap CI ("the exact radial LOS lowers $f\sigma_8$ CRPS by X% [CI]"). |
| Paired $\Delta\mathrm{CRPS}(f\sigma_8)$ has Holm-adjusted $p \ge 0.05$ | Rewrite to "comparable CRPS" and base the radial-LOS discussion strictly on any significant $r_\sigma$/LogS/coverage differences (or report null difference transparently). |
| Paired `U-rad` vs. `M-rad` has Holm-adjusted $p \ge 0.05$ (expected at $k_{\rm fit}=0.055\,h\,\mathrm{Mpc}^{-1}$) | Report unbinned and CIC versions as statistically equivalent at linear scales and pair with the measured scaling comparison (Exp. 6). |
| RIC ($B=12$) shifts joint DESI $f\sigma_8$ by $> 0.3\sigma$ relative to $B=1$ | Report the RIC joint posterior as the primary DESI result and explicitly tabulate the legacy $B=1$ shift in the text/table. |
| RIC ($B=12$) shifts joint DESI $f\sigma_8$ by $\le 0.3\sigma$ | Report the RIC joint posterior as primary, explicitly noting that the RIC shift is small ($\le 0.3\sigma$) on these scales. |
| DESI-geometry mocks (Exp. 5b) show $|{\rm bias}(f\sigma_8)| > 0.5\sigma$ | Report the measured mock bias explicitly and either apply a bias-corrected consistency discussion or frame DESI DR1 strictly as a pipeline demonstration without claiming precision Planck agreement. |
| Phase 3 Arm A passes $b\sigma_8$ SBC ($p_{\rm ECDF} > 0.05$) AND Arm B passes ($p_{\rm ECDF} > 0.05$) | Report quantitative confirmation of the Stein-lemma zero-truncation mechanism. |
| Phase 3 Arm A passes ($p_{\rm ECDF} > 0.05$) while Arm B fails ($p_{\rm ECDF} \le 0.05$) | Report qualitative confirmation of the zero-truncation mechanism (vanishing at low $\sigma_\delta$) while noting that a global scalar Stein factor does not fully capture spatially varying $\sigma_\delta(\vx)$. |
| Any posterior remains uncertified even after NUTS fallback ($\hat R > 1.05$ or divergences $> 0$) | Report the exact uncertified count/fraction and present ensemble metrics excluding uncertified draws (with sensitivity check including them). |
| Title choice (`mesh-free` vs. `exact radial line-of-sight`) | Finalized after Exps. 2 and 6: if Exp. 2 confirms a significant radial-LOS gain while unbinned $\approx$ CIC and Exp. 6 shows prohibitive dense scaling at $k_{\max}=0.20$, evaluate emphasizing exact radial LOS in the title and abstract. |

---

## 3. Reproducibility Command (Consolidated Colab A100 Campaign)

```bash
# Run full v2 campaign (recommended in 2-3 Colab A100 sessions, ~5-6h total):
# Session 1 (~2h): Exps 2 (N=100) + 6 (Scaling)
python run_lgcp_experiments.py --exp 2 --n-mock 100 --sampler auto --outdir outputs/lgcp_rsd
python run_lgcp_experiments.py --exp 6 --outdir outputs/lgcp_rsd

# Session 2 (~2h): Exps 3 (SBC + 30-mock NUTS audit) + 3_trunc (Two-arm truncation test) + 5_ric (RIC validation)
python run_lgcp_experiments.py --exp 3 --sampler auto --outdir outputs/lgcp_rsd
python run_lgcp_experiments.py --exp 3_trunc --sampler auto --outdir outputs/lgcp_rsd
python run_lgcp_experiments.py --exp 5_ric --sampler auto --outdir outputs/lgcp_rsd

# Session 3 (~2h): Exps 5_mocks (50 DESI-geometry mocks/patch + B1 Hartlap cov) + 5 (DESI DR1 joint + RIC)
python run_lgcp_experiments.py --exp 5_mocks --n-desi-mocks 50 --ric-shells 12 --sampler auto --outdir outputs/lgcp_rsd
python run_lgcp_experiments.py --exp 5 --ric-shells 12 --outdir outputs/lgcp_rsd
```
