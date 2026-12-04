"""Generates publication-grade vector PDF figures for `paper_recon/main.tex`
directly from the JSON outputs in `outputs/lgcp_rsd/`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import gaussian_kde

from lgcp_rsd import cosmo

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "black": "#111111",
    "grey": "#666666",
}


def _configure_matplotlib():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def _load(path):
    with open(path, "r") as fh:
        return json.load(fh)


def _cov_ellipse(ax, mean, cov, nsig=1.0, **kwargs):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2.0 * nsig * np.sqrt(np.maximum(vals, 1e-12))
    ell = Ellipse(xy=mean, width=w, height=h, angle=theta, **kwargs)
    ax.add_patch(ell)
    return ell


def make_fig_slepian_spectrum(exp1_path, out_path):
    d = _load(exp1_path)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=300)

    # Panel A: Normalized Slepian eigenvalue spectrum across the 4 mu^2 strata
    ax = axes[0]
    strata_labels = [
        r"$\mu^2 \in [0.00, 0.20)$",
        r"$\mu^2 \in [0.20, 0.45)$",
        r"$\mu^2 \in [0.45, 0.70)$",
        r"$\mu^2 \in [0.70, 1.00]$",
    ]
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["amber"], PALETTE["orange"]]
    for ew, lab, col in zip(d["slepian_evals"], strata_labels, colors):
        ew_a = np.asarray(ew, dtype=np.float64)
        frac = (np.arange(len(ew_a)) + 0.5) / len(ew_a)
        ax.plot(frac, ew_a / max(ew_a[0], 1e-12), label=lab, color=col, lw=1.4)
    ax.axvline(d["f_vol"], color=PALETTE["black"], ls="--", lw=1.0,
               label=rf"Shannon cut ($f_{{\rm vol}} = {d['f_vol']:.2f}$)")
    ax.set_xlabel(r"Normalized Slepian mode index $k / N_{\rm stratum}$")
    ax.set_ylabel(r"Normalized concentration $\lambda_k / \lambda_1$")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1.5)
    ax.set_xlim(0.0, 1.0)
    ax.legend(
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
        loc="lower left", fontsize=7.0, handlelength=1.8, borderpad=0.35,
    )
    ax.set_title(r"(a) $\mu^2$-stratified Slepian spectrum")

    # Panel B: Self-consistency r_sigma and 68% coverage
    ax = axes[1]
    params = ["om", "bs8", "fs8"]
    plabels = [r"$\Omega_m$", r"$b\sigma_8$", r"$f\sigma_8$"]
    x = np.arange(len(params))
    w = 0.32
    for offset, (vkey, vlab, col) in enumerate([
        ("linear_cox", "Linear Cox (linear link)", PALETTE["blue"]),
        ("lgcp_exp", "LGCP (log link)", PALETTE["orange"]),
    ]):
        m = d["variants"][vkey]
        rs = [m[p]["r_sigma"] for p in params]
        yerr_lo = [m[p]["r_sigma"] - m[p]["r_sigma_ci95"][0] for p in params]
        yerr_hi = [m[p]["r_sigma_ci95"][1] - m[p]["r_sigma"] for p in params]
        xp = x + (offset - 0.5) * w
        ax.bar(xp, rs, width=w, color=col, alpha=0.85, label=vlab)
        ax.errorbar(xp, rs, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor=PALETTE["black"], capsize=2.5, lw=0.9)
    ax.axhspan(0.80, 1.25, color=PALETTE["grey"], alpha=0.14, label=r"Target $[0.80, 1.25]$")
    ax.axhline(1.0, color=PALETTE["black"], ls=":", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(plabels)
    ax.set_ylabel(r"Calibration ratio $r_\sigma = \mathrm{std}(\hat\theta)/\langle\sigma_\theta\rangle$")
    ax.set_ylim(0.5, 1.5)
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)
    ax.set_title(rf"(b) Self-consistency ($N = {d['n_sim']}$ realizations)")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[fig] {out_path}", flush=True)


def make_fig_sbc_ecdf(sbc_self_path, sbc_2lpt_path, out_path, sbc_trunc_path=None):
    d_self = _load(sbc_self_path)
    d_2lpt = _load(sbc_2lpt_path)
    d_trunc = _load(sbc_trunc_path) if (sbc_trunc_path is not None and Path(sbc_trunc_path).exists()) else None

    params = ["om", "s8", "b", "bs8", "fs8"]
    titles = [r"$\Omega_m$", r"$\sigma_8$", r"$b_1$", r"$b\sigma_8$", r"$f\sigma_8$"]
    rows = [
        (d_self, rf"Linear Cox ($N={d_self['n_sbc']}$)", PALETTE["blue"], (-0.26, 0.22)),
    ]
    if d_trunc is not None and "arm_B_stein_corrected" in d_trunc:
        d_armb = d_trunc["arm_B_stein_corrected"]
        rows.append((d_armb, rf"Lin. Cox + Stein ($N={d_armb['n_sbc']}$)", PALETTE["green"], (-0.22, 0.22)))
    rows.append((d_2lpt, rf"2LPT+$b_2$+FoG ($N={d_2lpt['n_sbc']}$)", PALETTE["orange"], (-0.32, 0.48)))

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, len(params), figsize=(7.6, 1.85 * n_rows), dpi=300, sharex=True, sharey="row")
    for r_idx, (dat, row_lab, col, ylim) in enumerate(rows):
        for c_idx, (pk, pt) in enumerate(zip(params, titles)):
            ax = axes[r_idx, c_idx]
            ec = dat["ecdf"][pk]
            z = np.asarray(ec["z"])
            diff = np.asarray(ec["ecdf_diff"])
            lo = np.asarray(ec["band_lo"])
            hi = np.asarray(ec["band_hi"])
            ax.fill_between(z, lo, hi, color=PALETTE["sky"], alpha=0.35, label="95% sim. band")
            ax.axhline(0.0, color=PALETTE["grey"], ls=":", lw=0.8)
            ax.step(z, diff, where="post", color=col, lw=1.35)
            pv = float(ec["p_value"])
            ptxt = r"$p < 0.001$" if pv < 0.001 else rf"$p = {pv:.3f}$"
            ax.text(
                0.04, 0.85, ptxt,
                transform=ax.transAxes, fontsize=7.1,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
            )
            if r_idx == 0:
                ax.set_title(pt)
            if c_idx == 0:
                ax.set_ylabel(f"{row_lab}\n" + r"$\hat F(u) - u$", fontsize=8.0)
            if r_idx == n_rows - 1:
                ax.set_xlabel(r"Normalized rank $u$")
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(*ylim)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[fig] {out_path}", flush=True)


def make_fig_baselines_2x2(exp2_path, exp4_path, out_path):
    d2 = _load(exp2_path)
    d4 = _load(exp4_path)
    n_mock = int(d2.get("n_mock", 30))

    methods = ["U-rad", "U-pp", "M-rad", "M-pp", "B1-Wick", "B1-Hartlap"]
    mlabs = ["U-rad\n(ours)", "U-pp", "M-rad", "M-pp\n(B2)", "B1\nWick", "B1\nHart."]
    cols = [PALETTE["blue"], PALETTE["sky"], PALETTE["green"], PALETTE["amber"], PALETTE["purple"], PALETTE["orange"]]

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.05), dpi=300)

    # Panel A: fs8 and bs8 posterior width
    ax = axes[0]
    x = np.arange(len(methods))
    sig_f = [d2["cosmo_vs_beff"][m]["fs8"]["mean_std"] for m in methods]
    sig_b = [d2["cosmo_vs_beff"][m]["bs8"]["mean_std"] for m in methods]
    ax.bar(x - 0.17, sig_f, width=0.34, color=PALETTE["blue"], alpha=0.85, label=r"$\langle\sigma(f\sigma_8)\rangle$")
    ax.bar(x + 0.17, sig_b, width=0.34, color=PALETTE["orange"], alpha=0.85, label=r"$\langle\sigma(b\sigma_8)\rangle$")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, fontsize=6.6)
    ax.set_ylim(0.0, 0.30)
    ax.set_ylabel(r"Mean posterior width $\langle\sigma_\theta\rangle$")
    ax.set_title(rf"(a) Posterior width ($N={n_mock}$ 2LPT)")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.8, columnspacing=0.8, handletextpad=0.4)

    # Panel B: Bias in units of sigma and r_sigma (with 95% bootstrap CI) for fs8
    ax = axes[1]
    b_sig = [d2["cosmo_vs_beff"][m]["fs8"]["bias_over_sigma"] for m in methods]
    b_se = [d2["cosmo_vs_beff"][m]["fs8"]["bias_se"] / d2["cosmo_vs_beff"][m]["fs8"]["mean_std"] for m in methods]
    rs = [d2["cosmo_vs_beff"][m]["fs8"]["r_sigma"] for m in methods]
    rs_lo = [d2["cosmo_vs_beff"][m]["fs8"]["r_sigma"] - d2["cosmo_vs_beff"][m]["fs8"]["r_sigma_ci95"][0] for m in methods]
    rs_hi = [d2["cosmo_vs_beff"][m]["fs8"]["r_sigma_ci95"][1] - d2["cosmo_vs_beff"][m]["fs8"]["r_sigma"] for m in methods]

    for m, bx, berr, ry, rlo, rhi, col in zip(
        ["U-rad", "U-pp", "M-rad", "M-pp", "B1-W", "B1-H"], b_sig, b_se, rs, rs_lo, rs_hi, cols
    ):
        ax.errorbar(
            [bx], [ry], xerr=[berr], yerr=[[rlo], [rhi]],
            fmt="o", markersize=5.0, color=col, ecolor=col,
            elinewidth=0.9, capsize=2.0, alpha=0.85, zorder=3,
        )

    label_pos = {
        "B1-W": (-0.28, 1.48, "left", True),
        "M-pp": (-0.52, 1.13, "left", True),
        "U-pp": (0.20, 1.15, "left", True),
        "U-rad": (0.23, 0.96, "left", True),
        "M-rad": (0.20, 0.78, "left", True),
        "B1-H": (-0.52, 0.78, "left", True),
    }
    for m, bx, ry, col in zip(["U-rad", "U-pp", "M-rad", "M-pp", "B1-W", "B1-H"], b_sig, rs, cols):
        lx, ly, ha, use_arrow = label_pos[m]
        kw = dict(arrowprops=dict(arrowstyle="-", color=PALETTE["grey"], lw=0.6, shrinkA=1, shrinkB=4)) if use_arrow else {}
        ax.annotate(m, xy=(bx, ry), xytext=(lx, ly), fontsize=6.9, ha=ha, va="center", color=PALETTE["black"], **kw)

    ax.axhspan(0.80, 1.25, color=PALETTE["sky"], alpha=0.16, label=r"Target $r_\sigma$")
    ax.axvline(0.0, color=PALETTE["black"], ls=":", lw=0.8)
    ax.axhline(1.0, color=PALETTE["black"], ls="--", lw=0.8)
    ax.set_xlim(-0.78, 0.54)
    ax.set_ylim(0.65, 1.68)
    ax.set_xlabel(r"$f\sigma_8$ bias / $\langle\sigma\rangle$")
    ax.set_ylabel(r"Calibration ratio $r_\sigma(f\sigma_8)$")
    ax.set_title(r"(b) $f\sigma_8$ bias vs. calibration")

    # Panel C: k_max scan & robustness from Exp 4
    ax = axes[2]
    rob_keys = ["kmax_0.060", "baseline_k0.070_3x", "kmax_0.085", "rand_6x", "pad_80"]
    rob_labs = [r"$k_{\max}=0.060$", r"Base ($0.070$)", r"$k_{\max}=0.085$", r"$N_r/N_g=6$", r"$\ell_{\rm pad}=80$"]
    y_pos = np.arange(len(rob_keys))
    biases = [d4["cases"][k]["fs8"]["bias_over_sigma"] for k in rob_keys]
    b_ses = [d4["cases"][k]["fs8"]["bias_se"] / d4["cases"][k]["fs8"]["mean_std"] for k in rob_keys]
    ax.errorbar(biases, y_pos, xerr=b_ses, fmt="s", color=PALETTE["blue"], ecolor=PALETTE["blue"], capsize=2.5)
    ax.axvline(0.0, color=PALETTE["black"], ls=":", lw=0.9)
    ax.axvspan(-0.5, 0.5, color=PALETTE["grey"], alpha=0.12)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rob_labs, fontsize=7.5)
    ax.set_xlabel(r"$f\sigma_8$ bias / $\langle\sigma\rangle$")
    ax.set_title(r"(c) Scale cut & robustness ($N=10$)")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[fig] {out_path}", flush=True)


def make_fig_recon_boundary(exp2_path, out_path):
    d2 = _load(exp2_path)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), dpi=300)

    # Panel A: r(k)
    ax = axes[0]
    styles = [
        ("U-rad", "U-rad (ours)", PALETTE["blue"], "-o"),
        ("U-pp", "U-pp", PALETTE["sky"], "--s"),
        ("M-pp", "M-pp (B2)", PALETTE["amber"], "-.^"),
        ("B3-FFT", "B3 (FFT Zel.)", PALETTE["orange"], ":d"),
    ]
    for key, lab, col, fmt in styles:
        rk = d2["recon_rk"][key]
        ax.errorbar(rk["k"], rk["r_mean"], yerr=rk["r_se"], fmt=fmt, markersize=4.0,
                    color=col, lw=1.3, capsize=2.0, label=lab)
    ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Displacement cross-corr. $r(k)$")
    ax.set_ylim(0.35, 1.02)
    ax.legend(frameon=False, loc="lower left", fontsize=7.2)
    ax.set_title(r"(a) Scale-dependent $r(k)$")

    # Panel B: r(fu_rad) vs boundary distance and in holes
    ax = axes[1]
    bins = ["0-10", "10-20", "20-40", "40-80", "80-1000000000", "in_hole"]
    blabs = ["0–10", "10–20", "20–40", "40–80", ">80", "Hole"]
    xb = np.arange(len(bins))
    for key, lab, col, fmt in styles:
        vals = [d2["recon_boundary"][key][b]["r"] for b in bins if b in d2["recon_boundary"][key]]
        errs = [d2["recon_boundary"][key][b]["r_se"] for b in bins if b in d2["recon_boundary"][key]]
        ax.errorbar(xb[:len(vals)], vals, yerr=errs, fmt=fmt, markersize=4.0, color=col, lw=1.3, capsize=2.0, label=lab)
    ax.set_xticks(xb)
    ax.set_xticklabels(blabs, fontsize=6.6, rotation=20, ha="right")
    ax.set_xlabel(r"Boundary distance $[h^{-1}\mathrm{Mpc}]$")
    ax.set_ylabel(r"Radial velocity corr. $r(f u_{\rm rad})$")
    ax.set_ylim(0.45, 1.0)
    ax.set_title(r"(b) Boundary & hole accuracy")

    # Panel C: Posterior coverage of U-rad displacement draws (with mock-to-mock 1-sigma SE bars)
    ax = axes[2]
    present_bins = [b for b in bins if b in d2["recon_boundary"]["U-rad"]]
    cov68 = [d2["recon_boundary"]["U-rad"][b]["cov68"] for b in present_bins]
    cov95 = [d2["recon_boundary"]["U-rad"][b]["cov95"] for b in present_bins]
    se68 = [d2["recon_boundary"]["U-rad"][b].get("cov68_se", 0.0) for b in present_bins]
    se95 = [d2["recon_boundary"]["U-rad"][b].get("cov95_se", 0.0) for b in present_bins]
    x_c = np.arange(len(cov68))
    ax.bar(x_c - 0.17, cov68, width=0.34, color=PALETTE["blue"], alpha=0.85, label="68% CI")
    ax.bar(x_c + 0.17, cov95, width=0.34, color=PALETTE["green"], alpha=0.85, label="95% CI")
    if any(s > 0 for s in se68):
        ax.errorbar(x_c - 0.17, cov68, yerr=se68, fmt="none", ecolor=PALETTE["black"], capsize=2.0, lw=0.85)
        ax.errorbar(x_c + 0.17, cov95, yerr=se95, fmt="none", ecolor=PALETTE["black"], capsize=2.0, lw=0.85)
    ax.axhline(0.683, color=PALETTE["blue"], ls="--", lw=1.0)
    ax.axhline(0.954, color=PALETTE["green"], ls="--", lw=1.0)
    ax.set_xticks(x_c)
    ax.set_xticklabels(blabs[:len(cov68)], fontsize=6.6, rotation=20, ha="right")
    ax.set_xlabel(r"Boundary distance $[h^{-1}\mathrm{Mpc}]$")
    ax.set_ylabel(r"Empirical velocity coverage")
    ax.set_ylim(0.38, 1.08)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
              loc="upper right", ncol=2, fontsize=6.8, columnspacing=0.8)
    ax.set_title(r"(c) $f u_{\rm rad}$ posterior UQ coverage")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[fig] {out_path}", flush=True)


def make_fig_desi_lrg(exp5_path, out_path):
    d5 = _load(exp5_path)
    patches = list(d5["patches"].keys())
    pcols = [PALETTE["blue"], PALETTE["green"], PALETTE["amber"]]
    b_ric = int(d5.get("n_ric_shells", 1))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.25), dpi=300)

    # Panel A: 2D (bs8, fs8) posteriors across 3 disjoint DESI NGC patches + joint NUTS + Planck18
    ax = axes[0]
    for pname, col in zip(patches, pcols):
        uf = d5["patches"][pname]["unbinned_free"]
        mean = [uf["bs8"]["mean"], uf["fs8"]["mean"]]
        cov = np.asarray(uf["cov"])[np.ix_([1, 2], [1, 2])]
        _cov_ellipse(ax, mean, cov, nsig=1.515, edgecolor=col, facecolor=col, alpha=0.16, lw=1.2)
        _cov_ellipse(ax, mean, cov, nsig=1.515, edgecolor=col, facecolor="none", lw=1.3, label=f"{pname} (68%)")
        ax.scatter([mean[0]], [mean[1]], color=col, s=22, zorder=4)

    if "joint" in d5:
        jf = d5["joint"]["unbinned_free"]
        m_comb = [jf["bs8"]["mean"], jf["fs8"]["mean"]]
        cov_comb = np.asarray(jf["cov"])[np.ix_([1, 2], [1, 2])]
        comb_label = rf"Joint NUTS ($B={b_ric}$, 68/95%)"
    else:
        c_free = d5["consistency_free"]
        m_comb = [c_free["combined_mean"][1], c_free["combined_mean"][2]]
        cov_comb = np.asarray(c_free["combined_cov"])[np.ix_([1, 2], [1, 2])]
        comb_label = "Combined (unbinned)"
    _cov_ellipse(ax, m_comb, cov_comb, nsig=1.515, edgecolor=PALETTE["black"], facecolor="none", lw=1.8, ls="-",
                 label=comb_label)
    _cov_ellipse(ax, m_comb, cov_comb, nsig=2.447, edgecolor=PALETTE["black"], facecolor="none", lw=1.1, ls="--")
    ax.scatter([m_comb[0]], [m_comb[1]], color=PALETTE["black"], marker="x", s=34, lw=1.5, zorder=5)

    # Planck 2018 LCDM prediction band at mean z_eff
    z_mean = float(d5.get("joint", {}).get("z_eff_comb", np.mean([d5["patches"][p]["z_eff"] for p in patches])))
    fs8_planck = float(cosmo.growth_f(z_mean, 0.3153) * 0.8111 * cosmo.growth_D(z_mean, 0.3153))
    ax.axhline(fs8_planck, color=PALETTE["orange"], ls=":", lw=1.3,
               label=rf"Planck 2018 $\Lambda$CDM ($f\sigma_8={fs8_planck:.3f}$)")

    ax.set_xlabel(r"$b\sigma_8(z_{\rm eff})$")
    ax.set_ylabel(r"$f\sigma_8(z_{\rm eff})$")
    ax.set_xlim(0.76, 1.98)
    ax.set_ylim(0.05, 1.88)
    ax.legend(
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
        loc="upper left", fontsize=6.4, borderpad=0.28, labelspacing=0.26,
    )
    ax.set_title(rf"(a) DESI DR1 LRG NGC ($B={b_ric}$ RIC)")

    # Panel B: Forest plot of fs8 across patches, joint single-prior NUTS (B=12 & B=1), B1-Hartlap, and GR-fixed
    ax = axes[1]
    labels, means, stds, fcols, markers = [], [], [], [], []
    for pname, col in zip(patches, pcols):
        uf = d5["patches"][pname]["unbinned_free"]
        labels.append(f"{pname} ($B={b_ric}$)")
        means.append(uf["fs8"]["mean"])
        stds.append(uf["fs8"]["std"])
        fcols.append(col)
        markers.append("o")

    if "joint" in d5:
        jf = d5["joint"]["unbinned_free"]
        labels.append(rf"Joint free $f$ ($B={b_ric}$)")
        means.append(jf["fs8"]["mean"])
        stds.append(jf["fs8"]["std"])
        fcols.append(PALETTE["black"])
        markers.append("o")

        if "legacy_no_ric" in d5 and "joint" in d5["legacy_no_ric"]:
            jf1 = d5["legacy_no_ric"]["joint"]["unbinned_free"]
            labels.append(r"Joint free $f$ ($B=1$)")
            means.append(jf1["fs8"]["mean"])
            stds.append(jf1["fs8"]["std"])
            fcols.append(PALETTE["grey"])
            markers.append("s")

        jb1 = d5["joint"].get("b1_hartlap_free") or d5["joint"].get("b1_wick_free")
        jb1_lab = "B1-Hartlap (joint)" if "b1_hartlap_free" in d5["joint"] else "B1-Wick (joint)"
        labels.append(jb1_lab)
        means.append(jb1["fs8"]["mean"])
        stds.append(jb1["fs8"]["std"])
        fcols.append(PALETTE["purple"])
        markers.append("D")

        jgr = d5["joint"]["unbinned_gr"]
        labels.append(rf"Joint GR $f$ ($B={b_ric}$)")
        means.append(jgr["fs8"]["mean"])
        stds.append(jgr["fs8"]["std"])
        fcols.append(PALETTE["orange"])
        markers.append("o")
    else:
        c_free = d5["consistency_free"]
        labels.append("Combined (free $f$)")
        means.append(c_free["combined_mean"][2])
        stds.append(c_free["combined_std"][2])
        fcols.append(PALETTE["black"])
        markers.append("o")

    yp = np.arange(len(labels))[::-1]
    for y, m, s, col, mk in zip(yp, means, stds, fcols, markers):
        ax.errorbar(m, y, xerr=s, fmt=mk, color=col, ecolor=col, markersize=4.8, capsize=2.8, lw=1.45)
    ax.axvline(fs8_planck, color=PALETTE["orange"], ls=":", lw=1.3)
    ax.axvspan(fs8_planck - 0.015, fs8_planck + 0.015, color=PALETTE["orange"], alpha=0.14)
    ax.set_yticks(yp)
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.set_xlim(0.12, 1.38)
    ax.set_ylim(-0.65, len(labels) - 0.35)
    ax.set_xlabel(r"$f\sigma_8(z_{\rm eff})$")

    if "consistency_free_bs8_fs8" in d5 and "consistency_gr_bs8_fs8" in d5:
        cf = d5["consistency_free_bs8_fs8"]
        cg = d5["consistency_gr_bs8_fs8"]
        max_sig = max(
            pv["equiv_sigma"]
            for pair in cf["pairwise"].values()
            for pv in pair.values()
        )
        annot = (
            rf"Free $(b\sigma_8,f\sigma_8)$: $\chi^2={cf['chi2_restricted']['chi2']:.2f}/4\;(p={cf['chi2_restricted']['p_value']:.2f})$"
            "\n"
            rf"Max pairwise tension: ${max_sig:.2f}\sigma$"
            "\n"
            rf"GR $(b\sigma_8,f\sigma_8)$: $\chi^2={cg['chi2_restricted']['chi2']:.2f}/4\;(p={cg['chi2_restricted']['p_value']:.2f})$"
        )
    else:
        c_free = d5["consistency_free"]
        annot = (
            rf"Free $\chi^2/\mathrm{{dof}} = {c_free['chi2']:.2f}/{c_free['dof']}\;(p={c_free['p_value']:.2f})$"
            "\n"
            rf"GR $\chi^2/\mathrm{{dof}} = {d5['consistency_gr']['chi2']:.2f}/{d5['consistency_gr']['dof']}\;(p={d5['consistency_gr']['p_value']:.2f})$"
        )
    ax.text(
        0.97, 0.04, annot,
        transform=ax.transAxes, fontsize=6.4, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["grey"], lw=0.5, alpha=0.92),
    )
    ax.set_title(r"(b) Single-prior joint NUTS & consistency")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[fig] {out_path}", flush=True)


def make_fig_scaling(exp6_path, out_path):
    d6 = _load(exp6_path)
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.85), dpi=300)

    # Panel A: Accumulation time vs N_r (U-rad vs M-rad CIC)
    ax = axes[0]
    nr_rows = d6["nr_sweep"]
    nrs = np.array([r["N_r"] for r in nr_rows], dtype=float)
    tu = np.array([r["t_accum_urad_s"] for r in nr_rows], dtype=float)
    tm = np.array([r["t_accum_mrad_s"] for r in nr_rows], dtype=float)
    ax.loglog(nrs, tu, "-o", color=PALETTE["blue"], lw=1.4, markersize=4.5, label="U-rad (unbinned)")
    ax.loglog(nrs, tm, "--s", color=PALETTE["green"], lw=1.4, markersize=4.5, label="M-rad (CIC)")
    slope_nr = d6["power_law_fits"]["t_accum_vs_Nr"]["slope"]
    if slope_nr is not None:
        ax.text(0.05, 0.88, rf"$\propto N_r^{{{slope_nr:.2f}}}$", transform=ax.transAxes, fontsize=7.6, color=PALETTE["blue"])
    ax.set_xlabel(r"Random catalog size $N_r$")
    ax.set_ylabel(r"Moment accumulation time [s]")
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)
    ax.set_title(r"(a) Scaling vs. $N_r$ ($M=1622$)")

    # Panel B: Wall-clock setup & sampler time vs k_max (M, K)
    ax = axes[1]
    k_rows = d6["kmax_sweep"]
    ks = np.array([r["k_max"] for r in k_rows], dtype=float)
    tmom = np.array([r["t_moments_s"] for r in k_rows], dtype=float)
    tcheb = np.array([r["t_cheb_s"] for r in k_rows], dtype=float)
    tnuts = np.array([r["t_nuts_1chain_s"] for r in k_rows], dtype=float)
    timh = np.array([r["t_imh_s"] for r in k_rows], dtype=float)
    ax.semilogy(ks, tmom, "-o", color=PALETTE["blue"], lw=1.4, markersize=4.2, label="Moments")
    ax.semilogy(ks, tnuts, "-s", color=PALETTE["orange"], lw=1.4, markersize=4.2, label="NUTS (1 ch.)")
    ax.semilogy(ks, tcheb, "--^", color=PALETTE["green"], lw=1.3, markersize=4.2, label="Cheb-16")
    ax.semilogy(ks, timh, ":d", color=PALETTE["purple"], lw=1.3, markersize=4.2, label="IMH")
    ax.set_xlabel(r"$k_{\max}\;[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Wall-clock time [s]")
    ax.legend(frameon=False, loc="upper left", fontsize=6.7)
    ax.set_title(r"(b) Stage times vs. $k_{\max}$")

    # Panel C: Single likelihood & gradient evaluation time vs Slepian K + cubic extrapolation
    ax = axes[2]
    Ks = np.array([r["K"] for r in k_rows], dtype=float)
    tll = np.array([r["t_ll_ms"] for r in k_rows], dtype=float)
    tgr = np.array([r["t_grad_ms"] for r in k_rows], dtype=float)
    ax.loglog(Ks, tll, "-o", color=PALETTE["blue"], lw=1.4, markersize=4.5, label=r"$\ln p(\mathbf{z}\mid\theta)$")
    ax.loglog(Ks, tgr, "-s", color=PALETTE["orange"], lw=1.4, markersize=4.5, label=r"$\nabla\ln p$")
    ext = d6.get("extrapolation_kmax_020", {})
    if ext.get("K_est") and ext.get("t_ll_cubic_ms"):
        ax.loglog([Ks[-1], ext["K_est"]], [tll[-1], ext["t_ll_cubic_ms"]], "--", color=PALETTE["grey"], lw=1.0)
        ax.scatter([ext["K_est"]], [ext["t_ll_cubic_ms"]], marker="*", s=55, color=PALETTE["orange"], zorder=5,
                   label=r"$k_{\max}=0.20$ ($\mathcal{O}(K^3)$)")
    ax.set_xlabel(r"Slepian dimension $K$")
    ax.set_ylabel(r"Step time [ms]")
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)
    ax.set_title(r"(c) Per-step cost vs. $K$")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[fig] {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="outputs/lgcp_rsd")
    ap.add_argument("--outdir", default="paper_recon/figs")
    args = ap.parse_args()

    _configure_matplotlib()
    indir = Path(args.indir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if (indir / "exp1_selftest.json").exists():
        make_fig_slepian_spectrum(indir / "exp1_selftest.json", outdir / "fig_slepian_spectrum.pdf")
    if (indir / "exp3_sbc_selftest.json").exists() and (indir / "exp3_sbc_2lpt.json").exists():
        trunc_p = indir / "exp3_sbc_truncation.json"
        make_fig_sbc_ecdf(
            indir / "exp3_sbc_selftest.json", indir / "exp3_sbc_2lpt.json",
            outdir / "fig_sbc_ecdf.pdf", sbc_trunc_path=trunc_p if trunc_p.exists() else None,
        )
    if (indir / "exp2_fiducial_2lpt.json").exists() and (indir / "exp4_robustness.json").exists():
        make_fig_baselines_2x2(indir / "exp2_fiducial_2lpt.json", indir / "exp4_robustness.json", outdir / "fig_baselines_2x2.pdf")
    if (indir / "exp2_fiducial_2lpt.json").exists():
        make_fig_recon_boundary(indir / "exp2_fiducial_2lpt.json", outdir / "fig_recon_boundary.pdf")
    if (indir / "exp5_desi_lrg.json").exists():
        make_fig_desi_lrg(indir / "exp5_desi_lrg.json", outdir / "fig_desi_lrg.pdf")
    if (indir / "exp6_scaling.json").exists():
        make_fig_scaling(indir / "exp6_scaling.json", outdir / "fig_scaling.pdf")


if __name__ == "__main__":
    main()
