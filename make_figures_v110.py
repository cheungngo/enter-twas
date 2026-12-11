#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI figures for Enter-TWAS v1.1.0 directly from archived Gate A-D JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "results" / "figures_v110"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    ax.text(
        5.25, 4.12,
        "Enter-TWAS v1.1.0: Six-Stage Auditable, Zero-Imputation Multi-Omic Pipeline",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#112233",
    )
    ax.text(
        5.25, 3.80,
        "Standing Runtime Invariants:  BAR_INCREMENT = 0   |   MissingSentinel (bot_MISS != 0.0) + AST Guard   |   Atomic SHA-256 Ledger",
        ha="center", va="center", fontsize=8.8, color="#335577",
    )

    stages = [
        ("Stage 1: Weights", "Huber-Voronoi IRLS+FISTA\ncKDTree clipped Voronoi\nGrouped CV & O(p^3) DENTIST", "#1f4e79"),
        ("Stage 2: LD Audit", "Operator-norm ||dR||_2/lmin\nAllele-swap detector\nACAT p_max=0.999 & Weyl", "#2b6cb0"),
        ("Stage 3: Cascade", "Variant/allele aligned\nExpected mQTL/eQTL/pQTL\nExact 2^k & REML+HKSJ", "#2f855a"),
        ("Stage 4: Fine-Map", "BH Level-1 block screen\nGroup-prior EM SuSiE-RSS\nV_l->0 pruning & Omega LD", "#b7791f"),
        ("Stage 5: Ancestry", "Unclipped deattenuated r\nBlock-jackknife 95% CI\nSigned Log-BM & wedge guard", "#9b2c2c"),
        ("Stage 6: Ledger", "Single GW-BH H1 gate\nH2_FINEMAPPED vs COLOC\nOrthogonal H3 & RunConfig", "#4a5568"),
    ]

    xs = [0.25, 1.95, 3.65, 5.35, 7.05, 8.75]
    for i, (title, body, col) in enumerate(stages):
        x = xs[i]
        rect = patches.FancyBboxPatch(
            (x, 1.45), 1.50, 2.00,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            linewidth=1.3, edgecolor=col, facecolor="#f8fafc",
        )
        ax.add_patch(rect)
        hdr = patches.FancyBboxPatch(
            (x, 3.00), 1.50, 0.45,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=0, facecolor=col,
        )
        ax.add_patch(hdr)
        ax.text(x + 0.75, 3.22, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color="white")
        ax.text(x + 0.75, 2.22, body, ha="center", va="center", fontsize=7.3, color="#1a202c", linespacing=1.35)
        if i < len(stages) - 1:
            ax.annotate(
                "", xy=(xs[i + 1] - 0.03, 2.45), xytext=(x + 1.53, 2.45),
                arrowprops=dict(arrowstyle="->", color="#4a5568", lw=1.4),
            )

    # Bottom governance bar
    gov = patches.FancyBboxPatch(
        (0.25, 0.25), 10.00, 0.88,
        boxstyle="round,pad=0.05,rounding_size=0.08",
        linewidth=1.1, edgecolor="#2d3748", facecolor="#edf2f7",
    )
    ax.add_patch(gov)
    ax.text(
        5.25, 0.85,
        "Auxiliary & Governance Modules:  io.py (Harmonized PredictDB/FUSION/LD)  |  genesets.py (LD-Aware Competitive GLS)  |  ast_guard.py",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1a202c",
    )
    ax.text(
        5.25, 0.48,
        "Outputs: byte-identical ledger.json, ledger_genes.csv, DEVIATIONS.md, MASTER_summary.txt, input-hashed cache_manifest.json (verified under python -O)",
        ha="center", va="center", fontsize=7.8, color="#2d3748",
    )

    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / "fig1_architecture_v110.png", dpi=300)
    plt.close(fig)


def make_fig2_gate_ab() -> None:
    ga = json.loads((ROOT / "results/gate_a_v110/gate_a_stress_summary.json").read_text())
    gb = json.loads((ROOT / "results/gate_b_v110/gate_b_competitor_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6))

    # Panel A: R1 Outlier Weights L2 Error & Test Spearman r
    r1 = ga["regimes"]["R1_Outlier_Weights"]
    ax = axes[0]
    x = np.arange(2)
    w = 0.35
    b1 = ax.bar(x - w / 2, [r1["ols_ridge_mean_l2"], r1["huber_mean_l2"]], w, color=["#a0aec0", "#1f4e79"], label="Weight L2 Error")
    ax.set_xticks(x)
    ax.set_xticklabels(["OLS/Ridge", "Huber-Voronoi"])
    ax.set_ylabel("Mean Weight L2 Error (lower is better)")
    ax.set_title("A. Gate A (R1): 8% Outlier Stress")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(r1["ols_ridge_mean_l2"], r1["huber_mean_l2"]) * 1.25)
    ax.text(0.5, 0.88, f"L2 reduction: {r1['l2_error_reduction_pct']:.1f}%\nTest rho: {r1['ols_ridge_test_spearman_r']:.2f} -> {r1['huber_test_spearman_r']:.2f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="#f0f4f8", ec="#cbd5e0"))

    # Panel B: R3 SNP-Only Pleiotropy PIP Separation
    r3 = ga["regimes"]["R3_SNP_Only_Pleiotropy"]
    ax = axes[1]
    vals = [r3["mean_tagged_gene_pip"], r3["mean_max_snp_pip"], r3["spurious_gene_pip80_rate"]]
    cols = ["#2b6cb0", "#2f855a", "#c53030"]
    bars = ax.bar(["Tagged Gene\nMean PIP", "Causal SNP\nMean PIP", "Spurious Gene\nPIP>=0.80"], vals, color=cols, width=0.55)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Probability / Rate")
    ax.set_title("B. Gate A (R3): SNP-Only Pleiotropy")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel C: Gate B Competitor Family Power vs FDR
    ax = axes[2]
    m_order = [
        ("Enter_TWAS_v1.1.0_H2", "Enter-TWAS\nv1.1.0 (H2)"),
        ("cTWAS_style_OLS_JointSuSiE_PIP80", "cTWAS-style\nOLS SuSiE"),
        ("Marginal_TWAS_BH05", "Marginal\nTWAS BH"),
        ("Marginal_TWAS_Bonferroni", "Marginal\nBonferroni"),
    ]
    powers = [gb["methods"][k]["power"] for k, _ in m_order]
    fdrs = [gb["methods"][k]["fdr"] for k, _ in m_order]
    x = np.arange(len(m_order))
    w = 0.36
    p_bars = ax.bar(x - w / 2, powers, w, color="#1f4e79", label="Power")
    f_bars = ax.bar(x + w / 2, fdrs, w, color="#c53030", label="FDR")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in m_order], fontsize=8)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Rate")
    ax.set_title("C. Gate B: Competitor Suite")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    for b in list(p_bars) + list(f_bars):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.025, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig2_gate_ab_benchmarks_v110.png", dpi=300)
    plt.close(fig)


def make_fig3_gate_c() -> None:
    gc = json.loads((ROOT / "results/gate_c_v110/gate_c_cohort_summary.json").read_text())
    traits = gc["empirical_variance_attenuation_lambda_gc"]["traits"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Empirical lambda_GC variance attenuation across 9 polygenic traits
    ax = axes[0]
    names = [t["trait"] for t in traits]
    raw = [t["raw_lambda_gc"] for t in traits]
    post = [t["post_frame_perturb_lambda_gc"] for t in traits]
    y = np.arange(len(names))
    h = 0.36
    ax.barh(y + h / 2, raw, h, color="#a0aec0", label="Raw Pathway lambda_GC")
    ax.barh(y - h / 2, post, h, color="#1f4e79", label="Post Frame-Perturb lambda_GC")
    ax.axvline(1.0, color="#c53030", ls="--", lw=1.0, label="Reference = 1.0")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Empirical Median chi^2 / 0.4549 (Polygenic Signal + Correlation)")
    ax.set_title("A. Gate C (086S v2): Empirical Variance Attenuation")
    ax.legend(frameon=False, loc="lower right", fontsize=8)

    # Panel B: Top-25 Pan-Psychiatric Ageing Genes LD Partition & KEGG_LTP_ALL Replication
    ax = axes[1]
    ldp = gc["top25_pan_psychiatric_ageing_genes_ld_partition"]
    cats = ["Independent\nLoci (14)", "CHR3P21\nLD Block (7)", "MHC 6p21\nBlock (4)"]
    cnts = [ldp["independent_loci"], ldp["chr3p21_ld_block"], ldp["mhc_6p21"]]
    bars = ax.bar(cats, cnts, color=["#2f855a", "#b7791f", "#9b2c2c"], width=0.55)
    ax.set_ylabel("Gene Count (Top 25)")
    ax.set_ylim(0, 17.5)
    ax.set_title("B. LD-Block Partition & Top Pathway Unit")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, str(int(b.get_height())), ha="center", va="bottom", fontsize=9, fontweight="bold")
    tp = gc["pathway_tower_cut"]["top_pathway"]
    ax.text(
        0.5, 0.94,
        f"Top pathway-block SuSiE unit: {tp['pathway']}\n"
        f"Pathway PIP = {tp['pathway_block_susie_pip']:.4f} | Z_m2 = +{tp['z_m2']:.2f}\n"
        f"EAS Z = +{tp['cross_cohort_replication']['SCZ2026_EAS_z']:.2f}* | TRS Z = +{tp['cross_cohort_replication']['SCZ_TRS_z']:.2f}\n"
        f"(*EUR-derived weights caveat)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", fc="#f7fafc", ec="#cbd5e0"),
    )

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig3_gate_c_086s_v110.png", dpi=300)
    plt.close(fig)


def make_fig4_gate_d() -> None:
    gd = json.loads((ROOT / "results/gate_d_v110/gate_d_ablation_summary.json").read_text())
    ab = gd["ablations"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    keys = [
        ("Full_Enter_TWAS_v1.1.0", "Full\nv1.1.0"),
        ("Ablate_Huber_Use_OLS", "No Huber\n(OLS)"),
        ("Ablate_GroupPriorEM", "No Group\nPrior EM"),
        ("Ablate_LDAudit_NoShrink", "No LD\nShrink"),
        ("Ablate_DualLedger_RawPIP80", "Raw PIP\n(No Ledger)"),
    ]
    x = np.arange(len(keys))
    powers = [ab[k]["power"] for k, _ in keys]
    briers = [ab[k]["pip_brier"] for k, _ in keys]

    ax = axes[0]
    bars = ax.bar(x, powers, color=["#1f4e79", "#c53030", "#2b6cb0", "#4a5568", "#718096"], width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in keys], fontsize=8.2)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("True-Gene Discovery Power (FDR = 0.000)")
    ax.set_title("A. Gate D: End-to-End Ablation Power")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.025, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax = axes[1]
    bars2 = ax.bar(x, briers, color=["#1f4e79", "#c53030", "#2b6cb0", "#4a5568", "#718096"], width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in keys], fontsize=8.2)
    ax.set_ylim(0, max(briers) * 1.25)
    ax.set_ylabel("Fitted-Block PIP Brier Score (lower is better)")
    ax.set_title("B. Gate D: PIP Calibration (Brier Score)")
    for b in bars2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig4_gate_d_ablation_v110.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_gate_ab()
    make_fig3_gate_c()
    make_fig4_gate_d()
    print("Generated 4 300-DPI figures in", FIG_DIR)
