#!/usr/bin/env python3
"""Public Zero-Download Reproducible Locus Fixture (v1.1.0) using harmonized run_from_files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from enter_twas import EnterTWASPipeline, atomic_write_text


def main() -> int:
    rng = np.random.default_rng(20260413)
    fix_dir = ROOT / "fixtures" / "public_locus_fixture"
    out_dir = ROOT / "results" / "public_fixture_v110"
    fix_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    p = 15
    idx = np.arange(p)
    R = 0.72 ** np.abs(idx[:, None] - idx[None, :])
    R = 0.5 * (R + R.T)
    snps = [f"rs1000{i+1:02d}" for i in range(p)]

    ref_df = pd.DataFrame({
        "SNP": snps,
        "A1": ["A"] * p,
        "A2": ["G"] * p,
        "EAF": np.linspace(0.15, 0.42, p).round(3),
    })

    # True causal gene MAPK3_LOCUS on SNPs 0..5, bystander BYS_LOCUS on SNPs 9..14
    w_causal = np.zeros(p)
    w_causal[:6] = [0.65, 0.50, 0.40, 0.30, 0.20, 0.10]
    w_causal /= np.sqrt(float(w_causal @ R @ w_causal))
    z_gwas = R @ (w_causal * 8.0) + rng.multivariate_normal(np.zeros(p), R)

    gwas_df = pd.DataFrame({
        "SNP": snps,
        "A1": ["A"] * p,
        "A2": ["G"] * p,
        "EAF": ref_df["EAF"],
        "Z": z_gwas.round(6),
    })
    # Include a swapped-allele eQTL DataFrame to exercise I1 harmonization end-to-end
    eqtl_causal_df = pd.DataFrame({
        "SNP": snps,
        "A1": ["G"] * p,  # swapped relative to ref A/G!
        "A2": ["A"] * p,
        "Z": (-R @ (w_causal * 6.5)).round(6),
    })
    w_bys = np.zeros(p)
    w_bys[9:15] = [0.55, 0.45, 0.35, 0.25, 0.15, 0.10]
    eqtl_bys_df = pd.DataFrame({
        "SNP": snps,
        "A1": ["A"] * p,
        "A2": ["G"] * p,
        "Z": (R @ (w_bys * 5.0)).round(6),
    })

    ref_p = fix_dir / "ref_snps.tsv"
    gwas_p = fix_dir / "gwas_sumstats.tsv"
    ld_p = fix_dir / "ld_matrix.npy"
    ref_df.to_csv(ref_p, sep="\t", index=False)
    gwas_df.to_csv(gwas_p, sep="\t", index=False)
    np.save(ld_p, R)

    pipe = EnterTWASPipeline()
    out = pipe.run_from_files(
        gwas_path=gwas_p,
        ref_snps_path=ref_p,
        ld_matrix_path=ld_p,
        eqtl_by_gene={"MAPK3_LOCUS": eqtl_causal_df, "BYS_LOCUS": eqtl_bys_df},
        n_ref=503,
        n_eqtl=420,
        block_id="CHR16P11_FIXTURE",
        output_dir=str(out_dir),
        study_name="Enter-TWAS-v1.1.0-Public-Fixture",
    )
    print(f"[Public Fixture v1.1.0] Exported {len(out.ledger_records)} genes -> {out_dir}")
    for r in out.ledger_records:
        print(f"  {r.gene_id:14s} | tier={r.tier.value:16s} | Z={r.twas_z} | PIP={r.pip} | F={r.f_stat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
