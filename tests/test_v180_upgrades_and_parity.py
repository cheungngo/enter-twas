"""Unit tests for enter-twas v1.8.0 upgrades and enter-core/enter-coloc parity."""

from __future__ import annotations

from pathlib import Path
import numpy as np

import enter_twas
from enter_twas.genesets import evaluate_sets_logo_oos
from enter_twas.io import bounded_discover_caches, load_z_enter_twas_matrix
from enter_twas.ld_audit import evaluate_matched_pair_ld_decoupling
from enter_twas.smr_coloc import escalate_locus_to_enter_coloc, stratify_hyprcoloc_anchor_tier


def test_version_180() -> None:
    assert enter_twas.__version__ == "1.8.0"


def test_load_z_enter_twas_matrix_handles_missing_sentinel(tmp_path: Path) -> None:
    f = tmp_path / "Brain_Cortex_LDL.csv"
    f.write_text("gene,Z\nCACNA1D,4.2\nGABBR1,MissingSentinel('NO_OVERLAP_SNPS')\n", encoding="utf-8")
    tiny = tmp_path / "empty.csv"
    tiny.write_text("a,b\n", encoding="utf-8")

    mat, meta = load_z_enter_twas_matrix(tmp_path)
    assert meta["n_files"] == 1
    assert "CACNA1D" in mat.index
    assert "GABBR1" not in mat.index

    hits = bounded_discover_caches(tmp_path, ["*.csv"], max_depth=2)
    assert len(hits) == 2


def test_matched_pair_ld_decoupling_and_mhc_quarantine() -> None:
    ld_eur = np.array([[1.0, 0.9], [0.9, 1.0]])
    ld_afr = np.array([[1.0, 0.2], [0.2, 1.0]])
    res = evaluate_matched_pair_ld_decoupling(
        ld_by_ancestry={"EUR": ld_eur, "AFR": ld_afr},
        snp_ids=["rs1", "rs2"],
        snp_a="rs1",
        snp_b="rs2",
        eps_op=0.33,
    )
    assert res.classification == "HIGH_AFR_DECOUPLING"
    assert not res.quarantined

    res_mhc = evaluate_matched_pair_ld_decoupling(
        ld_by_ancestry={"EUR": ld_eur, "AFR": ld_afr},
        snp_ids=["rs1", "rs2"],
        snp_a="rs1",
        snp_b="rs2",
        eps_op=0.66,
        is_mhc=True,
    )
    assert res_mhc.classification == "MHC_EPS_OP_QUARANTINED"
    assert res_mhc.quarantined


def test_stratify_hyprcoloc_and_enter_coloc_escalation() -> None:
    n = 25
    se = np.full(n, 0.05)
    b_scz = np.zeros(n)
    b_ldl = np.zeros(n)
    b_scz[4] = 0.42
    b_ldl[4] = 0.45

    st = stratify_hyprcoloc_anchor_tier(
        {"SCZ": b_scz, "LDL": b_ldl},
        {"SCZ": se, "LDL": se},
        anchor_trait="SCZ",
    )
    assert st["tier"] == "H2_CERTIFIED_ANCHOR_TRAIT"

    esc = escalate_locus_to_enter_coloc(
        locus_id="3p21.1_CACNA1D",
        betas_by_trait={"SCZ": b_scz, "LDL": b_ldl},
        ses_by_trait={"SCZ": se, "LDL": se},
        anchor_trait="SCZ",
    )
    assert esc["coloc_stratified"]["tier"] == "H2_CERTIFIED_ANCHOR_TRAIT"


def test_evaluate_sets_logo_oos_separates_tier_a_and_fail() -> None:
    gz = {
        "CACNA1D": 4.0, "CACNA1C": 3.5, "CACNB2": 2.8, "RYR2": 2.4,
        "SLC12A5": 4.2, "KCC1": -3.0, "KCC3": -2.8, "KCC4": -2.5,
    }
    sets = {
        "Calcium": ["CACNA1D", "CACNA1C", "CACNB2", "RYR2"],
        "KCC2_Chloride": ["SLC12A5", "KCC1", "KCC3", "KCC4"],
    }
    res = {r.set_name: r for r in evaluate_sets_logo_oos(gene_z=gz, gene_sets=sets, discovery_anchors={"CACNA1D", "CACNA1C", "SLC12A5"})}
    assert res["Calcium"].tier == "TIER_A_POLYGENIC_AXIS"
    assert res["KCC2_Chloride"].tier == "FAIL_NOT_PROMOTED"
