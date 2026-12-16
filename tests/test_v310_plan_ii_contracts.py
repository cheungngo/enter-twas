"""Plan I (TW-1..TW-4) & Plan II (TW-5..TW-12) contract tests for enter-twas v3.1.0."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

import enter_twas
from enter_twas._compat import MIN_ENTER_CORE_VERSION
from enter_twas.plan_ii_contracts import (
    MarginalQTLStatistics,
    SampleSizeContract,
    SampleSizeKind,
    UncertaintyOrigin,
    align_alleles_palindromic,
    audit_joint_gene_snp_identifiability,
    load_prediction_db_weights,
    select_eligible_instruments,
)


class TestEnterTWASv310PlanII(unittest.TestCase):
    def test_tw1_tw5_prediction_weights_no_synthetic_se_or_f16(self) -> None:
        ws = load_prediction_db_weights(
            [{"rsid": "rs1", "weight": 0.4}, {"rsid": "rs2", "weight": -0.2}],
            gene_id="SPINK5",
            tissue="GTEx_Whole_Blood",
        )
        self.assertIsNone(ws.records[0].se)
        self.assertEqual(ws.records[0].uncertainty_origin, UncertaintyOrigin.UNAVAILABLE)
        with self.assertRaises(TypeError):
            ws.compute_mr_f_statistic()

    def test_tw6_no_silent_fallback_below_threshold(self) -> None:
        qtl = MarginalQTLStatistics("FLG", "Skin", ("rs1",), (0.05,), (0.03,))  # F = 2.78 < 10
        inst = select_eligible_instruments(qtl, min_f=10.0)
        self.assertEqual(inst.status, "NO_ELIGIBLE_INSTRUMENT")
        self.assertEqual(len(inst.rsids), 0)

    def test_tw2_palindromic_harmonisation_drop_counts(self) -> None:
        summary = align_alleles_palindromic([
            {"rsid": "rs1", "ea1": "A", "oa1": "G", "ea2": "A", "oa2": "G"},
            {"rsid": "rs2", "ea1": "A", "oa1": "G", "ea2": "G", "oa2": "A"},
            {"rsid": "rs3", "ea1": "A", "oa1": "T", "ea2": "A", "oa2": "T", "eaf1": 0.49, "eaf2": 0.50},
            {"rsid": "rs4", "ea1": "A", "oa1": "T", "ea2": "A", "oa2": "T", "eaf1": None, "eaf2": 0.10},
            {"rsid": "rs5", "ea1": "A", "oa1": "C", "ea2": "A", "oa2": "G"},
        ])
        self.assertEqual(summary.n_aligned, 2)
        self.assertEqual(summary.aligned_signs, (1.0, -1.0))
        self.assertEqual(summary.n_palindromic_ambiguous, 2)
        self.assertEqual(summary.n_missing_freq_palindromic, 1)
        self.assertEqual(summary.n_allele_mismatch, 1)

    def test_tw10_tw12_sample_size_and_joint_design_identifiability(self) -> None:
        ss = SampleSizeContract(453733, SampleSizeKind.N_EFFECTIVE, "FinnGen R12 effective N", verified_case_control_split=False)
        self.assertEqual(ss.kind, SampleSizeKind.N_EFFECTIVE)

        rng = np.random.default_rng(7)
        snps = rng.normal(size=(100, 3))
        pred_gene = 0.5 * snps[:, 0] - 0.3 * snps[:, 1]  # exact linear combination!
        X_joint = np.column_stack([snps, pred_gene])
        rep = audit_joint_gene_snp_identifiability(X_joint)
        self.assertEqual(rep.nullspace_dimension, 1)
        self.assertEqual(rep.status, "ASSOCIATION_IDENTIFIED_ATTRIBUTION_UNIDENTIFIABLE")

    def test_tw3_tw4_compat_floor_and_metadata_v310(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(enter_twas.__version__, "3.1.0")
        self.assertEqual(enter_twas.BAR_INCREMENT, 0)
        self.assertEqual(MIN_ENTER_CORE_VERSION, "2.1.0")
        self.assertTrue((root / "compatibility.toml").exists())
        self.assertTrue((root / ".github" / "workflows" / "ci.yml").exists())
        self.assertIn("3.1.0", (root / "README.md").read_text(encoding="utf-8"))
        self.assertIn("3.1.0", (root / "CITATION.cff").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
