"""Tests for enter-twas v2.1.0 S-PrediXcan, covariance-aware aggregation, empirical competitive nulls, and LOGO."""

from __future__ import annotations

import unittest
import numpy as np

import enter_twas
from enter_twas.aggregation import aggregate_tissue_z, compute_trait_contrast
from enter_twas.empirical_genesets import (
    GeneRecord,
    SelectionState,
    empirical_competitive_test,
    evaluate_pathway_robustness,
)
from enter_twas.spredixcan import GWASSNP, ModelSNP, compute_spredixcan
from enter_twas.types import MissingSentinel


class TestEnterTwasV210(unittest.TestCase):
    def test_version_is_210(self) -> None:
        self.assertEqual(enter_twas.__version__, "3.1.0")

    def test_spredixcan_single_snp_raw_dosage_identity_e097_22(self) -> None:
        # E097-22: Single-SNP raw covariance must reduce to sign(w_1) * aligned_Z_1
        model = [ModelSNP("rs1", "A", "G", weight=0.35)]
        gwas = {"rs1": GWASSNP("rs1", "A", "G", z_score=4.2)}
        cov = np.array([[0.16]])  # sigma_1 = 0.4, != 1.0
        res = compute_spredixcan("GENE1", model, gwas, cov, ["rs1"], weight_scale="RAW_DOSAGE")
        self.assertAlmostEqual(float(res.z_score), 4.2, places=10)
        self.assertEqual(res.n_allele_aligned, 1)
        self.assertEqual(res.ld_audit_status, "PASS")

        # Swapped alleles flip sign cleanly
        gwas_swap = {"rs1": GWASSNP("rs1", "G", "A", z_score=4.2)}
        res_swap = compute_spredixcan("GENE1", model, gwas_swap, cov, ["rs1"], weight_scale="RAW_DOSAGE")
        self.assertAlmostEqual(float(res_swap.z_score), -4.2, places=10)

        # Passing raw dosage covariance (diag=0.16) to STANDARDIZED mode must fail closed
        res_bad = compute_spredixcan("GENE1", model, gwas, cov, ["rs1"], weight_scale="STANDARDIZED")
        self.assertIsInstance(res_bad.z_score, MissingSentinel)

    def test_cross_tissue_aggregation_no_sqrt_t_inflation_e097_21(self) -> None:
        # E097-21: 5 identical tissue models (C = 11^T) -> Z_meta == Z_1 and T_eff == 1.0
        zs = [3.5, 3.5, 3.5, 3.5, 3.5]
        cov_ident = np.ones((5, 5), dtype=float)
        res = aggregate_tissue_z(zs, cov_ident, method="correlated_stouffer")
        self.assertAlmostEqual(float(res.z_meta), 3.5, places=10)
        self.assertAlmostEqual(float(res.effective_n_tissues), 1.0, places=10)

        # Independent tissues (C = I) -> Z_meta = 3.5 * sqrt(5), T_eff = 5.0
        res_ind = aggregate_tissue_z(zs, np.eye(5), method="correlated_stouffer")
        self.assertAlmostEqual(float(res_ind.z_meta), 3.5 * np.sqrt(5.0), places=10)
        self.assertAlmostEqual(float(res_ind.effective_n_tissues), 5.0, places=10)

    def test_trait_contrast_covariance_and_descriptive_fallback(self) -> None:
        res_obs = {"LDL": -4.0, "logTG": 4.0}
        contrast = {"LDL": -1.0, "logTG": 1.0}
        # Without covariance -> explicitly DESCRIPTIVE_ONLY, inferential=False
        desc = compute_trait_contrast(res_obs, contrast, covariance=None)
        self.assertFalse(desc.inferential)
        self.assertEqual(desc.state, "DESCRIPTIVE_ONLY")
        self.assertIsInstance(desc.adjusted_z, MissingSentinel)
        self.assertAlmostEqual(float(desc.raw_contrast), 8.0, places=10)

        # With positive correlation rho=0.5 -> denom = sqrt(2 - 2*0.5) = 1.0 -> Z = 8.0
        cov = np.array([[1.0, 0.5], [0.5, 1.0]])
        adj = compute_trait_contrast(res_obs, contrast, covariance=cov)
        self.assertTrue(adj.inferential)
        self.assertAlmostEqual(float(adj.adjusted_z), 8.0, places=10)
        self.assertTrue(adj.strict_quadrant_match)

    def test_empirical_competitive_null_rejects_synthetic_and_flags_circularity(self) -> None:
        # E097-04: Synthetic background rejected
        synth_uni = [
            GeneRecord(f"G{i}", float(i * 0.1), f"B{i}", {"gene_length": 1000.0}, origin="SYNTHETIC")
            for i in range(20)
        ]
        with self.assertRaises(ValueError):
            empirical_competitive_test(["G0", "G1"], synth_uni)

        # Real empirical universe
        rng = np.random.default_rng(42)
        emp_uni = [
            GeneRecord(
                f"G{i}",
                float(3.5 if i < 5 else rng.normal(0.0, 1.0)),
                f"BLK{i}",
                {"gene_length": float(1000 + 10 * i), "cis_snp_count": float(20 + i), "ld_score": float(5 + 0.2 * i)},
                origin="EMPIRICAL_DERIVED",
            )
            for i in range(60)
        ]
        # E097-05: Selection circularity without selection_policy in null
        circ = empirical_competitive_test(
            ["G0", "G1", "G2", "G3", "G4"],
            emp_uni,
            already_selected_on_same_data=True,
        )
        self.assertEqual(circ.selection_state, SelectionState.POST_SELECTION_UNCORRECTED)
        self.assertIsInstance(circ.empirical_p, MissingSentinel)

        # Valid empirical matched competitive test
        valid = empirical_competitive_test(
            ["G0", "G1", "G2", "G3", "G4"],
            emp_uni,
            n_permutations=200,
            seed=7,
        )
        self.assertLess(float(valid.empirical_p), 0.05)
        self.assertEqual(valid.n_observed, 5)

    def test_pathway_robustness_surfaces_reversed_out_of_set_direction(self) -> None:
        disc = {"CACNA1D": 4.2, "CACNA1C": 3.8, "CACNB2": 3.5, "CACNA1I": 3.1}
        oos_rev = {"KCC2": -3.2, "SLC12A5": -2.5}
        res = evaluate_pathway_robustness(disc, out_of_set_scores=oos_rev)
        self.assertTrue(res.logo_stable)
        self.assertFalse(res.out_of_set_direction_replicated)
        self.assertTrue(res.out_of_set_direction_reversed)
        self.assertEqual(res.selection_state, SelectionState.HELD_OUT_GENES)
        self.assertFalse(res.independent_replication_supported)


if __name__ == "__main__":
    unittest.main()
