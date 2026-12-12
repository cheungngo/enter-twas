"""Regression tests for enter-twas v1.5.0 upgrades:
- Z_KRIGING_ONLY non-zero variance inflation bugfix
- Leave-one-out conditional kriging single-SNP allele-swap detection
- n_ref-aware Marchenko-Pastur eigenvalue floor in estimate_kriging_mismatch
- Low-rank O(m * n_ref) factorized SuSiE-RSS parity & speed
- Native sparse SMR + HEIDI + Wakefield coloc.abf + tier promotion
- Cross-repo MissingReason & CNS UBERON harmonization
- Upgraded ast_guard (BAR_INCREMENT mutation, allowlist, .ipynb)
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from enter_twas import (
    BAR_INCREMENT,
    BiologicalCone,
    DualLedgerExporter,
    FramePerturbLDMonitor,
    LDBlockInput,
    LedgerTier,
    MissingReason,
    MissingSentinel,
    RunConfig,
    TowerCutJointSuSiE,
    __version__,
    audit_package_ast,
    classify_smr_coloc_tier,
    compute_coloc_abf,
    compute_smr_heidi_sparse,
    fit_low_rank_susie_rss,
    is_missing,
    scan_file_for_silent_coercions,
)


class TestV150Upgrades(unittest.TestCase):
    def test_version_and_default_alignment(self) -> None:
        self.assertEqual(__version__, "1.5.0")
        cfg = RunConfig()
        self.assertEqual(cfg.package_version, "1.5.0")
        fm = TowerCutJointSuSiE()
        self.assertEqual(fm.cs_coverage, cfg.cs_coverage)
        exp = DualLedgerExporter()
        self.assertEqual(exp.require_cs_purity_for_h2, cfg.require_cs_purity_for_h2)

    def test_z_kriging_only_variance_inflation_nonzero_and_single_swap_detected(self) -> None:
        rng = np.random.default_rng(42)
        p = 20
        X = rng.normal(size=(500, p))
        X[:, 1] = 0.92 * X[:, 0] + np.sqrt(1.0 - 0.92 ** 2) * rng.normal(size=500)
        R = np.corrcoef(X, rowvar=False)
        z = rng.normal(size=p)
        z[0] = 6.5
        z[1] = -6.5  # single localized allele swap
        W = np.zeros((p, 1))
        W[0, 0] = 1.0
        blk = LDBlockInput(block_id="swap_blk", z_gwas=z, ld_ref=R, grex_weights=W, gene_ids=["G1"], n_ref=500)
        res = TowerCutJointSuSiE().run_genome_wide([blk])[0]
        self.assertEqual(res.ld_audit_mode, "Z_KRIGING_ONLY")
        self.assertTrue(res.ld_variance_inflation_applied)
        self.assertGreater(res.ld_inflation_factor, 0.0)
        self.assertTrue(len(res.ld_kriging_outliers) >= 1)
        self.assertTrue(0 in res.ld_kriging_outliers or 1 in res.ld_kriging_outliers)

    def test_mp_floor_prevents_finite_sample_null_blowup(self) -> None:
        rng = np.random.default_rng(7)
        n_ref, p = 100, 40
        X = rng.normal(size=(n_ref, p))
        R = np.corrcoef(X, rowvar=False)
        # Draw null z ~ N(0, R_true=I) with slight finite-sample mismatch
        z = rng.normal(size=p)
        k_mp = FramePerturbLDMonitor.estimate_kriging_mismatch(z, R, n_ref=n_ref)
        self.assertFalse(is_missing(k_mp))
        self.assertLess(float(k_mp), 5.0)

    def test_low_rank_susie_rss_accuracy_and_geno_ref_block(self) -> None:
        rng = np.random.default_rng(123)
        n_ref, m = 250, 300
        X = rng.normal(size=(n_ref, m))
        Xc = X - X.mean(axis=0, keepdims=True)
        Xu = Xc / np.linalg.norm(Xc, axis=0, keepdims=True)
        # True causal effect at SNP 42
        beta_true = np.zeros(m)
        beta_true[42] = 6.0
        z = (Xu.T @ (Xu @ beta_true)) + rng.normal(scale=0.5, size=m)
        res = fit_low_rank_susie_rss(z, Xu, L=5, cs_coverage=0.95, cs_min_purity=0.50)
        pips = res["pips"]
        self.assertGreater(float(pips[42]), 0.90)
        self.assertTrue(len(res["credible_sets"]) >= 1)
        self.assertIn(42, res["credible_sets"][0]["indices"])

        # Also test LDBlockInput with geno_ref (ld_ref=None)
        W = np.zeros((20, 1))
        W[0, 0] = 1.0
        blk = LDBlockInput(
            block_id="geno_blk",
            z_gwas=z[:20],
            ld_ref=None,  # type: ignore[arg-type]
            grex_weights=W,
            gene_ids=["G_GENO"],
            n_ref=n_ref,
            geno_ref=X[:, :20],
        )
        R_built = blk.get_ld_ref()
        self.assertEqual(R_built.shape, (20, 20))
        self.assertAlmostEqual(float(R_built[0, 0]), 1.0, places=6)

    def test_smr_heidi_coloc_and_tier_promotion(self) -> None:
        rng = np.random.default_rng(99)
        n_ref, m = 300, 60
        X = rng.normal(size=(n_ref, m))
        # Create correlated block around SNP 5
        for j in range(6, 20):
            X[:, j] = 0.65 * X[:, 5] + np.sqrt(1.0 - 0.65 ** 2) * rng.normal(size=n_ref)
        Xc = X - X.mean(axis=0, keepdims=True)
        Xu = Xc / np.linalg.norm(Xc, axis=0, keepdims=True)
        r_vec = Xu.T @ Xu[:, 5]
        # Shared causal signal at SNP 5: b_eqtl ~ 0.5 * r, b_gwas ~ -0.15 * r
        se_e = np.full(m, 0.05)
        se_g = np.full(m, 0.02)
        b_e = 0.50 * r_vec + rng.normal(scale=0.01, size=m)
        b_g = -0.15 * r_vec + rng.normal(scale=0.004, size=m)

        smr = compute_smr_heidi_sparse(b_e, se_e, b_g, se_g, Xu)
        col = compute_coloc_abf(b_e, se_e, b_g, se_g)
        self.assertFalse(is_missing(smr["f_stat"]))
        self.assertGreater(float(smr["f_stat"]), 50.0)
        self.assertGreaterEqual(smr["n_heidi"], 3)
        self.assertFalse(is_missing(smr["p_heidi"]))
        self.assertGreater(float(smr["p_heidi"]), 0.05)
        self.assertGreater(float(col["pp_h4"]), 0.80)

        tier_fm, flags_fm = classify_smr_coloc_tier(
            p_smr_fdr=0.005,
            f_stat=smr["f_stat"],
            p_heidi=smr["p_heidi"],
            n_heidi=smr["n_heidi"],
            pp_h4=col["pp_h4"],
            susie_pip=0.02,
        )
        self.assertEqual(tier_fm, LedgerTier.H2_FINEMAPPED)
        self.assertEqual(flags_fm, ())

        tier_fc, flags_fc = classify_smr_coloc_tier(
            p_smr_fdr=0.005,
            f_stat=smr["f_stat"],
            p_heidi=smr["p_heidi"],
            n_heidi=smr["n_heidi"],
            pp_h4=col["pp_h4"],
            susie_pip=0.85,
            susie_in_pure_cs=True,
        )
        self.assertEqual(tier_fc, LedgerTier.H2_FINEMAP_COLOC)
        self.assertEqual(flags_fc, ())

        tier_q, flags_q = classify_smr_coloc_tier(
            p_smr_fdr=0.005,
            f_stat=smr["f_stat"],
            p_heidi=smr["p_heidi"],
            n_heidi=smr["n_heidi"],
            pp_h4=col["pp_h4"],
            ld_quarantined=True,
        )
        self.assertEqual(tier_q, LedgerTier.H1_ASSOCIATION)
        self.assertIn("LD_KRIGING_MISMATCH", flags_q)

    def test_harmonized_missing_reasons_and_cns_uberon_map(self) -> None:
        self.assertEqual(MissingReason.INSUFFICIENT_INSTRUMENTS.value, "INSUFFICIENT_INSTRUMENTS")
        self.assertEqual(MissingReason.UNDERPOWERED_HEIDI.value, "UNDERPOWERED_HEIDI")
        self.assertEqual(BiologicalCone("brain_hippocampus", "eQTL").normalized_tissue, "UBERON:0001954")
        self.assertEqual(BiologicalCone("brain_putamen", "eQTL").normalized_tissue, "UBERON:0001874")
        self.assertEqual(BiologicalCone("brain_anterior_cingulate_cortex", "eQTL").normalized_tissue, "UBERON:0009835")

    def test_ast_guard_bar_increment_allowlist_and_ipynb(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_bad = Path(td) / "bad.py"
            p_bad.write_text("BAR_INCREMENT = 1\nx = y or 0\n", encoding="utf-8")
            viols = scan_file_for_silent_coercions(p_bad)
            rules = {v["rule"] for v in viols}
            self.assertIn("BANNED_BAR_INCREMENT_MUTATION", rules)
            self.assertIn("OR_ZERO_FALLBACK", rules)

            p_ok = Path(td) / "ok.py"
            p_ok.write_text("BAR_INCREMENT = 0\nx = y or 0  # enter: allow-zero-fill reason=count_init\n", encoding="utf-8")
            self.assertEqual(scan_file_for_silent_coercions(p_ok), [])

            nb_p = Path(td) / "sample.ipynb"
            nb_p.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["BAR_INCREMENT += 1\n"]}]}), encoding="utf-8")
            nb_v = scan_file_for_silent_coercions(nb_p)
            self.assertEqual(len(nb_v), 1)
            self.assertEqual(nb_v[0]["rule"], "BANNED_BAR_INCREMENT_MUTATION")

        pkg_dir = Path(__file__).resolve().parents[1] / "enter_twas"
        self.assertEqual(audit_package_ast(pkg_dir), [])


if __name__ == "__main__":
    unittest.main()
