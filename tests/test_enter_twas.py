"""Comprehensive v1.1.0 unit, regression, AST-guard, and python -O verification test suite (24 tests)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import enter_twas
from enter_twas.experimental import CAT0AncestryCurvature, signed_log_bm_concordance
from enter_twas import (
    BAR_INCREMENT,
    BackwardIntertwinerCascade,
    BiologicalCone,
    DualLedgerExporter,
    EnterTWASPipeline,
    FramePerturbLDMonitor,
    GeneSetEngine,
    H3ClinicalEvidence,
    HuberVoronoiWeightFitter,
    LDBlockInput,
    LedgerTier,
    MissingReason,
    MissingSentinel,
    RunConfig,
    SentinelArray,
    TowerCutJointSuSiE,
    TypedEffect,
    audit_package_ast,
    cauchy_acat,
    clipped_voronoi_weights,
    deattenuated_corr,
    detect_allele_swapped_snps,
    harmonize_alleles,
    is_missing,
    lift,
    load_fusion_weights,
    load_gwas_sumstats,
    load_ld_matrix,
    load_predictdb_weights,
    robust_mad_scale,
    score_l1000_reversal,
    twas_ld_sensitivity,
)


def _ar1(p: int, rho: float = 0.7) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


class TestEnterTWASv110(unittest.TestCase):
    # 1. MissingSentinel strictness + lift()
    def test_missing_sentinel_strict_and_lift(self) -> None:
        m = MissingSentinel(MissingReason.NOT_EVALUATED, "test")
        with self.assertRaises(TypeError):
            _ = m + 1.0
        with self.assertRaises(TypeError):
            _ = float(m)
        with self.assertRaises(TypeError):
            _ = int(m)
        with self.assertRaises(TypeError):
            _ = bool(m)
        with self.assertRaises(TypeError):
            _ = f"{m:.3f}"
        self.assertIn("BOT_MISS", f"{m}")
        self.assertEqual(lift(lambda x, y: x + y, 2.0, 3.0), 5.0)
        self.assertEqual(lift(lambda x, y: x + y, m, 3.0), m)

    # 2. AST guard: zero silent zero-coercions across enter_twas/*.py
    def test_no_numeric_placeholder_for_missing(self) -> None:
        pkg_dir = Path(enter_twas.__file__).resolve().parent
        viols = audit_package_ast(pkg_dir)
        self.assertEqual(viols, [], f"AST guard violations found: {viols}")

    # 3. BiologicalCone symmetric compatibility and colon-safe key
    def test_biological_cone_symmetric_and_colon_safe_key(self) -> None:
        c1 = BiologicalCone("CNS-cortex", "eQTL", "adult", uberon_id="UBERON:0000956")
        c2 = BiologicalCone("cortex", "eQTL", "adult")
        self.assertTrue(c1.compatible_with(c2))
        self.assertTrue(c2.compatible_with(c1))
        self.assertIn("|", c1.canonical_key)
        self.assertIn("UBERON:0000956", c1.canonical_key)

    # 4. I/O allele harmonization (I4, I5, I6)
    def test_harmonize_alleles_palindromic_and_incompatible_before_eaf(self) -> None:
        ref = pd.DataFrame({
            "SNP": ["rs1", "rs2", "rs3", "rs4"],
            "A1": ["A", "A", "A", "G"],
            "A2": ["G", "T", "T", "C"],
            "EAF": [0.30, 0.48, 0.20, 0.35],
        })
        # rs1: swapped (G/A -> flip), rs2: ambiguous palindromic (EAF=0.48 -> PALINDROMIC_DROPPED),
        # rs3: incompatible A/G vs ref A/T (must drop BEFORE palindromic branch!), rs4: strand complement C/G
        qry = pd.DataFrame({
            "SNP": ["rs1", "rs2", "rs3", "rs4"],
            "A1": ["G", "A", "A", "C"],
            "A2": ["A", "T", "G", "G"],
            "EAF": [0.70, 0.49, 0.20, 0.35],
            "Z": [4.0, 3.0, 5.0, 2.5],
        })
        aligned, stats = harmonize_alleles(ref, qry, value_col="Z")
        self.assertAlmostEqual(float(aligned[0]), -4.0, places=6)
        self.assertIsInstance(aligned[1], MissingSentinel)
        self.assertEqual(aligned[1].reason, MissingReason.PALINDROMIC_DROPPED)
        self.assertIsInstance(aligned[2], MissingSentinel)
        self.assertNotEqual(aligned[2].reason, MissingReason.PALINDROMIC_DROPPED)

        # Duplicate ref SNPs must raise ValueError (I6)
        dup_ref = pd.concat([ref, ref.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            harmonize_alleles(dup_ref, qry, value_col="Z")

        # MAF column must NOT be treated as EAF in load_gwas_sumstats (I4)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gwas.tsv"
            pd.DataFrame({"SNP": ["rs1"], "A1": ["A"], "A2": ["G"], "Z": [2.0], "MAF": [0.2]}).to_csv(p, sep="\t", index=False)
            df_loaded = load_gwas_sumstats(p)
            self.assertNotIn("EAF", df_loaded.columns)

    # 5. LD matrix manifest alignment and sign flip (I8)
    def test_load_ld_matrix_manifest_alignment_and_sign_flip(self) -> None:
        R_orig = np.array([[1.0, 0.6], [0.6, 1.0]], dtype=float)
        manifest = pd.DataFrame({"SNP": ["rs2", "rs1"], "A1": ["G", "A"], "A2": ["A", "G"]})
        ref = pd.DataFrame({"SNP": ["rs1", "rs2"], "A1": ["A", "A"], "A2": ["G", "G"]})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ld.npy"
            np.save(p, R_orig)
            R_al, diag = load_ld_matrix(p, snp_manifest_df=manifest, ref_df=ref, return_diagnostics=True)
            # rs2 was flipped (G/A -> A/G), so off-diagonal flips from +0.6 to -0.6
            self.assertAlmostEqual(float(R_al[0, 1]), -0.6, places=6)
            self.assertTrue(diag["is_psd"])

    # 6. PredictDB & FUSION loaders (§4.1)
    def test_load_predictdb_and_fusion_weights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test.db"
            con = sqlite3.connect(db_path)
            con.execute("CREATE TABLE weights (gene TEXT, rsid TEXT, ref_allele TEXT, eff_allele TEXT, weight REAL)")
            con.execute("INSERT INTO weights VALUES ('G1', 'rs1', 'G', 'A', 0.42)")
            con.commit()
            con.close()
            df_db = load_predictdb_weights(db_path, gene_ids=["G1"])
            self.assertEqual(len(df_db), 1)
            self.assertAlmostEqual(float(df_db.iloc[0]["WEIGHT"]), 0.42, places=6)

            fus_path = Path(td) / "G1.wgt.tsv"
            pd.DataFrame({"SNP": ["rs1"], "A1": ["A"], "A2": ["G"], "enet": [0.31]}).to_csv(fus_path, sep="\t", index=False)
            df_fus = load_fusion_weights(fus_path, gene_id="G1")
            self.assertAlmostEqual(float(df_fus.iloc[0]["WEIGHT"]), 0.31, places=6)

    # 7. Huber-Voronoi individual weights + donor-grouped CV (§4.1)
    def test_huber_voronoi_outlier_resistance_and_grouped_cv(self) -> None:
        rng = np.random.default_rng(42)
        n, p = 180, 12
        X = rng.normal(size=(n, p))
        w_true = np.zeros(p)
        w_true[:3] = [0.8, -0.6, 0.5]
        y = 1.5 + X @ w_true + rng.normal(0.0, 0.4, size=n)
        y[:6] += 25.0  # heavy outliers
        donors = np.repeat(np.arange(30), 6)

        fitter = HuberVoronoiWeightFitter(lambda1=0.02, lambda2=0.05)
        res = fitter.fit_individual(X, y, run_cv=True, group_ids=donors)
        self.assertIsInstance(res.weights, np.ndarray)
        self.assertGreater(float(res.cv_spearman_signed_r2), 0.55)
        self.assertLess(float(np.linalg.norm(res.weights - w_true)), 0.35)
        self.assertGreater(float(res.f_stat), 10.0)
        self.assertTrue(res.passes_predictivity_gate)

        res_nocv = fitter.fit_individual(X, y, run_cv=False)
        self.assertIsInstance(res_nocv.cv_pearson_r2, MissingSentinel)
        self.assertEqual(res_nocv.cv_pearson_r2.reason, MissingReason.NOT_EVALUATED)

    # 8. Clipped Voronoi weights per section (S10)
    def test_clipped_voronoi_weights_per_section_bounded(self) -> None:
        rng = np.random.default_rng(7)
        coords = rng.uniform(0.0, 10.0, size=(60, 2))
        sections = np.array(["S1"] * 30 + ["S2"] * 30)
        w, _ = clipped_voronoi_weights(coords, sections=sections)
        self.assertEqual(w.shape, (60,))
        self.assertTrue(np.all(np.isfinite(w)) and np.all(w > 0.0))
        self.assertAlmostEqual(float(np.mean(w[:30])), 1.0, places=5)
        self.assertAlmostEqual(float(np.mean(w[30:])), 1.0, places=5)

    # 9. Summary DENTIST filter and S2O priors
    def test_summary_dentist_filter_and_s2o_priors(self) -> None:
        R = _ar1(10, 0.85)
        z = R[:, 2] * 6.0
        z_bad = z.copy()
        z_bad[3] = -8.0  # discordant with strongly correlated neighbor 2
        fitter = HuberVoronoiWeightFitter()
        res = fitter.fit_summary(z_bad, R, n_eqtl=400, dentist_z_thresh=4.0)
        self.assertIn(3, res.dentist_dropped_indices)
        self.assertIsInstance(res.weights, np.ndarray)

    # 10. L1000 reversal gene-ID matching (S9)
    def test_l1000_reversal_gene_id_matching(self) -> None:
        dis = {"G1": 4.0, "G2": -3.5, "G3": 2.5, "G4": -2.0, "G5": 1.5}
        drg = {"G5": -1.4, "G4": 2.2, "G3": -2.4, "G2": 3.6, "G1": -4.2}
        out = score_l1000_reversal(dis, drg, delta=2.0, n_perm=50, seed=1)
        self.assertEqual(out["n_shared"], 5)
        self.assertGreater(float(out["reversal_score"]), 0.0)

    # 11. S1: cauchy_acat p=1.0 does not mask strong signal
    def test_cauchy_acat_p1_does_not_mask_signal(self) -> None:
        p_comb = cauchy_acat([1e-10, 1.0])
        self.assertIsInstance(p_comb, float)
        self.assertLess(float(p_comb), 1e-8)

    # 12. D4/§3: twas_ld_sensitivity returns MissingSentinel without comparator LD
    def test_twas_ld_sensitivity_missing_without_comparator(self) -> None:
        R = _ar1(5, 0.6)
        w = np.array([0.5, 0.3, 0.2, 0.0, 0.0])
        sens = twas_ld_sensitivity(w, R, R_alt=None, n_ref=500)
        self.assertIsInstance(sens["eps_g"], MissingSentinel)
        self.assertEqual(sens["eps_g"].reason, MissingReason.NOT_EVALUATED)

    # 13. D5: Kriging mismatch calibrated against true chi^2_1 median
    def test_kriging_mismatch_calibrated_chi2_median(self) -> None:
        rng = np.random.default_rng(123)
        R = _ar1(15, 0.7)
        ratios = []
        for _ in range(30):
            z = rng.multivariate_normal(np.zeros(15), R)
            km = FramePerturbLDMonitor.estimate_kriging_mismatch(z, R)
            if not is_missing(km):
                ratios.append(float(km))
        self.assertGreater(len(ratios), 20)
        self.assertLess(float(np.median(ratios)), 0.45)

    # 14. §4.2: Direct allele-swap SNP detector
    def test_detect_allele_swapped_snps(self) -> None:
        R = _ar1(8, 0.8)
        R_sw = R.copy()
        R_sw[3, :] *= -1.0
        R_sw[:, 3] *= -1.0
        swapped = detect_allele_swapped_snps(R, R_sw)
        self.assertEqual(swapped, [3])

    # 15. S8: Frame-perturbed Stouffer Weyl bound + unsigned ACAT fallback
    def test_frame_perturbed_stouffer_weyl_and_unsigned_acat(self) -> None:
        z = np.array([3.5, 3.2, 3.0])
        S_good = _ar1(3, 0.4)
        res0 = FramePerturbLDMonitor.frame_perturbed_stouffer(z, S_good, delta_sigma_op=0.0)
        res1 = FramePerturbLDMonitor.frame_perturbed_stouffer(z, S_good, delta_sigma_op=0.5)
        self.assertLess(abs(float(res1["z_meta"])), abs(float(res0["z_meta"])))

        # Ill-conditioned matrix triggers unsigned ACAT fallback
        S_bad = np.ones((3, 3)) * 0.9999 + np.eye(3) * 1e-4
        res_bad = FramePerturbLDMonitor.frame_perturbed_stouffer(z, S_bad, cond_thresh=50.0)
        self.assertEqual(res_bad["method"], "ACAT_FALLBACK_UNSIGNED")
        self.assertIsInstance(res_bad["z_meta"], MissingSentinel)

    # 16. S4: Cascade variant alignment, expected biological signs, exact 2^k enumeration
    def test_cascade_variant_alignment_expected_sign_and_exact_2k(self) -> None:
        cone = BiologicalCone("CNS-cortex", "eQTL", "adult", uberon_id="UBERON:0000956")
        cone_m = BiologicalCone("CNS-cortex", "mQTL", "adult", uberon_id="UBERON:0000956")
        cone_p = BiologicalCone("CNS-cortex", "pQTL", "adult", uberon_id="UBERON:0000956")
        effects = {
            "mQTL": TypedEffect("G1", -0.4, 0.08, 1e-6, cone_m, variant_id="rs1", effect_allele="A", other_allele="G", layer="mQTL"),
            "eQTL": TypedEffect("G1", 0.5, 0.08, 1e-9, cone, variant_id="rs1", effect_allele="A", other_allele="G", layer="eQTL"),
            "pQTL": TypedEffect("G1", 0.35, 0.09, 1e-4, cone_p, variant_id="rs1", effect_allele="A", other_allele="G", layer="pQTL"),
        }
        cas = BackwardIntertwinerCascade()
        res = cas.pull_backward("G1", effects, trait_z=5.0, primary_cone=cone)
        self.assertFalse(res.primary_cone_discordance)
        self.assertAlmostEqual(float(res.min_attainable_p), 0.125, places=6)
        self.assertGreater(float(res.signed_layer_concordance), 0.9)

    # 17. S5: audit_and_pool_effects forbids cross-gene/cross-modality pooling and omits Q across cones
    def test_audit_and_pool_effects_reml_hksj_and_no_cross_cone_q(self) -> None:
        c_brain = BiologicalCone("CNS-cortex", "eQTL", "adult")
        c_blood = BiologicalCone("whole-blood", "eQTL", "adult")
        cas = BackwardIntertwinerCascade()

        # Cross-gene must raise ValueError
        with self.assertRaises(ValueError):
            cas.audit_and_pool_effects([
                TypedEffect("G1", 0.3, 0.1, 0.01, c_brain),
                TypedEffect("G2", 0.3, 0.1, 0.01, c_brain),
            ])

        # Cross-cone quarantines and omits Q / I^2
        res_q = cas.audit_and_pool_effects([
            TypedEffect("G1", 0.4, 0.1, 1e-4, c_brain),
            TypedEffect("G1", -0.3, 0.1, 1e-3, c_blood),
        ])
        self.assertTrue(res_q.quarantined)
        self.assertIsInstance(res_q.cochran_q, MissingSentinel)

        # Same cone pools with REML+HKSJ
        res_ok = cas.audit_and_pool_effects([
            TypedEffect("G1", 0.40, 0.08, 1e-6, c_brain),
            TypedEffect("G1", 0.45, 0.09, 1e-6, c_brain),
            TypedEffect("G1", 0.38, 0.10, 1e-4, c_brain),
        ])
        self.assertFalse(res_ok.quarantined)
        self.assertEqual(res_ok.method, "REML_HKSJ")
        self.assertAlmostEqual(float(res_ok.pooled_beta), 0.41, delta=0.05)

    # 18. S3 & §4.4: BH Level-1 screen + group-prior EM + V_l->0 pruning
    def test_finemap_bh_level1_screen_and_group_prior_em(self) -> None:
        rng = np.random.default_rng(101)
        p = 15
        R = _ar1(p, 0.75)
        W = np.zeros((p, 2))
        W[:5, 0] = [0.6, 0.5, 0.4, 0.3, 0.2]
        W[9:14, 1] = [0.5, 0.4, 0.3, 0.2, 0.1]
        W[:, 0] /= np.sqrt(float(W[:, 0] @ R @ W[:, 0]))
        blocks = []
        # 2 strong causal blocks + 18 null blocks
        for b in range(2):
            z = R @ (W[:, 0] * 8.5) + rng.multivariate_normal(np.zeros(p), R)
            blocks.append(LDBlockInput(f"CAUSAL_{b}", z, R, W, [f"GC_{b}", f"GB_{b}"], ld_alt_panel=R, n_ref=500))
        for b in range(18):
            z = rng.multivariate_normal(np.zeros(p), R)
            blocks.append(LDBlockInput(f"NULL_{b}", z, R, W, [f"GN_{b}_0", f"GN_{b}_1"], ld_alt_panel=R, n_ref=500))

        fm = TowerCutJointSuSiE(use_group_prior_em=True)
        res = fm.run_genome_wide(blocks)
        self.assertTrue(res[0].survived_tower_cut)
        self.assertTrue(res[1].survived_tower_cut)
        self.assertIsNotNone(res[0].pi_gene_used)
        self.assertGreater(float(res[0].gene_pips["GC_0"]), 0.70)
        # Most null blocks should be screened out by BH Level-1
        n_null_surv = sum(1 for r in res[2:] if r.survived_tower_cut)
        self.assertLessEqual(n_null_surv, 2)

    # 19. D1, D3, §4.5: Degenerate wedge guard, signed Log-BM, unclipped deattenuated corr + jackknife CI
    def test_cat0_degenerate_wedge_and_signed_log_bm(self) -> None:
        # D3: Opposite vectors give contraction = 1.0, signed_overlap = -1.0
        u = np.array([1.0, 2.0, -3.0, 4.0])
        lbm = signed_log_bm_concordance(u, -u)
        self.assertAlmostEqual(float(lbm["signed_overlap"]), -1.0, places=6)
        self.assertAlmostEqual(float(lbm["log_bm_contraction"]), 1.0, places=6)

        # D1: Distinct-orthant unit vectors (all pairwise distances == 2.0) -> DEGENERATE_ORTHANT_WEDGE
        profs = {
            "EUR": np.array([1.0, 1.0, 1.0]),
            "EAS": np.array([-1.0, 1.0, 1.0]),
            "AFR": np.array([1.0, -1.0, 1.0]),
        }
        cat_res = CAT0AncestryCurvature().compute_kappa_anc(profs, n_boot=0)
        self.assertEqual(cat_res.status, "DEGENERATE_ORTHANT_WEDGE")
        self.assertIsInstance(cat_res.kappa_anc_mean, MissingSentinel)

        # §4.5: Deattenuated correlation with block-jackknife CI
        rng = np.random.default_rng(9)
        true_b = rng.normal(0.0, 0.5, size=40)
        se = np.full(40, 0.15)
        ba = true_b + rng.normal(0.0, se)
        bb = true_b + rng.normal(0.0, se)
        dc = deattenuated_corr(ba, se, bb, se)
        self.assertIsInstance(dc["r_deattenuated"], float)
        self.assertIsNotNone(dc["r_deattenuated_ci95"])
        self.assertGreater(float(dc["r_deattenuated"]), 0.75)

    # 20. S6: LD-aware competitive GLS gene-set test (opposing signs do not cancel; set excluded from bg)
    def test_genesets_ld_aware_gls_and_background_exclusion(self) -> None:
        z_map = {f"BG_{i}": float((-1) ** i * 0.6) for i in range(40)}
        z_map.update({"S1": 5.0, "S2": -5.0, "S3": 4.8, "S4": -4.6})
        cone = BiologicalCone("CNS-cortex", "pathway", "adult")
        eng = GeneSetEngine()
        # Independent genes
        r_ind = eng.evaluate_sets(z_map, {"SET_A": ["S1", "S2", "S3", "S4"]}, cone=cone, gene_corr={"SET_A": np.eye(4)})[0]
        # Strongly LD-correlated genes -> smaller competitive Z than independent!
        omega_ld = np.full((4, 4), 0.90)
        np.fill_diagonal(omega_ld, 1.0)
        r_ld = eng.evaluate_sets(z_map, {"SET_A": ["S1", "S2", "S3", "S4"]}, cone=cone, gene_corr={"SET_A": omega_ld})[0]
        self.assertGreater(float(r_ind.z_competitive), 4.0)
        self.assertLess(float(r_ld.z_competitive), float(r_ind.z_competitive))
        self.assertTrue(r_ld.ld_aware_gls)

    # 21. S2 & tier honesty: single H1 gate, H2_FINEMAPPED vs H2_FINEMAP_COLOC, unfitted tap_jamming
    def test_ledger_single_h1_gate_and_h2_tier_distinction(self) -> None:
        exp = DualLedgerExporter(require_coloc_for_h2=False, require_cs_purity_for_h2=True)
        # selective_bh_pass=True alone MUST NOT promote H1 when gw_bh_pass=False (S2)
        r_no_h1 = exp.classify_record(
            gene_id="G1", block_id="B1", fit_status="FITTED", pip=0.92, f_stat=25.0,
            pp_h4=MissingSentinel(MissingReason.NOT_EVALUATED), ld_eps_g=0.05,
            twas_z=2.5, twas_p=0.012, gw_bh_pass=False, selective_bh_pass=True,
            primary_cone_discordance=False, in_pure_cs=True, glassy_ld_jamming=False,
        )
        self.assertEqual(r_no_h1.tier, LedgerTier.H0_NO_EVIDENCE)

        # Without coloc PP.H4 -> H2_FINEMAPPED (not H2_FINEMAP_COLOC)
        r_fm = exp.classify_record(
            gene_id="G2", block_id="B1", fit_status="FITTED", pip=0.92, f_stat=25.0,
            pp_h4=MissingSentinel(MissingReason.NOT_EVALUATED), ld_eps_g=0.05,
            twas_z=5.5, twas_p=1e-8, gw_bh_pass=True, selective_bh_pass=True,
            primary_cone_discordance=False, in_pure_cs=True, glassy_ld_jamming=False,
        )
        self.assertEqual(r_fm.tier, LedgerTier.H2_FINEMAPPED)

        # With coloc PP.H4 >= 0.80 -> H2_FINEMAP_COLOC
        r_coloc = exp.classify_record(
            gene_id="G3", block_id="B1", fit_status="FITTED", pip=0.92, f_stat=25.0,
            pp_h4=0.91, ld_eps_g=0.05, twas_z=5.5, twas_p=1e-8, gw_bh_pass=True,
            selective_bh_pass=True, primary_cone_discordance=False, in_pure_cs=True, glassy_ld_jamming=False,
        )
        self.assertEqual(r_coloc.tier, LedgerTier.H2_FINEMAP_COLOC)

        # Unfitted block -> tap_jamming == NOT_EVALUATED
        r_unf = exp.classify_record(
            gene_id="G4", block_id="B2", fit_status="SCREENED_OUT",
            pip=MissingSentinel(MissingReason.NOT_EVALUATED), f_stat=25.0, pp_h4=0.95,
            ld_eps_g=MissingSentinel(MissingReason.NOT_EVALUATED), twas_z=1.0, twas_p=0.31,
            gw_bh_pass=False, selective_bh_pass=False, primary_cone_discordance=False,
        )
        self.assertEqual(r_unf.gate_statuses["tap_jamming"], "NOT_EVALUATED")
        self.assertEqual(r_unf.tier, LedgerTier.H0_NO_EVIDENCE)

    # 22. I1/I2/I3/I9/G2/S7: run_from_files harmonized eQTLs, separate n_ref/n_eqtl, input hashes
    def test_pipeline_multi_block_keying_and_run_from_files(self) -> None:
        p = 8
        R = _ar1(p, 0.7)
        snps = [f"rs{i+1}" for i in range(p)]
        ref_df = pd.DataFrame({"SNP": snps, "A1": ["A"] * p, "A2": ["G"] * p})
        gwas_df = pd.DataFrame({"SNP": snps, "A1": ["A"] * p, "A2": ["G"] * p, "Z": (R[:, 1] * 6.5).tolist()})
        eqtl_df = pd.DataFrame({"SNP": snps, "A1": ["G"] * p, "A2": ["A"] * p, "Z": (-R[:, 1] * 5.0).tolist()})  # flipped alleles!

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            gwas_p = d / "gwas.tsv"
            ref_p = d / "ref.tsv"
            ld_p = d / "ld.npy"
            out_d = d / "out"
            gwas_df.to_csv(gwas_p, sep="\t", index=False)
            ref_df.to_csv(ref_p, sep="\t", index=False)
            np.save(ld_p, R)

            pipe = EnterTWASPipeline()
            out = pipe.run_from_files(
                gwas_path=gwas_p, ref_snps_path=ref_p, ld_matrix_path=ld_p,
                eqtl_by_gene={"GENE_A": eqtl_df}, n_ref=500, n_eqtl=300, output_dir=str(out_d),
            )
            manifest = json.loads((out_d / "cache_manifest.json").read_text(encoding="utf-8"))
            roles = {v["role"] for v in manifest["files"].values()}
            self.assertIn("INPUT", roles)
            self.assertIn("OUTPUT", roles)
            # Harmonized flipped eQTL matches positive GWAS direction -> positive TWAS Z
            self.assertGreater(float(out.ledger_records[0].twas_z), 3.0)

    # 23. G1: verify-ledger fails with exit code 1 on deleted file even under python -O
    def test_verify_ledger_fails_on_deleted_file_under_python_O(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td) / "demo"
            r1 = subprocess.run([sys.executable, "-O", "-m", "enter_twas.cli", "demo", "--out", str(out_d)], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            r2 = subprocess.run([sys.executable, "-O", "-m", "enter_twas.cli", "verify-ledger", str(out_d)], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            # Delete a manifest output file -> must FAIL even under python -O!
            (out_d / "ledger_genes.csv").unlink()
            r3 = subprocess.run([sys.executable, "-O", "-m", "enter_twas.cli", "verify-ledger", str(out_d)], capture_output=True, text=True)
            self.assertNotEqual(r3.returncode, 0, "verify-ledger must fail when a manifest output file is deleted under python -O")

    # 24. G5: Byte-identical deterministic ledger.json across repeated runs
    def test_deterministic_byte_identical_ledger_and_atomic_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d1, d2 = Path(td) / "r1", Path(td) / "r2"
            subprocess.run([sys.executable, "-m", "enter_twas.cli", "demo", "--out", str(d1), "--seed", "77"], check=True, capture_output=True)
            subprocess.run([sys.executable, "-m", "enter_twas.cli", "demo", "--out", str(d2), "--seed", "77"], check=True, capture_output=True)
            self.assertEqual((d1 / "ledger.json").read_bytes(), (d2 / "ledger.json").read_bytes())
            self.assertEqual((d1 / "cache_manifest.json").read_bytes(), (d2 / "cache_manifest.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
