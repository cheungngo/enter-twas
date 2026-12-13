"""Comprehensive verification suite for Enter-TWAS v2.0.0 (TWAS-001..TWAS-018, governance, metamorphic invariants, CLI)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import enter_twas
from enter_twas import (
    BAR_INCREMENT,
    BackendStatus,
    DualLedgerExporter,
    EVIDENCE_POLICIES,
    EnterTWASPipeline,
    FitStatus,
    HuberVoronoiWeightFitter,
    LDBlockInput,
    LedgerTier,
    MissingReason,
    MissingSentinel,
    RunConfig,
    StrengthMetric,
    TowerCutJointSuSiE,
    ValidationLevel,
    WeightMethod,
    audit_package_ast,
    build_coloc_evidence,
    classify_heidi_status,
    compare_ledgers,
    escalate_locus_to_enter_coloc,
    evaluate_sets_logo_oos,
    generate_release_readiness,
    get_evidence_policy,
    is_missing,
    joint_matvec,
    one_sided_upper_bound,
    plan_resources,
    stratify_hyprcoloc_anchor_tier,
    summary_mode_evidence_ceiling,
    verify_evidence_lattice_exhaustive,
)
from enter_twas.ast_guard import _scan_source
from enter_twas.governance import HeterogeneityStatus


def _ar1(p: int, rho: float = 0.75) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def _make_causal_block(
    block_id: str = "BLK1",
    p: int = 20,
    seed: int = 2026,
    with_alt_ld: bool = True,
    add_failed_gene: bool = False,
) -> LDBlockInput:
    rng = np.random.default_rng(seed)
    R = _ar1(p, 0.75)
    k = 3 if add_failed_gene else 2
    W = np.zeros((p, k), dtype=float)
    W[:6, 0] = [0.65, 0.50, 0.40, 0.30, 0.20, 0.10]
    W[12:18, 1] = [0.55, 0.45, 0.35, 0.25, 0.15, 0.10]
    W[:, 0] /= np.sqrt(float(W[:, 0] @ R @ W[:, 0]))
    W[:, 1] /= np.sqrt(float(W[:, 1] @ R @ W[:, 1]))
    z = R @ (W[:, 0] * 7.5) + rng.multivariate_normal(np.zeros(p), R)
    gene_ids = ["G_CAUSAL", "G_BYSTANDER", "G_FAILED"] if add_failed_gene else ["G_CAUSAL", "G_BYSTANDER"]
    snp_ids = [f"rs{1000 + i}" for i in range(p)]
    return LDBlockInput(
        block_id=block_id,
        z_gwas=z,
        ld_ref=R,
        grex_weights=W,
        gene_ids=gene_ids,
        snp_ids=snp_ids,
        ld_alt_panel=R if with_alt_ld else None,
        n_ref=500,
    )


class TestEnterTWASv200Upgrades(unittest.TestCase):
    def test_version_and_invariants_sync(self) -> None:
        self.assertEqual(enter_twas.__version__, "2.0.0")
        self.assertEqual(RunConfig().package_version, "2.0.0")
        self.assertEqual(BAR_INCREMENT, 0)
        pyproject_txt = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "2.0.0"', pyproject_txt)

    def test_twas_001_comparator_ld_gate_forwarded_by_pipeline(self) -> None:
        blk_no_alt = _make_causal_block(with_alt_ld=False)
        blk_with_alt = _make_causal_block(with_alt_ld=True)
        cfg = RunConfig(require_comparator_ld_for_h2=True)

        out_no_alt = EnterTWASPipeline(run_config=cfg).run(
            blocks=[blk_no_alt],
            gene_f_stats={"G_CAUSAL": 32.0, "G_BYSTANDER": 18.0},
            gene_pph4={"G_CAUSAL": 0.94, "G_BYSTANDER": 0.10},
        )
        rec_no_alt = {r.gene_id: r for r in out_no_alt.ledger_records}["G_CAUSAL"]
        self.assertNotIn(rec_no_alt.tier, (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_FINEMAP_COLOC))

        out_with_alt = EnterTWASPipeline(run_config=cfg).run(
            blocks=[blk_with_alt],
            gene_f_stats={"G_CAUSAL": 32.0, "G_BYSTANDER": 18.0},
            gene_pph4={"G_CAUSAL": 0.94, "G_BYSTANDER": 0.10},
        )
        rec_with_alt = {r.gene_id: r for r in out_with_alt.ledger_records}["G_CAUSAL"]
        self.assertIn(rec_with_alt.tier, (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_FINEMAP_COLOC))

    def test_twas_002_and_003_cs_purity_and_convergence_fail_closed_and_digest(self) -> None:
        exp = DualLedgerExporter(
            require_cs_purity_for_h2=True,
            require_convergence_for_h2=True,
        )
        common = dict(
            gene_id="G1",
            block_id="B1",
            fit_status=FitStatus.FITTED_CONVERGED.value,
            pip=0.95,
            f_stat=30.0,
            pp_h4=0.95,
            ld_eps_g=0.02,
            twas_z=8.0,
            twas_p=1e-15,
            gw_bh_pass=True,
            selective_bh_pass=True,
            primary_cone_discordance=False,
        )
        # TWAS-002: Missing purity -> blocks H2_FINEMAP_COLOC (falls back to H2_COLOC_ONLY / H1, never H2_FINEMAPPED/H2_FINEMAP_COLOC)
        r_miss_pure = exp.classify_record(
            **common,
            in_pure_cs=MissingSentinel(MissingReason.NOT_EVALUATED, "purity unavailable"),
            converged=True,
        )
        self.assertNotIn(r_miss_pure.tier, (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_FINEMAP_COLOC))

        # TWAS-003: Non-converged -> blocks H2_FINEMAPPED / H2_FINEMAP_COLOC
        r_nonconv = exp.classify_record(
            **common,
            in_pure_cs=True,
            converged=False,
        )
        self.assertNotIn(r_nonconv.tier, (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_FINEMAP_COLOC))

        # Converged + pure -> H2_FINEMAP_COLOC, and digest reflects ld_kriging_mismatch & converged
        r_ok_a = exp.classify_record(
            **common,
            in_pure_cs=True,
            converged=True,
            ld_kriging_mismatch=0.05,
        )
        r_ok_b = exp.classify_record(
            **common,
            in_pure_cs=True,
            converged=True,
            ld_kriging_mismatch=0.55,
        )
        self.assertEqual(r_ok_a.tier, LedgerTier.H2_FINEMAP_COLOC)
        self.assertNotEqual(r_ok_a.record_digest, r_ok_b.record_digest)
        self.assertNotEqual(r_ok_a.record_digest, r_nonconv.record_digest)

    def test_twas_004_005_hyprcoloc_no_pairwise_as_joint_and_heidi_status(self) -> None:
        p = 15
        se = np.full(p, 0.05)
        b_anchor = np.zeros(p)
        b_anchor[0] = 0.45
        b_pair = np.zeros(p)
        b_pair[0] = 0.42
        b_null = np.zeros(p)
        res_pair_only = stratify_hyprcoloc_anchor_tier(
            betas_by_trait={"T_ANCHOR": b_anchor, "T_PAIR": b_pair, "T_NULL": b_null},
            ses_by_trait={"T_ANCHOR": se, "T_PAIR": se, "T_NULL": se},
            anchor_trait="T_ANCHOR",
            min_coloc_pph4=0.80,
        )
        self.assertEqual(res_pair_only["interpretation"], "PAIRWISE_SUPPORT_ONLY")
        self.assertFalse(res_pair_only["joint_pass"])

        res_joint = stratify_hyprcoloc_anchor_tier(
            betas_by_trait={"T_ANCHOR": b_anchor, "T_PAIR": b_pair, "T_THIRD": b_pair.copy()},
            ses_by_trait={"T_ANCHOR": se, "T_PAIR": se, "T_THIRD": se},
            anchor_trait="T_ANCHOR",
            min_coloc_pph4=0.80,
        )
        self.assertEqual(res_joint["interpretation"], "JOINT_AND_PAIRWISE_SUPPORTED")
        self.assertTrue(res_joint["joint_pass"])

        self.assertEqual(classify_heidi_status(0.45, 10), HeterogeneityStatus.NO_HETEROGENEITY_DETECTED)
        self.assertEqual(classify_heidi_status(0.001, 10), HeterogeneityStatus.HETEROGENEITY_DETECTED)
        self.assertEqual(classify_heidi_status(0.45, 2), HeterogeneityStatus.INSUFFICIENT_INSTRUMENTS)

        ce = build_coloc_evidence(
            locus_id="L1",
            b_eqtl=b_anchor,
            se_eqtl=se,
            b_gwas=b_pair,
            se_gwas=se,
        )
        self.assertGreater(float(ce.pp_h4), 0.80)

        esc = escalate_locus_to_enter_coloc(
            locus_id="L1",
            betas_by_trait={"T_ANCHOR": b_anchor, "T_PAIR": b_pair},
            ses_by_trait={"T_ANCHOR": se, "T_PAIR": se},
            anchor_trait="T_ANCHOR",
        )
        self.assertIn("backend_status", esc)
        self.assertIn(esc["backend_status"], {m.value for m in BackendStatus} | {"success"})

    def test_twas_006_failed_gene_excluded_from_r_joint_and_metamorphic_invariance(self) -> None:
        blk_clean = _make_causal_block(add_failed_gene=False)
        blk_with_failed = _make_causal_block(add_failed_gene=True)
        fm = TowerCutJointSuSiE(use_group_prior_em=True)
        res_clean = fm.run_genome_wide([blk_clean])[0]
        res_failed = fm.run_genome_wide([blk_with_failed])[0]

        self.assertTrue(is_missing(res_failed.gene_pips["G_FAILED"]))
        self.assertAlmostEqual(float(res_clean.gene_pips["G_CAUSAL"]), float(res_failed.gene_pips["G_CAUSAL"]), places=6)
        self.assertAlmostEqual(float(res_clean.gene_pips["G_BYSTANDER"]), float(res_failed.gene_pips["G_BYSTANDER"]), places=6)

        for cs in res_clean.credible_sets:
            for feat in cs.feature_names:
                self.assertFalse(feat.startswith("SNP_"))

    def test_twas_010_011_genesets_logo_sentinel_and_corr_stouffer(self) -> None:
        gene_z = {"G1": 5.0, "G2": 2.2, "G3": 1.8, "G4": 0.1, "G5": -0.2}
        res_list = evaluate_sets_logo_oos(
            gene_z=gene_z,
            gene_sets={"SINGLE": ["G1"], "MULTI": ["G1", "G2", "G3"]},
            discovery_anchors={"G1"},
        )
        by_set = {r.set_name: r for r in res_list}
        single = by_set["SINGLE"]
        # TWAS-010: unavailable LOGO/OOS values are MissingSentinel, NEVER float("nan")
        self.assertTrue(is_missing(single.oos_stouffer_z))
        self.assertNotIsInstance(single.oos_stouffer_z, float)
        self.assertEqual(by_set["MULTI"].validation_level, ValidationLevel.GENE_HELD_OUT)

        # Correlation-aware Stouffer shrinks OOS Z when positive correlation exists
        corr_mat = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
        res_corr = {
            r.set_name: r
            for r in evaluate_sets_logo_oos(
                gene_z=gene_z,
                gene_sets={"MULTI": ["G1", "G2", "G3"]},
                discovery_anchors={"G1"},
                gene_corr={"MULTI": corr_mat},
            )
        }
        self.assertTrue(res_corr["MULTI"].correlation_aware)
        self.assertLess(abs(float(res_corr["MULTI"].oos_stouffer_z)), abs(float(by_set["MULTI"].oos_stouffer_z)))

    def test_twas_014_ancestry_engine_none_guard(self) -> None:
        blk = _make_causal_block()
        pipe = EnterTWASPipeline()
        pipe.ancestry_engine = None
        out = pipe.run(
            blocks=[blk],
            gene_f_stats={"G_CAUSAL": 32.0, "G_BYSTANDER": 18.0},
            ancestry_profiles={"EUR": np.array([1.0, 0.5]), "AFR": np.array([0.9, 0.4])},
        )
        self.assertEqual(out.stage_manifest["Stage5_CrossAncestry"], "SKIPPED_EXPERIMENTAL_DISABLED")

    def test_twas_016_017_018_joint_matvec_and_plan_resources(self) -> None:
        blk = _make_causal_block()
        R = blk.ld_ref
        W = blk.grex_weights
        norms = np.sqrt(np.maximum(np.sum((R @ W) * W, axis=0), 1e-12))
        Wn = W / norms[None, :]
        R_gg = Wn.T @ R @ Wn
        R_gs = Wn.T @ R
        R_joint = np.block([[R_gg, R_gs], [R_gs.T, R]])
        rng = np.random.default_rng(7)
        v = rng.standard_normal(R_joint.shape[0])
        mv_implicit = joint_matvec(Wn, R, v)
        mv_dense = R_joint @ v
        np.testing.assert_allclose(mv_implicit, mv_dense, atol=1e-10)

        rp_small = plan_resources([blk], memory_budget_bytes=4 * 1024 ** 3)
        self.assertEqual(rp_small.execution_mode, "in_memory_batch")
        rp_tight = plan_resources([blk], memory_budget_bytes=1024)
        self.assertEqual(rp_tight.execution_mode, "bounded_streaming_blocks")

    def test_weights_v200_method_strength_neff_and_cv_pred_r2(self) -> None:
        rng = np.random.default_rng(123)
        n, p = 80, 10
        X = rng.standard_normal((n, p))
        beta = np.zeros(p)
        beta[:3] = [0.8, -0.6, 0.5]
        y = X @ beta + rng.normal(0.0, 0.4, size=n)
        coords = rng.uniform(0.0, 10.0, size=(n, 2))
        fitter = HuberVoronoiWeightFitter(lambda1=0.02, lambda2=0.05)

        res_ind = fitter.fit_individual(X, y, coords=coords, run_cv=True)
        self.assertEqual(res_ind.method, WeightMethod.HUBER_VORONOI_INDIVIDUAL)
        self.assertEqual(res_ind.strength_metric, StrengthMetric.CV_SIGNED_SPEARMAN_R2)
        self.assertIsInstance(res_ind.n_eff_voronoi, float)
        self.assertGreater(float(res_ind.n_eff_voronoi), 1.0)
        self.assertIsInstance(res_ind.cv_pred_r2, float)
        self.assertGreater(float(res_ind.cv_pred_r2), 0.1)

        res_sum = fitter.fit_summary(np.array([3.0, -2.0, 1.0, 0.0]), np.eye(4), n_eqtl=400)
        self.assertEqual(res_sum.method, WeightMethod.SUMMARY_FISTA)
        self.assertTrue(is_missing(res_sum.cv_pred_r2))

    def test_governance_lattice_policies_ceiling_and_release_readiness(self) -> None:
        audit = verify_evidence_lattice_exhaustive()
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["n_states_verified"], 4096)
        self.assertEqual(audit["violations"], [])

        self.assertGreaterEqual(len(EVIDENCE_POLICIES), 7)
        pol = get_evidence_policy("TWAS_FINEMAP_V1")
        self.assertEqual(pol.policy_id, "TWAS_FINEMAP_V1")

        ceil_no_ext = summary_mode_evidence_ceiling(has_external_predictivity=False)
        self.assertEqual(ceil_no_ext["maximum_eligible_tier"], "H1")

        u95 = one_sided_upper_bound(100, 0, alpha=0.05)
        self.assertGreater(u95, 0.025)
        self.assertLess(u95, 0.035)

        readiness = generate_release_readiness(
            release_version="2.0.0",
            lattice_report=audit,
            ast_violations=0,
            unit_tests_passed=True,
            config_propagation_passed=True,
            ledger_replay_passed=True,
        )
        self.assertEqual(readiness["release"], "2.0.0")
        self.assertEqual(readiness["release_decision"], "GO_CANDIDATE")

    def test_metamorphic_weight_scaling_and_variant_permutation(self) -> None:
        blk = _make_causal_block()
        fm = TowerCutJointSuSiE(use_group_prior_em=False)
        base = fm.run_genome_wide([blk])[0]

        blk_scaled = LDBlockInput(
            block_id=blk.block_id,
            z_gwas=blk.z_gwas.copy(),
            ld_ref=blk.ld_ref.copy(),
            grex_weights=blk.grex_weights * np.array([-3.5, 2.2])[None, :],
            gene_ids=list(blk.gene_ids),
            snp_ids=list(blk.snp_ids),
            ld_alt_panel=blk.ld_alt_panel.copy(),
            n_ref=blk.n_ref,
        )
        scaled = fm.run_genome_wide([blk_scaled])[0]
        self.assertAlmostEqual(float(base.gene_pips["G_CAUSAL"]), float(scaled.gene_pips["G_CAUSAL"]), places=6)

        perm = np.arange(len(blk.z_gwas))[::-1]
        blk_perm = LDBlockInput(
            block_id=blk.block_id,
            z_gwas=blk.z_gwas[perm],
            ld_ref=blk.ld_ref[np.ix_(perm, perm)],
            grex_weights=blk.grex_weights[perm, :],
            gene_ids=list(blk.gene_ids),
            snp_ids=[blk.snp_ids[i] for i in perm],
            ld_alt_panel=blk.ld_alt_panel[np.ix_(perm, perm)],
            n_ref=blk.n_ref,
        )
        permed = fm.run_genome_wide([blk_perm])[0]
        self.assertAlmostEqual(float(base.gene_pips["G_CAUSAL"]), float(permed.gene_pips["G_CAUSAL"]), places=6)

    def test_transactional_export_compare_ledgers_html_report_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "run1"
            d2 = Path(tmp) / "run2"
            html_out = Path(tmp) / "report.html"

            r1 = subprocess.run([sys.executable, "-m", "enter_twas.cli", "demo", "--out", str(d1)], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            r2 = subprocess.run([sys.executable, "-m", "enter_twas.cli", "demo", "--out", str(d2)], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, msg=r2.stderr)

            rv = subprocess.run([sys.executable, "-m", "enter_twas.cli", "verify-ledger", str(d1)], capture_output=True, text=True)
            self.assertEqual(rv.returncode, 0, msg=rv.stdout + rv.stderr)

            diff_file = compare_ledgers(d1 / "ledger.json", d2 / "ledger.json")
            diff_dir = compare_ledgers(d1, d2)
            self.assertEqual(diff_file["category"], "BYTE_IDENTICAL")
            self.assertEqual(diff_dir["category"], "BYTE_IDENTICAL")
            self.assertEqual(diff_file["left_scientific_hash"], diff_file["right_scientific_hash"])

            rr = subprocess.run(
                [sys.executable, "-m", "enter_twas.cli", "report", str(d1 / "ledger.json"), "--out", str(html_out)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rr.returncode, 0, msg=rr.stderr)
            html_text = html_out.read_text(encoding="utf-8")
            self.assertIn("Enter-TWAS", html_text)
            self.assertIn("G_CAUSAL", html_text)

            for cmd in (
                [sys.executable, "-m", "enter_twas.cli", "doctor", "--json"],
                [sys.executable, "-m", "enter_twas.cli", "plan", "--n-snps", "500", "--n-genes", "10"],
                [sys.executable, "-m", "enter_twas.cli", "audit"],
                [sys.executable, "-m", "enter_twas.cli", "compare", str(d1 / "ledger.json"), str(d2 / "ledger.json")],
            ):
                rc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(rc.returncode, 0, msg=f"{cmd}: {rc.stdout}\n{rc.stderr}")

    def test_ast_guard_v200_rules_and_clean_repo(self) -> None:
        v_nan = _scan_source('def f():\n    return float("nan")\n', "genesets.py", "genesets.py")
        self.assertTrue(any(v["rule"] == "ET003_NO_RETURN_NAN" for v in v_nan))

        v_exc = _scan_source("try:\n    import enter_coloc\nexcept Exception:\n    pass\n", "smr_coloc.py", "smr_coloc.py")
        self.assertTrue(any(v["rule"] == "ET007_NO_BROAD_EXCEPT_ADAPTER" for v in v_exc))

        root = Path(__file__).resolve().parent.parent
        self.assertEqual(audit_package_ast(root / "enter_twas"), [])
        self.assertEqual(audit_package_ast(root / "benchmarks"), [])


if __name__ == "__main__":
    unittest.main()
