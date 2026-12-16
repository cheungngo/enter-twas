"""Comprehensive test suite for Enter-TWAS v3.0.0 (ENTER-SIS 2.0: TWAS-01..08, E103-05..08, E103-23..24, CLI)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import enter_twas
from enter_twas import (
    BAR_INCREMENT,
    CandidateInstrument,
    ColocalizationInputContract,
    ExposureInputKind,
    ExposureRecord,
    FunctionalInterpretationStatus,
    GateCheckState,
    H3ClinicalEvidence,
    HeterogeneityStatus,
    InstrumentSelectionMode,
    InstrumentSelectionPolicy,
    MarginalCisMRWorkflow,
    MissingLDBehavior,
    MissingReason,
    MissingSentinel,
    MolecularPhenotypeIdentity,
    OmnibusMethod,
    OrientationStatus,
    OutcomeScale,
    PredictionTWASWorkflow,
    SplicingAssociationWorkflow,
    TissueAssociationRecord,
    UncertaintyProvenance,
    WorkflowValidationError,
    compute_binary_effective_n,
    compute_replication_accounting,
    correlated_gls_ivw,
    evaluate_promotion_gate,
    is_missing,
    orient_molecular_association,
    run_selection_aware_tissue_inference,
    select_instruments,
    steiger_directionality_v2,
)


def _ar1_ld(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


class TestEnterTWASv300SIS2(unittest.TestCase):
    def test_version_and_metadata_v300(self) -> None:
        self.assertEqual(enter_twas.__version__, "3.1.0")
        self.assertEqual(BAR_INCREMENT, 0)
        self.assertEqual(enter_twas.ENTER_CORE_COMPAT["enter_sis_version"], "2.0")
        root = Path(__file__).resolve().parents[1]
        self.assertIn('version = "3.1.0"', (root / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn('version: "3.1.0"', (root / "CITATION.cff").read_text(encoding="utf-8"))
        self.assertTrue((root / ".github" / "workflows" / "ci.yml").exists())

    # ------------------------------------------------------------------
    # TWAS-01 + E103-05 + E103-06: Workflow separation & synthetic SE rejection
    # ------------------------------------------------------------------
    def test_twas01_prediction_twas_workflow_and_scale_validation(self) -> None:
        wf = PredictionTWASWorkflow()
        R = _ar1_ld(3, 0.5)
        w = np.array([0.4, 0.3, 0.2])
        z = np.array([3.5, 2.0, 1.0])
        res = wf.run("IL1RL1", w, z, R, weight_scale="standardized")
        expected_z = float((w @ z) / math.sqrt(float(w @ R @ w)))
        self.assertAlmostEqual(float(res.z_twas), expected_z, places=10)
        self.assertEqual(res.workflow_kind, "prediction_twas")

        # Raw genotype weights require genotype_sds
        with self.assertRaises(WorkflowValidationError) as ctx:
            wf.run("IL1RL1", w, z, R, weight_scale="raw_genotype")
        self.assertEqual(ctx.exception.error_code, "MISSING_GENOTYPE_VARIANCE_SCALING")

        sds = np.array([0.5, 0.4, 0.3])
        res_raw = wf.run("IL1RL1", w, z, R, weight_scale="raw_genotype", genotype_sds=sds)
        w_eff = w * sds
        expected_raw_z = float((w_eff @ z) / math.sqrt(float(w_eff @ R @ w_eff)))
        self.assertAlmostEqual(float(res_raw.z_twas), expected_raw_z, places=10)

    def test_e103_05_reject_prediction_weight_in_mr_and_coloc(self) -> None:
        mr_wf = MarginalCisMRWorkflow()
        bad_exp = [
            ExposureRecord(
                gene_id="SPINK5",
                variant_id="rs1",
                effect=0.40,
                se=0.05,
                p_value=1e-10,
                input_kind=ExposureInputKind.PREDICTION_WEIGHT,
            )
        ]
        with self.assertRaises(WorkflowValidationError) as ctx:
            mr_wf.run("SPINK5", bad_exp, [0.12], [0.04])
        self.assertEqual(ctx.exception.error_code, "PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT")

        coloc_contract = ColocalizationInputContract(
            gene_id="SPINK5",
            region_id="chr5:148M",
            genome_build="GRCh38",
            variant_ids=("rs1",),
            beta_exposure=(0.40,),
            se_exposure=(0.05,),
            beta_outcome=(0.12,),
            se_outcome=(0.04,),
            exposure_kind=ExposureInputKind.PREDICTION_WEIGHT,
        )
        val = coloc_contract.validate()
        self.assertFalse(val.valid)
        self.assertIn("PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT", val.errors)

    def test_e103_06_reject_synthetic_se_and_fixed_f16(self) -> None:
        mr_wf = MarginalCisMRWorkflow()
        # Classic Study 103EvA query_mashr_db_weights signature: se == abs(w)/4.0 -> F = 16
        fixed_f16 = [
            ExposureRecord(
                gene_id="FLG",
                variant_id="rs_flg",
                effect=-0.36,
                se=abs(-0.36) / 4.0,
                p_value=6.3e-5,
                input_kind=ExposureInputKind.EQTL_MARGINAL,
                uncertainty_provenance=UncertaintyProvenance.OBSERVED,
            )
        ]
        with self.assertRaises(WorkflowValidationError) as ctx:
            mr_wf.run("FLG", fixed_f16, [0.15], [0.03])
        self.assertEqual(ctx.exception.error_code, "SYNTHETIC_SE_FIXED_F16_REJECTED")

        # Explicit synthetic uncertainty provenance
        synth_prov = [
            ExposureRecord(
                gene_id="FLG",
                variant_id="rs_flg",
                effect=-0.36,
                se=0.05,
                p_value=1e-12,
                input_kind=ExposureInputKind.EQTL_MARGINAL,
                uncertainty_provenance=UncertaintyProvenance.SYNTHETIC,
            )
        ]
        with self.assertRaises(WorkflowValidationError) as ctx2:
            mr_wf.run("FLG", synth_prov, [0.15], [0.03])
        self.assertEqual(ctx2.exception.error_code, "SYNTHETIC_UNCERTAINTY_REJECTED")

    def test_twas01_splicing_workflow_preserves_junction_identity(self) -> None:
        wf = SplicingAssociationWorkflow()
        ident = MolecularPhenotypeIdentity(
            gene_id="IL1RL1",
            junction_id="chr2:102345678:102346789:clu_1234",
            molecular_phenotype="splice_junction",
            quantification_method="LeafCutter",
        )
        sqtl = [
            ExposureRecord(
                gene_id="IL1RL1",
                variant_id="rs_sqtl",
                effect=0.52,
                se=0.07,
                p_value=1e-13,
                input_kind=ExposureInputKind.SQTL_JUNCTION,
                junction_id=ident.junction_id,
            )
        ]
        res = wf.run(ident, sqtl, [0.31], [0.04])
        self.assertEqual(res.workflow_kind, "splicing_association")
        self.assertEqual(res.identity.functional_interpretation_status, FunctionalInterpretationStatus.JUNCTION_ONLY)
        self.assertEqual(res.identity.orientation_status, OrientationStatus.UNRESOLVED)
        self.assertIsNotNone(res.oriented_result)
        assert res.oriented_result is not None
        self.assertFalse(res.oriented_result.drug_efficacy_inferred)

    # ------------------------------------------------------------------
    # TWAS-02: LD-aware instrument selection
    # ------------------------------------------------------------------
    def test_twas02_ld_aware_selection_vs_distance_exploratory_and_empty_threshold(self) -> None:
        cands = [
            CandidateInstrument("rs1", "2", 100_000, "A", "G", 0.50, 0.05, 1e-23, "A", "G"),
            CandidateInstrument("rs2", "2", 105_000, "C", "T", 0.45, 0.05, 1e-19, "C", "T"),
            CandidateInstrument("rs3", "2", 500_000, "G", "A", 0.30, 0.05, 1e-9, "G", "A"),
        ]
        # rs1 and rs2 are in high LD (r=0.9 -> r^2=0.81), rs3 is independent (r=0.05)
        R = np.array(
            [
                [1.0, 0.9, 0.05],
                [0.9, 1.0, 0.04],
                [0.05, 0.04, 1.0],
            ]
        )
        pol = InstrumentSelectionPolicy(p_threshold=5e-8, r2_threshold=0.01, ld_reference_id="1KG_EUR_GRCh38")
        rep = select_instruments(cands, pol, ld_matrix=R, ld_variant_ids=["rs1", "rs2", "rs3"])
        self.assertEqual(rep.selection_mode, InstrumentSelectionMode.LD_INDEPENDENT_MR)
        self.assertFalse(rep.is_exploratory)
        self.assertEqual(rep.n_selected, 2)
        self.assertEqual(rep.selected_variant_ids, ("rs1", "rs3"))
        self.assertLessEqual(float(rep.maximum_pairwise_r2), 0.01)
        self.assertGreater(float(rep.effective_instrument_rank), 1.9)
        self.assertEqual(len(rep.ld_reference_digest), 64)

        # Missing LD + DISTANCE_PRUNED_EXPLORATORY must never be labeled LD_INDEPENDENT_MR
        pol_dist = InstrumentSelectionPolicy(
            p_threshold=5e-8,
            missing_ld_behavior=MissingLDBehavior.DISTANCE_PRUNED_EXPLORATORY,
            distance_window_bp=250_000,
        )
        rep_dist = select_instruments(cands, pol_dist, ld_matrix=None, ld_variant_ids=None)
        self.assertEqual(rep_dist.selection_mode, InstrumentSelectionMode.DISTANCE_PRUNED_EXPLORATORY)
        self.assertNotEqual(rep_dist.selection_mode, InstrumentSelectionMode.LD_INDEPENDENT_MR)
        self.assertTrue(rep_dist.is_exploratory)
        self.assertTrue(is_missing(rep_dist.maximum_pairwise_r2))

        # Empty threshold pass returns NO_INSTRUMENT_MEETS_SELECTION_POLICY (never picks strongest sub-threshold SNP)
        weak_cands = [
            CandidateInstrument("rs_weak", "2", 100_000, "A", "G", 0.05, 0.04, 0.21, "A", "G"),
        ]
        rep_empty = select_instruments(weak_cands, pol, ld_matrix=np.array([[1.0]]), ld_variant_ids=["rs_weak"])
        self.assertEqual(rep_empty.selection_mode, InstrumentSelectionMode.NO_INSTRUMENT_MEETS_SELECTION_POLICY)
        self.assertEqual(rep_empty.n_selected, 0)
        self.assertEqual(rep_empty.selected_variant_ids, ())

    # ------------------------------------------------------------------
    # TWAS-03 & TWAS-04 + E103-08: Correlated GLS-IVW & single-IV heterogeneity
    # ------------------------------------------------------------------
    def test_e103_08_correlated_gls_ivw_vs_naive_independent_and_single_iv(self) -> None:
        # 3 correlated instruments (rho=0.85) with true theta = 0.5
        R = _ar1_ld(3, 0.85)
        bx = np.array([0.40, 0.38, 0.35])
        sx = np.array([0.05, 0.05, 0.05])
        by = 0.50 * bx
        sy = np.array([0.04, 0.04, 0.04])

        res_corr = correlated_gls_ivw(bx, sx, by, sy, ld_matrix=R)
        self.assertTrue(res_corr.identifiable)
        self.assertAlmostEqual(float(res_corr.theta), 0.50, places=8)
        self.assertEqual(res_corr.covariance_rank, 3)
        self.assertLess(res_corr.effective_instrument_rank, 3.0)

        # Compare SE to naive independent IVW (R = I) -> correlated SE must be strictly larger!
        res_indep = correlated_gls_ivw(bx, sx, by, sy, ld_matrix=np.eye(3))
        self.assertGreater(float(res_corr.se), float(res_indep.se))

        # Missing LD matrix for k >= 2 must fail closed (never assume R = I)
        res_no_ld = correlated_gls_ivw(bx, sx, by, sy, ld_matrix=None)
        self.assertFalse(res_no_ld.identifiable)
        self.assertTrue(is_missing(res_no_ld.theta))
        self.assertEqual(res_no_ld.failure_reason, "MISSING_LD_MATRIX_FOR_CORRELATED_IVW")

        # Single-instrument Wald row: NOT_APPLICABLE_SINGLE_IV, never Q=0, Q_p=1, I2=0
        res_wald = correlated_gls_ivw([0.40], [0.05], [0.20], [0.04])
        self.assertTrue(res_wald.identifiable)
        self.assertEqual(res_wald.method, "wald_ratio")
        self.assertEqual(res_wald.heterogeneity_status, HeterogeneityStatus.NOT_APPLICABLE_SINGLE_IV)
        self.assertTrue(is_missing(res_wald.q_statistic))
        self.assertTrue(is_missing(res_wald.q_p_value))
        self.assertTrue(is_missing(res_wald.i_squared))

    # ------------------------------------------------------------------
    # TWAS-05 & TWAS-06 + E103-07: Selection-aware tissue inference & replication
    # ------------------------------------------------------------------
    def test_e103_07_selection_aware_multi_tissue_omnibus(self) -> None:
        # 19-gene family mimicking Study 103EvA: IL1RL1, FLG, CYSLTR2, CYSLTR1 + 15 null genes
        tissues = ["Whole_Blood", "Skin_Sun", "Skin_Not_Sun", "Lung", "CD4_T", "Spleen"]
        genes = ["IL1RL1", "FLG", "CYSLTR2", "CYSLTR1"] + [f"NULL_{i}" for i in range(15)]
        records = []

        # IL1RL1 & FLG strongly associated across tissues
        for t in tissues:
            records.append(TissueAssociationRecord("IL1RL1", t, 1e-20, 0.6, 0.06, "GTEx", "FinnGen_R12"))
            records.append(TissueAssociationRecord("FLG", t, 1e-12, -0.35, 0.05, "GTEx", "FinnGen_R12"))
            records.append(TissueAssociationRecord("CYSLTR2", t, 0.002, -0.05, 0.015, "GTEx", "FinnGen_R12"))

        # CYSLTR1: only 1 of 6 tissues is p=0.005786, others are null (~0.6) -> omnibus ACAT p ~ 0.034
        records.append(TissueAssociationRecord("CYSLTR1", "Whole_Blood", 0.005786, -0.07, 0.025, "GTEx", "FinnGen_R12"))
        for t in tissues[1:]:
            records.append(TissueAssociationRecord("CYSLTR1", t, 0.65, -0.01, 0.025, "GTEx", "FinnGen_R12"))

        for g in genes[4:]:
            for t in tissues:
                records.append(TissueAssociationRecord(g, t, 0.55, 0.005, 0.02, "GTEx", "FinnGen_R12"))

        rep = run_selection_aware_tissue_inference(records, genes, tissues, method=OmnibusMethod.ACAT)
        cys1 = rep.gene_results["CYSLTR1"]
        self.assertTrue(cys1.selection_aware)
        self.assertEqual(cys1.descriptive_top_tissue, "Whole_Blood")
        self.assertAlmostEqual(float(cys1.descriptive_top_tissue_p), 0.005786, places=6)
        # Omnibus ACAT p is substantially larger than cherry-picked best-tissue p
        self.assertGreater(float(cys1.omnibus_p), float(cys1.descriptive_top_tissue_p) * 3.0)
        # After BH across 19 genes, CYSLTR1 is NOT FDR<0.05 (unlike naive selected-table q=0.027)
        self.assertGreater(float(cys1.bh_q), 0.05)

    def test_twas06_replication_accounting_never_inflated_by_pph4_or_same_gwas(self) -> None:
        # CYSLTR2: 3 concordant skin tissues, high PP.H4=0.92, ALL against the same FinnGen_R12 GWAS
        same_gwas_records = [
            TissueAssociationRecord("CYSLTR2", "Skin_Sun", 0.001, -0.05, 0.015, "GTEx_v8", "FinnGen_R12", pp_h4=0.92),
            TissueAssociationRecord("CYSLTR2", "Skin_Not_Sun", 0.002, -0.06, 0.018, "GTEx_v8", "FinnGen_R12", pp_h4=0.88),
            TissueAssociationRecord("CYSLTR2", "TwinsUK_Skin", 0.004, -0.05, 0.017, "TwinsUK", "FinnGen_R12", pp_h4=0.85),
        ]
        acc = compute_replication_accounting("CYSLTR2", same_gwas_records)
        self.assertEqual(acc.n_nominally_associated_tissues, 3)
        self.assertEqual(acc.n_directionally_concordant_tissues, 3)
        self.assertEqual(acc.n_independent_expression_cohorts, 2)
        self.assertEqual(acc.n_independent_outcome_cohorts, 1)
        self.assertEqual(acc.n_independently_replicated_associations, 0)
        self.assertTrue(acc.shared_outcome_warning)
        self.assertTrue(acc.pp_h4_ignored_for_replication)
        self.assertEqual(acc.replication_classification, "CROSS_TISSUE_CONSISTENCY_ONLY")

        # Add a genuinely independent expression + outcome cohort pair -> 1 independent replication
        with_indep = list(same_gwas_records) + [
            TissueAssociationRecord("CYSLTR2", "Skin_Rep", 0.003, -0.055, 0.018, "eQTLGen_Rep", "UKB_AD_Indep", pp_h4=0.40)
        ]
        acc2 = compute_replication_accounting("CYSLTR2", with_indep)
        self.assertEqual(acc2.n_independent_outcome_cohorts, 2)
        self.assertEqual(acc2.n_independently_replicated_associations, 1)
        self.assertEqual(acc2.replication_classification, "INDEPENDENT_REPLICATION")

    # ------------------------------------------------------------------
    # TWAS-07 & TWAS-08: Molecular orientation & Steiger 2.0
    # ------------------------------------------------------------------
    def test_twas07_and_twas08_orientation_and_steiger_v2(self) -> None:
        ident = MolecularPhenotypeIdentity(gene_id="CYSLTR2", molecular_phenotype="gene_expression")
        oriented = orient_molecular_association(
            ident,
            raw_beta=-0.0524,
            raw_se=0.0158,
            raw_p_value=9.15e-4,
            orientation_multiplier=-1.0,
            orientation_rationale="Antagonist direction hypothesis (user-defined)",
        )
        self.assertAlmostEqual(oriented.raw_beta, -0.0524, places=6)
        self.assertAlmostEqual(float(oriented.oriented_beta), 0.0524, places=6)
        self.assertEqual(oriented.identity.orientation_status, OrientationStatus.USER_DEFINED_ORIENTATION)
        self.assertFalse(oriented.drug_efficacy_inferred)
        self.assertFalse(oriented.intervention_recommended)

        # Steiger 2.0 binary effective N: Budu-Aggrey 60,653 cases / 804,329 controls
        n_eff = compute_binary_effective_n(60_653, 804_329)
        self.assertLess(n_eff, 230_000.0)
        self.assertGreater(n_eff, 220_000.0)

        R = _ar1_ld(2, 0.7)
        st = steiger_directionality_v2(
            beta_x=[0.45, 0.40],
            se_x=[0.04, 0.04],
            beta_y=[0.06, 0.05],
            se_y=[0.015, 0.015],
            n_exposure=670,
            outcome_scale=OutcomeScale.BINARY_LIABILITY,
            n_outcome_cases=60_653,
            n_outcome_controls=804_329,
            outcome_prevalence=0.10,
            ld_matrix=R,
        )
        self.assertTrue(st.is_diagnostic_only)
        self.assertEqual(st.direction, "EXPOSURE_TO_OUTCOME")
        self.assertAlmostEqual(float(st.n_outcome_effective), n_eff, places=2)
        self.assertAlmostEqual(st.n_outcome_total, 864_982.0, places=1)
        self.assertLess(st.effective_instrument_rank, 2.0)

    # ------------------------------------------------------------------
    # E103-23 & E103-24: Fail-closed promotion gate & clinical annotation lock
    # ------------------------------------------------------------------
    def test_e103_23_and_e103_24_fail_closed_gates_and_clinical_lock(self) -> None:
        # E103-23: Missing validation check cannot promote
        res_missing = evaluate_promotion_gate(
            {
                "association": GateCheckState.PASS,
                "colocalization": GateCheckState.MISSING,
                "ld_audit": GateCheckState.PASS,
            }
        )
        self.assertFalse(res_missing.can_promote)
        self.assertIn("colocalization:MISSING", res_missing.blocking_checks)

        # E103-24: Clinical annotation cannot alter promotion outcome
        clin = [H3ClinicalEvidence("IL1RL1", "FDA", "Dupilumab", "Clinical trial note")]
        res_with_clin = evaluate_promotion_gate(
            {
                "association": GateCheckState.PASS,
                "colocalization": GateCheckState.UNDERPOWERED,
            },
            clinical_annotations=clin,
        )
        self.assertFalse(res_with_clin.can_promote)
        self.assertTrue(res_with_clin.clinical_annotation_ignored)
        self.assertEqual(res_with_clin.bar_increment, 0)

    # ------------------------------------------------------------------
    # CLI subcommands (Section 14.2)
    # ------------------------------------------------------------------
    def test_cli_v300_audit_subcommands(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1. validate-exposures (pass & fail)
            exp_ok = tdp / "exp_ok.json"
            exp_ok.write_text(
                json.dumps(
                    {
                        "exposures": [
                            {
                                "gene_id": "IL1RL1",
                                "variant_id": "rs1",
                                "effect": 0.45,
                                "se": 0.05,
                                "p_value": 1e-19,
                                "input_kind": "eqtl_marginal",
                                "uncertainty_provenance": "observed",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            r1 = subprocess.run(
                [sys.executable, "-m", "enter_twas.cli", "validate-exposures", str(exp_ok)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            self.assertTrue(json.loads(r1.stdout)["passed"])

            exp_bad = tdp / "exp_bad.json"
            exp_bad.write_text(
                json.dumps(
                    {
                        "exposures": [
                            {
                                "gene_id": "SPINK5",
                                "variant_id": "rs_w",
                                "effect": 0.40,
                                "se": 0.10,
                                "p_value": 6.3e-5,
                                "input_kind": "prediction_weight",
                                "uncertainty_provenance": "synthetic",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            r1b = subprocess.run(
                [sys.executable, "-m", "enter_twas.cli", "validate-exposures", str(exp_bad)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1b.returncode, 1)
            self.assertFalse(json.loads(r1b.stdout)["passed"])

            # 2. audit-instruments
            ins_path = tdp / "ins.json"
            ins_path.write_text(
                json.dumps(
                    {
                        "policy": {"p_threshold": 5e-8, "r2_threshold": 0.01, "ld_reference_id": "EUR"},
                        "candidates": [
                            {"variant_id": "rs1", "chrom": "2", "pos": 100000, "effect_allele": "A", "other_allele": "G", "beta": 0.5, "se": 0.05, "p_value": 1e-20}
                        ],
                        "ld_matrix": [[1.0]],
                        "ld_variant_ids": ["rs1"],
                    }
                ),
                encoding="utf-8",
            )
            r2 = subprocess.run(
                [sys.executable, "-m", "enter_twas.cli", "audit-instruments", str(ins_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, msg=r2.stderr)
            self.assertEqual(json.loads(r2.stdout)["selection_mode"], "LD_INDEPENDENT_MR")

            # 3. audit-selection
            sel_path = tdp / "sel.json"
            sel_path.write_text(
                json.dumps(
                    {
                        "prespecified_genes": ["IL1RL1", "CYSLTR1"],
                        "prespecified_tissues": ["Whole_Blood", "Skin"],
                        "method": "acat",
                        "records": [
                            {"gene_id": "IL1RL1", "tissue": "Whole_Blood", "p_value": 1e-12, "beta": 0.5, "se": 0.07},
                            {"gene_id": "IL1RL1", "tissue": "Skin", "p_value": 1e-10, "beta": 0.4, "se": 0.06},
                            {"gene_id": "CYSLTR1", "tissue": "Whole_Blood", "p_value": 0.005, "beta": -0.07, "se": 0.025},
                            {"gene_id": "CYSLTR1", "tissue": "Skin", "p_value": 0.70, "beta": -0.01, "se": 0.025},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            r3 = subprocess.run(
                [sys.executable, "-m", "enter_twas.cli", "audit-selection", str(sel_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r3.returncode, 0, msg=r3.stderr)
            self.assertEqual(json.loads(r3.stdout)["n_genes_tested"], 2)

            # 4. audit-replication
            rep_path = tdp / "rep.json"
            rep_path.write_text(
                json.dumps(
                    {
                        "records": [
                            {"gene_id": "CYSLTR2", "tissue": "Skin_Sun", "p_value": 0.001, "beta": -0.05, "se": 0.015, "expression_cohort_id": "GTEx", "outcome_cohort_id": "FinnGen_R12", "pp_h4": 0.90},
                            {"gene_id": "CYSLTR2", "tissue": "Skin_Not_Sun", "p_value": 0.002, "beta": -0.06, "se": 0.018, "expression_cohort_id": "GTEx", "outcome_cohort_id": "FinnGen_R12", "pp_h4": 0.85},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            r4 = subprocess.run(
                [sys.executable, "-m", "enter_twas.cli", "audit-replication", str(rep_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r4.returncode, 0, msg=r4.stderr)
            rep_out = json.loads(r4.stdout)
            self.assertEqual(rep_out["genes"]["CYSLTR2"]["n_independently_replicated_associations"], 0)
            self.assertEqual(rep_out["genes"]["CYSLTR2"]["replication_classification"], "CROSS_TISSUE_CONSISTENCY_ONLY")


if __name__ == "__main__":
    unittest.main()
