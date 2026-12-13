"""End-to-End Enter-TWAS v2.0.0 Pipeline Orchestrator (Stages 1-6 + LD-Aware GeneSetEngine + Harmonized File Entry).

Upgrades for v2.0.0:
  - TWAS-001: Forwards `require_comparator_ld_for_h2` and `require_convergence_for_h2` from RunConfig.
  - TWAS-003 & §15: Forwards fine-mapping `converged` and `ld_kriging_mismatch` into DualLedgerExporter.
  - TWAS-006 & §7.2: Propagates `fitted_gene_mask` from `run_from_files` so failed weight fits never enter
    joint inference as zero columns, and logs summary-only evidence ceiling metadata.
  - TWAS-007 & §32.2: Finalizes `stage_manifest` BEFORE export and hashes in-memory eQTL inputs.
  - TWAS-008 & TWAS-009: Binds multi-block gene deduplication (`GeneStatistic`) to exact block covariance
    under `RunConfig.multi_block_gene_policy` (default `PREDECLARED_BLOCK`, order-invariant).
  - TWAS-014: Safely skips Stage 5 cross-ancestry when `enable_experimental=False` (`ancestry_engine is None`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cascade import BackwardIntertwinerCascade, CascadeResult
from .cat0 import CrossAncestryResult
from .experimental import CAT0AncestryCurvature
from .finemap import BlockFineMapResult, TowerCutJointSuSiE
from .genesets import GeneSetEngine, GeneSetRecord
from .governance import summary_mode_evidence_ceiling
from .io import (
    check_deletion_trace_overlap,
    check_sample_complexity,
    harmonize_alleles,
    load_gwas_sumstats,
    load_ld_matrix,
)
from .ld_audit import FramePerturbLDMonitor
from .ledger import DualLedgerExporter, LedgerRecord, canonical_content_sha256
from .types import (
    BiologicalCone,
    GeneStatistic,
    H3ClinicalEvidence,
    LDBlockInput,
    MissingReason,
    MissingSentinel,
    MultiBlockGenePolicy,
    RunConfig,
    TypedEffect,
    is_missing,
)
from .weights import HuberVoronoiWeightFitter


@dataclass
class PipelineOutput:
    """Complete auditable output of an Enter-TWAS v2.0.0 run."""

    block_results: List[BlockFineMapResult]
    cascade_results: Dict[str, CascadeResult]
    cross_ancestry_result: Optional[CrossAncestryResult]
    gene_set_results: List[GeneSetRecord]
    ledger_records: List[LedgerRecord]
    stage_manifest: Dict[str, Any]
    deviations: List[str]
    run_log: List[str]
    exported_files: Dict[str, str]


class EnterTWASPipeline:
    """Orchestrates Stages 1-6, LD-aware GeneSetEngine, and transactional Dual-Ledger export."""

    def __init__(
        self,
        weight_fitter: Optional[HuberVoronoiWeightFitter] = None,
        ld_monitor: Optional[FramePerturbLDMonitor] = None,
        cascade: Optional[BackwardIntertwinerCascade] = None,
        finemapper: Optional[TowerCutJointSuSiE] = None,
        ancestry_engine: Optional[CAT0AncestryCurvature] = None,
        geneset_engine: Optional[GeneSetEngine] = None,
        exporter: Optional[DualLedgerExporter] = None,
        run_config: Optional[RunConfig] = None,
    ) -> None:
        self.run_config = run_config or RunConfig()
        self.weight_fitter = weight_fitter or HuberVoronoiWeightFitter(
            huber_k=self.run_config.huber_k,
            lambda1=self.run_config.lambda1,
            lambda2=self.run_config.lambda2,
            cv_folds=self.run_config.cv_folds,
        )
        self.ld_monitor = ld_monitor or FramePerturbLDMonitor(
            max_shrinkage_rho=self.run_config.max_shrinkage_rho,
            eps_threshold=self.run_config.ld_eps_threshold,
        )
        self.cascade = cascade or BackwardIntertwinerCascade()
        self.finemapper = finemapper or TowerCutJointSuSiE(
            alpha_level1=self.run_config.alpha_level1,
            alpha_level2=self.run_config.gw_fdr_q,
            n_effects_L=self.run_config.susie_L,
            prior_var_gene=self.run_config.prior_gene_weight,
            prior_var_snp=self.run_config.prior_snp_weight,
            use_group_prior_em=self.run_config.use_group_prior_em,
            cs_coverage=self.run_config.cs_coverage,
            cs_min_purity=self.run_config.cs_purity_threshold,
            ld_monitor=self.ld_monitor,
        )
        self.ancestry_engine = (
            ancestry_engine
            if ancestry_engine is not None
            else (CAT0AncestryCurvature() if self.run_config.enable_experimental else None)
        )
        self.geneset_engine = geneset_engine or GeneSetEngine(
            hub_share_thresh=self.run_config.hub_share_threshold
        )
        # TWAS-001: Forward ALL relevant RunConfig thresholds & governance flags to DualLedgerExporter
        self.exporter = exporter or DualLedgerExporter(
            min_f_stat=self.run_config.f_stat_threshold,
            min_pip=self.run_config.pip_threshold,
            min_pph4=self.run_config.pph4_threshold,
            max_ld_eps_g=self.run_config.ld_eps_threshold,
            require_coloc_for_h2=self.run_config.require_coloc_for_h2,
            require_cs_purity_for_h2=self.run_config.require_cs_purity_for_h2,
            require_comparator_ld_for_h2=self.run_config.require_comparator_ld_for_h2,
            require_convergence_for_h2=self.run_config.require_convergence_for_h2,
            min_cv_r2=self.run_config.cv_r2_min,
            max_cv_p=self.run_config.cv_p_max,
            run_config=self.run_config,
        )

    @staticmethod
    def _select_multiblock_gene_stats(
        block_results: Sequence[BlockFineMapResult],
        policy: str = MultiBlockGenePolicy.PREDECLARED_BLOCK.value,
    ) -> Tuple[Dict[str, GeneStatistic], List[str]]:
        """TWAS-008 & TWAS-009: Select one GeneStatistic per gene bound to its exact block & covariance index."""
        by_gene: Dict[str, List[Tuple[str, int, Any]]] = {}
        for br in block_results:
            idx_map = {g: i for i, g in enumerate(br.gene_order)}
            for g, zval in br.gene_zscores.items():
                by_gene.setdefault(g, []).append((br.block_id, idx_map.get(g, -1), zval))

        selected: Dict[str, GeneStatistic] = {}
        dup_genes: List[str] = []
        for g, entries in by_gene.items():
            if len(entries) > 1:
                dup_genes.append(g)
            # Sort canonically by block_id so block input order reversal never changes selection
            canon = sorted(entries, key=lambda x: x[0])
            valid_entries = [e for e in canon if not is_missing(e[2])]
            if not valid_entries:
                bid, cov_i, zv = canon[0]
            elif policy == MultiBlockGenePolicy.EXPLORATORY_MAX_ABS.value:
                bid, cov_i, zv = max(valid_entries, key=lambda e: (abs(float(e[2])), -canon.index(e)))
            else:
                # PREDECLARED_BLOCK / PRIMARY_MODEL: deterministic canonical block_id order
                bid, cov_i, zv = valid_entries[0]
            selected[g] = GeneStatistic(
                gene_id=g,
                block_id=bid,
                tissue_id="pan-tissue",
                model_id=f"{bid}::{g}",
                z_score=zv,
                covariance_index=(cov_i if cov_i >= 0 else None),
                selection_policy=policy,
            )
        return selected, sorted(dup_genes)

    @staticmethod
    def _assemble_geneset_corr(
        block_results: Sequence[BlockFineMapResult],
        gene_sets: Dict[str, Sequence[str]],
        gene_stats: Dict[str, Any],
    ) -> Dict[str, np.ndarray]:
        """Build block-diagonal gene-gene LD matrices Omega aligned to the exact selected block per gene."""
        omega_by_block: Dict[str, Tuple[Dict[str, int], np.ndarray]] = {}
        for br in block_results:
            if br.gene_ld_omega is not None and len(br.gene_order) == br.gene_ld_omega.shape[0]:
                omega_by_block[br.block_id] = ({g: idx for idx, g in enumerate(br.gene_order)}, br.gene_ld_omega)

        # Support both Dict[str, GeneStatistic] and legacy Dict[str, MaybeFloat]
        gene_loc: Dict[str, Tuple[str, int, np.ndarray]] = {}
        gene_z_lookup: Dict[str, Any] = {}
        for g, val in gene_stats.items():
            if isinstance(val, GeneStatistic):
                gene_z_lookup[g] = val.z_score
                if val.block_id in omega_by_block:
                    idx_map, om = omega_by_block[val.block_id]
                    if g in idx_map:
                        gene_loc[g] = (val.block_id, idx_map[g], om)
            else:
                gene_z_lookup[g] = val

        if not gene_loc:
            for br in block_results:
                if br.gene_ld_omega is not None and len(br.gene_order) == br.gene_ld_omega.shape[0]:
                    for idx, g in enumerate(br.gene_order):
                        if g not in gene_loc:
                            gene_loc[g] = (br.block_id, idx, br.gene_ld_omega)

        out: Dict[str, np.ndarray] = {}
        for set_id, members in gene_sets.items():
            obs = [g for g in dict.fromkeys(members) if g in gene_z_lookup and not is_missing(gene_z_lookup[g])]
            k = len(obs)
            if k < 2:
                continue
            mat = np.eye(k, dtype=float)
            for i in range(k):
                for j in range(i + 1, k):
                    li = gene_loc.get(obs[i])
                    lj = gene_loc.get(obs[j])
                    if li is not None and lj is not None and li[0] == lj[0]:
                        rij = float(li[2][li[1], lj[1]])
                        mat[i, j] = mat[j, i] = float(np.clip(rij, -1.0, 1.0))
            out[set_id] = mat
        return out

    def run(
        self,
        blocks: Sequence[LDBlockInput],
        gene_f_stats: Optional[Dict[str, Any]] = None,
        gene_pph4: Optional[Dict[str, Any]] = None,
        gene_cv_r2: Optional[Dict[str, Any]] = None,
        gene_cv_p: Optional[Dict[str, Any]] = None,
        gene_layer_effects: Optional[Dict[str, Dict[str, TypedEffect]]] = None,
        gene_h3_clinical: Optional[Dict[str, Sequence[H3ClinicalEvidence]]] = None,
        ancestry_profiles: Optional[Dict[str, np.ndarray]] = None,
        ancestry_ses: Optional[Dict[str, np.ndarray]] = None,
        gene_sets: Optional[Dict[str, Sequence[str]]] = None,
        gene_set_cone: Optional[BiologicalCone] = None,
        output_dir: Optional[str] = None,
        cache_paths: Sequence[str | Path] = (),
        input_files: Sequence[str | Path] = (),
        extra_deviations: Sequence[str] = (),
        extra_run_log: Sequence[str] = (),
        study_name: str = "Enter-TWAS",
        stage_manifest_overrides: Optional[Dict[str, Any]] = None,
        input_content_hashes: Optional[Dict[str, str]] = None,
        extra_metadata_overrides: Optional[Dict[str, Any]] = None,
    ) -> PipelineOutput:
        f_map = gene_f_stats or {}
        pph4_map = gene_pph4 or {}
        cv_r2_map = gene_cv_r2 or {}
        cv_p_map = gene_cv_p or {}
        layer_map = gene_layer_effects or {}
        h3_map = gene_h3_clinical or {}

        deviations: List[str] = list(extra_deviations)
        run_log: List[str] = list(extra_run_log)
        stage_manifest: Dict[str, Any] = {
            "Stage1_Weights": "PRECOMPUTED_IN_BLOCKS",
            "Stage2_LDAudit": "EXECUTED_PER_BLOCK_AND_PER_GENE_EPS_G",
            "Stage3_Cascade": "EXECUTED" if layer_map else "SKIPPED_NO_LAYER_EFFECTS",
            "Stage4_FineMap": "EXECUTED_BH_LEVEL1_AND_EB_SUSIE",
            "Stage5_CrossAncestry": "SKIPPED_NO_ANCESTRY_PROFILES",
            "Stage6_DualLedger": "EXECUTED",
            "GeneSetEngine": "EXECUTED_LD_AWARE_GLS" if gene_sets else "SKIPPED_NO_GENE_SETS",
        }
        if stage_manifest_overrides:
            stage_manifest.update(stage_manifest_overrides)

        block_results = self.finemapper.run_genome_wide(blocks)
        n_surv = sum(1 for r in block_results if r.survived_tower_cut)
        run_log.append(f"Stage 4 evaluated {len(block_results)} LD blocks; {n_surv} survived BH Level-1 screen.")

        # TWAS-014: Guard experimental ancestry engine when enable_experimental=False
        anc_res: Optional[CrossAncestryResult] = None
        if ancestry_profiles and len(ancestry_profiles) >= 2:
            if self.ancestry_engine is None:
                stage_manifest["Stage5_CrossAncestry"] = "SKIPPED_EXPERIMENTAL_DISABLED"
                run_log.append("Stage 5 cross-ancestry skipped: enable_experimental=False (experimental quarantine).")
            else:
                anc_res = self.ancestry_engine.compute_kappa_anc(ancestry_profiles, ancestry_ses=ancestry_ses)
                stage_manifest["Stage5_CrossAncestry"] = f"EXECUTED_{anc_res.status}"
                run_log.append(f"Stage 5 cross-ancestry completed (status={anc_res.status}, K={anc_res.n_ancestries}).")

        blk_lookup = {b.block_id: b for b in blocks}
        cascade_results: Dict[str, CascadeResult] = {}
        ledger_records: List[LedgerRecord] = []

        for blk_res in block_results:
            blk_in = blk_lookup[blk_res.block_id]
            if blk_res.ld_variance_inflation_applied:
                deviations.append(
                    f"Block {blk_res.block_id}: LD {blk_res.ld_mismatch_type} ({blk_res.ld_audit_mode}) "
                    f"triggered ld_inflation_factor={blk_res.ld_inflation_factor:.3f}."
                )
            if blk_res.glassy_ld_jamming:
                deviations.append(
                    f"Block {blk_res.block_id}: advisory TAP spectral radius flag "
                    f"(tap_max_eig={blk_res.tap_max_eig:.3f} >= 1.0)."
                )
            if blk_res.status == "FITTED" and blk_res.converged is False:
                deviations.append(
                    f"Block {blk_res.block_id}: SuSiE-RSS did not converge within {blk_res.n_iter} iterations; H2 blocked."
                )

            pure_cs_gene_set = set(blk_res.credible_set_genes)
            for gene_id, pip in blk_res.gene_pips.items():
                g_cone = blk_in.gene_cones.get(gene_id) if blk_in.gene_cones else None
                cone_key = g_cone.canonical_key if g_cone is not None else "default"

                tz = blk_res.gene_zscores.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "Z missing"))
                tp = blk_res.gene_pvals.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "P missing"))
                eps_g = blk_res.gene_eps_g.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "eps_g missing"))

                cone_eval = gene_id in layer_map
                prim_disc = False
                if cone_eval and not is_missing(tz):
                    c_res = self.cascade.pull_backward(
                        gene_id=gene_id,
                        layer_effects=layer_map[gene_id],
                        trait_z=float(tz),  # type: ignore[arg-type]
                        primary_cone=g_cone,
                    )
                    cas_key = gene_id if gene_id not in cascade_results else f"{blk_res.block_id}::{gene_id}"
                    cascade_results[cas_key] = c_res
                    prim_disc = c_res.primary_cone_discordance
                    if c_res.quarantined_layers:
                        run_log.append(
                            f"Gene {gene_id}: monotone per-layer quarantine excluded {c_res.quarantined_layers}."
                        )
                    if prim_disc:
                        deviations.append(f"Gene {gene_id}: primary-cone sign discordance quarantined.")

                f_val = f_map.get(gene_id, MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{gene_id} lacks F-stat"))
                pph4_val = pph4_map.get(gene_id, MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{gene_id} lacks PP.H4"))
                cv_r2 = cv_r2_map.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "no CV R2"))
                cv_p = cv_p_map.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "no CV p"))
                in_cs: Optional[bool] = (gene_id in pure_cs_gene_set) if blk_res.status == "FITTED" else None

                # TWAS-003 & §15: Forward converged and ld_kriging_mismatch into classify_record
                rec = self.exporter.classify_record(
                    gene_id=gene_id,
                    block_id=blk_res.block_id,
                    fit_status=blk_res.status,
                    pip=pip,
                    f_stat=f_val,
                    pp_h4=pph4_val,
                    ld_eps_g=eps_g,
                    twas_z=tz,
                    twas_p=tp,
                    gw_bh_pass=blk_res.gene_gw_bh_pass.get(gene_id),
                    selective_bh_pass=blk_res.gene_selective_bh_pass.get(gene_id),
                    primary_cone_discordance=prim_disc,
                    cone_evaluated=cone_eval,
                    glassy_ld_jamming=blk_res.glassy_ld_jamming,
                    in_pure_cs=in_cs,
                    cv_r2=cv_r2,
                    cv_p=cv_p,
                    cone_key=cone_key,
                    h3_clinical=h3_map.get(gene_id),
                    ld_kriging_mismatch=blk_res.ld_kriging_mismatch,
                    converged=blk_res.converged,
                )
                ledger_records.append(rec)

        # TWAS-008 & TWAS-009: Policy-governed multi-block gene selection + exact block covariance binding
        gs_records: List[GeneSetRecord] = []
        if gene_sets:
            policy = self.run_config.multi_block_gene_policy
            selected_stats, dup_genes = self._select_multiblock_gene_stats(block_results, policy=policy)
            if dup_genes:
                deviations.append(f"Multi-block genes resolved via policy={policy}: {dup_genes}")
            gene_z_dedup = {g: st.z_score for g, st in selected_stats.items()}
            gs_corr = self._assemble_geneset_corr(block_results, gene_sets, selected_stats)
            gs_cone = gene_set_cone or BiologicalCone("pan-tissue", "pathway", "adult", "disease-liability")
            gs_records = self.geneset_engine.evaluate_sets(
                gene_z_dedup, gene_sets, cone=gs_cone, gene_corr=gs_corr
            )

        # Hash in-memory inputs for reproducibility if not already provided
        content_hashes: Dict[str, str] = dict(input_content_hashes or {})
        if f_map and "gene_f_stats_sha256" not in content_hashes:
            content_hashes["gene_f_stats_sha256"] = canonical_content_sha256(f_map)
        if pph4_map and "gene_pph4_sha256" not in content_hashes:
            content_hashes["gene_pph4_sha256"] = canonical_content_sha256(pph4_map)

        extra_meta: Dict[str, Any] = {
            "cross_ancestry_status": anc_res.status if anc_res else None,
            "n_gene_sets": len(gs_records),
            "multi_block_gene_policy": self.run_config.multi_block_gene_policy,
            "evidence_policy": self.run_config.evidence_policy,
        }
        if extra_metadata_overrides:
            extra_meta.update(extra_metadata_overrides)

        exported: Dict[str, str] = {}
        if output_dir:
            from . import __version__
            exported = self.exporter.export_all(
                records=ledger_records,
                output_dir=output_dir,
                study_name=study_name,
                package_version=__version__,
                deviations=deviations,
                run_log=run_log,
                stage_manifest=stage_manifest,
                extra_metadata=extra_meta,
                cache_paths=cache_paths,
                input_files=input_files,
                input_content_hashes=content_hashes,
            )

        return PipelineOutput(
            block_results=block_results,
            cascade_results=cascade_results,
            cross_ancestry_result=anc_res,
            gene_set_results=gs_records,
            ledger_records=ledger_records,
            stage_manifest=stage_manifest,
            deviations=deviations,
            run_log=run_log,
            exported_files=exported,
        )

    def run_from_files(
        self,
        gwas_path: str | Path,
        ref_snps_path: str | Path,
        ld_matrix_path: str | Path,
        eqtl_by_gene: Dict[str, Any],
        n_ref: int,
        n_eqtl: int,
        block_id: str = "FILE_BLOCK_1",
        output_dir: Optional[str] = None,
        study_name: str = "Enter-TWAS-FileRun",
    ) -> PipelineOutput:
        """End-to-end file entry point with full allele harmonization, matrix-level missingness,
        in-memory eQTL content hashing, and finalized pre-export stage_manifest (TWAS-006, TWAS-007)."""
        import pandas as pd

        extra_dev: List[str] = []
        extra_log: List[str] = []

        gwas_df = load_gwas_sumstats(gwas_path)
        n_nonfinite = int(gwas_df.attrs["n_nonfinite_dropped"]) if "n_nonfinite_dropped" in gwas_df.attrs else 0
        if n_nonfinite > 0:
            extra_dev.append(f"GWAS loader dropped {n_nonfinite} non-finite rows from {Path(gwas_path).name}.")

        ref_df = pd.read_csv(ref_snps_path, sep="\t" if str(ref_snps_path).endswith(".tsv") else ",")
        R, ld_diag = load_ld_matrix(ld_matrix_path, ref_df=ref_df, return_diagnostics=True)
        extra_log.append(f"Loaded LD matrix {Path(ld_matrix_path).name}: shape={R.shape}, lambda_min={ld_diag['lambda_min']:.4e}.")

        aligned_z, gwas_stats = harmonize_alleles(ref_df, gwas_df, value_col="Z")
        extra_log.append(f"GWAS harmonization: {gwas_stats}")

        ov = check_deletion_trace_overlap(aligned_z)
        if not ov["passed"]:
            extra_dev.append(f"DELETION_TRACE_FAILURE: GWAS-reference overlap {ov['coverage']:.2%} below threshold.")
        keep = aligned_z.valid_mask
        p_keep = int(np.sum(keep))
        if p_keep < 2:
            raise ValueError("Fewer than 2 harmonized GWAS SNPs overlap the reference panel.")

        sc = check_sample_complexity(n_ref=n_ref, p_snps=p_keep)
        if not sc["passed"]:
            extra_dev.append(f"UNDERPOWERED_REFERENCE: n_ref={n_ref} vs p={p_keep} ({sc['reason']}).")

        z_vec = aligned_z.valid_values()
        R_sub = R[np.ix_(keep, keep)]
        ref_sub = ref_df.iloc[np.where(keep)[0]].reset_index(drop=True)

        gene_ids = list(eqtl_by_gene.keys())
        W = np.zeros((p_keep, len(gene_ids)), dtype=float)
        fitted_gene_mask = np.zeros(len(gene_ids), dtype=bool)
        gene_f_stats: Dict[str, Any] = {}
        eqtl_serializable: Dict[str, Any] = {}

        for j, g in enumerate(gene_ids):
            eq_obj = eqtl_by_gene[g]
            if isinstance(eq_obj, pd.DataFrame):
                aligned_eq, eq_stats = harmonize_alleles(ref_sub, eq_obj, value_col="Z")
                extra_log.append(f"eQTL harmonization ({g}): {eq_stats}")
                ez_sub = list(aligned_eq)
                eqtl_serializable[g] = eq_obj.to_dict(orient="list")
            else:
                extra_dev.append(f"Gene {g}: raw unharmonized eQTL Z sequence supplied; prefer DataFrame with A1/A2.")
                ez_sub = [eq_obj[i] for i in range(len(keep)) if keep[i]]
                eqtl_serializable[g] = list(ez_sub)

            w_res = self.weight_fitter.fit_summary(ez_sub, R_sub, n_eqtl=n_eqtl)
            if isinstance(w_res.weights, MissingSentinel):
                extra_dev.append(f"Gene {g}: WEIGHT_FIT_FAILED ({w_res.weights.detail}).")
                gene_f_stats[g] = MissingSentinel(MissingReason.WEIGHT_FIT_FAILED, w_res.weights.detail)
                fitted_gene_mask[j] = False
            else:
                W[:, j] = w_res.weights
                gene_f_stats[g] = w_res.f_stat
                fitted_gene_mask[j] = True

        # §7.2: Document explicit summary-only evidence ceiling when F-stats are unavailable
        ceiling = summary_mode_evidence_ceiling(has_external_predictivity=False)
        extra_log.append(f"Summary-mode evidence ceiling: {ceiling['policy_mode']} (max_tier={ceiling['maximum_eligible_tier']}).")

        eqtl_hash = canonical_content_sha256(eqtl_serializable)
        weights_hash = canonical_content_sha256({
            "gene_ids": gene_ids,
            "fitted_gene_mask": fitted_gene_mask.tolist(),
            "weights_round8": np.round(W, 8).tolist(),
        })

        blk = LDBlockInput(
            block_id=block_id,
            z_gwas=z_vec,
            ld_ref=R_sub,
            grex_weights=W,
            gene_ids=gene_ids,
            snp_ids=ref_sub["SNP"].astype(str).tolist(),
            n_ref=n_ref,
            fitted_gene_mask=fitted_gene_mask,
        )
        # TWAS-007: Pass finalized stage_manifest_overrides BEFORE export_all() runs
        return self.run(
            blocks=[blk],
            gene_f_stats=gene_f_stats,
            output_dir=output_dir,
            input_files=[gwas_path, ref_snps_path, ld_matrix_path],
            extra_deviations=extra_dev,
            extra_run_log=extra_log,
            study_name=study_name,
            stage_manifest_overrides={"Stage1_Weights": "EXECUTED_SUMMARY_FISTA_FROM_FILES"},
            input_content_hashes={"eqtl_in_memory_sha256": eqtl_hash, "weight_matrix_sha256": weights_hash},
            extra_metadata_overrides={"summary_evidence_ceiling": ceiling},
        )
