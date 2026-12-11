"""End-to-End Enter-TWAS v1.1.0 Pipeline Orchestrator (Stages 1-6 + LD-Aware GeneSetEngine + Harmonized File Entry)."""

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
from .io import (
    check_deletion_trace_overlap,
    check_sample_complexity,
    harmonize_alleles,
    load_gwas_sumstats,
    load_ld_matrix,
)
from .ld_audit import FramePerturbLDMonitor
from .ledger import DualLedgerExporter, LedgerRecord
from .types import (
    BiologicalCone,
    H3ClinicalEvidence,
    LDBlockInput,
    MissingReason,
    MissingSentinel,
    RunConfig,
    TypedEffect,
    is_missing,
)
from .weights import HuberVoronoiWeightFitter


@dataclass
class PipelineOutput:
    """Complete auditable output of an Enter-TWAS v1.1.0 run."""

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
    """Orchestrates Stages 1-6, LD-aware GeneSetEngine, and atomic Dual-Ledger export."""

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
        self.exporter = exporter or DualLedgerExporter(
            min_f_stat=self.run_config.f_stat_threshold,
            min_pip=self.run_config.pip_threshold,
            min_pph4=self.run_config.pph4_threshold,
            max_ld_eps_g=self.run_config.ld_eps_threshold,
            require_coloc_for_h2=self.run_config.require_coloc_for_h2,
            require_cs_purity_for_h2=self.run_config.require_cs_purity_for_h2,
            min_cv_r2=self.run_config.cv_r2_min,
            max_cv_p=self.run_config.cv_p_max,
            run_config=self.run_config,
        )

    @staticmethod
    def _assemble_geneset_corr(
        block_results: Sequence[BlockFineMapResult],
        gene_sets: Dict[str, Sequence[str]],
        gene_z_by_id: Dict[str, Any],
    ) -> Dict[str, np.ndarray]:
        """Build block-diagonal gene-gene LD matrices Omega for each gene set from fitted/screened blocks."""
        # Map gene_id -> (block_id, local_idx, omega)
        gene_loc: Dict[str, Tuple[str, int, np.ndarray]] = {}
        for br in block_results:
            if br.gene_ld_omega is not None and len(br.gene_order) == br.gene_ld_omega.shape[0]:
                for idx, g in enumerate(br.gene_order):
                    if g not in gene_loc:
                        gene_loc[g] = (br.block_id, idx, br.gene_ld_omega)

        out: Dict[str, np.ndarray] = {}
        for set_id, members in gene_sets.items():
            obs = [g for g in dict.fromkeys(members) if g in gene_z_by_id and not is_missing(gene_z_by_id[g])]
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

        block_results = self.finemapper.run_genome_wide(blocks)
        n_surv = sum(1 for r in block_results if r.survived_tower_cut)
        run_log.append(f"Stage 4 evaluated {len(block_results)} LD blocks; {n_surv} survived BH Level-1 screen.")

        anc_res: Optional[CrossAncestryResult] = None
        if ancestry_profiles and len(ancestry_profiles) >= 2:
            anc_res = self.ancestry_engine.compute_kappa_anc(ancestry_profiles, ancestry_ses=ancestry_ses)
            stage_manifest["Stage5_CrossAncestry"] = f"EXECUTED_{anc_res.status}"
            run_log.append(f"Stage 5 cross-ancestry completed (status={anc_res.status}, K={anc_res.n_ancestries}).")

        blk_lookup = {b.block_id: b for b in blocks}
        cascade_results: Dict[str, CascadeResult] = {}
        ledger_records: List[LedgerRecord] = []
        # S7 fix: Key gene Z-scores by (gene_id, block_id) to prevent silent cross-block overwrites
        gene_z_by_pair: Dict[Tuple[str, str], Any] = {}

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

            pure_cs_gene_set = set(blk_res.credible_set_genes)
            for gene_id, pip in blk_res.gene_pips.items():
                g_cone = blk_in.gene_cones.get(gene_id) if blk_in.gene_cones else None
                cone_key = g_cone.canonical_key if g_cone is not None else "default"

                tz = blk_res.gene_zscores.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "Z missing"))
                tp = blk_res.gene_pvals.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "P missing"))
                eps_g = blk_res.gene_eps_g.get(gene_id, MissingSentinel(MissingReason.NOT_EVALUATED, "eps_g missing"))
                gene_z_by_pair[(gene_id, blk_res.block_id)] = tz

                cone_eval = gene_id in layer_map
                prim_disc = False
                if cone_eval and not is_missing(tz):
                    c_res = self.cascade.pull_backward(
                        gene_id=gene_id,
                        layer_effects=layer_map[gene_id],
                        trait_z=float(tz),  # type: ignore[arg-type]
                        primary_cone=g_cone,
                    )
                    cas_key = gene_id if gene_id not in cascade_results else f"{blk.block_id}::{gene_id}"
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
                )
                ledger_records.append(rec)

        # Optional LD-aware GeneSetEngine (retain strongest |Z| per unique gene if multi-block, log if duplicate)
        gs_records: List[GeneSetRecord] = []
        if gene_sets:
            gene_z_dedup: Dict[str, Any] = {}
            dup_genes: List[str] = []
            for (gid, _bid), val in gene_z_by_pair.items():
                if gid not in gene_z_dedup:
                    gene_z_dedup[gid] = val
                else:
                    dup_genes.append(gid)
                    if not is_missing(val) and (is_missing(gene_z_dedup[gid]) or abs(float(val)) > abs(float(gene_z_dedup[gid]))):
                        gene_z_dedup[gid] = val
            if dup_genes:
                deviations.append(f"Multi-block genes deduplicated by max |Z| for GeneSetEngine: {sorted(set(dup_genes))}")
            gs_corr = self._assemble_geneset_corr(block_results, gene_sets, gene_z_dedup)
            gs_cone = gene_set_cone or BiologicalCone("pan-tissue", "pathway", "adult", "disease-liability")
            gs_records = self.geneset_engine.evaluate_sets(
                gene_z_dedup, gene_sets, cone=gs_cone, gene_corr=gs_corr
            )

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
                extra_metadata={
                    "cross_ancestry_status": anc_res.status if anc_res else None,
                    "n_gene_sets": len(gs_records),
                },
                cache_paths=cache_paths,
                input_files=input_files,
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
        """End-to-end file entry point with full allele harmonization (I1), separate n_ref/n_eqtl (I2),
        sample-complexity & overlap gates (I9), deviation logging (I3), and input file hashing (G2)."""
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

        # I9: Sample complexity and deletion-trace overlap checks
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
        gene_f_stats: Dict[str, Any] = {}

        for j, g in enumerate(gene_ids):
            eq_obj = eqtl_by_gene[g]
            if isinstance(eq_obj, pd.DataFrame):
                # I1: Harmonize eQTL summary stats against reference panel alleles
                aligned_eq, eq_stats = harmonize_alleles(ref_sub, eq_obj, value_col="Z")
                extra_log.append(f"eQTL harmonization ({g}): {eq_stats}")
                ez_sub = list(aligned_eq)
            else:
                # Backward-compatible sequence input (explicitly logged as unharmonized)
                extra_dev.append(f"Gene {g}: raw unharmonized eQTL Z sequence supplied; prefer DataFrame with A1/A2.")
                ez_sub = [eq_obj[i] for i in range(len(keep)) if keep[i]]

            w_res = self.weight_fitter.fit_summary(ez_sub, R_sub, n_eqtl=n_eqtl)
            if isinstance(w_res.weights, MissingSentinel):
                extra_dev.append(f"Gene {g}: WEIGHT_FIT_FAILED ({w_res.weights.detail}).")
                gene_f_stats[g] = MissingSentinel(MissingReason.WEIGHT_FIT_FAILED, w_res.weights.detail)
            else:
                W[:, j] = w_res.weights
                gene_f_stats[g] = w_res.f_stat

        blk = LDBlockInput(
            block_id=block_id,
            z_gwas=z_vec,
            ld_ref=R_sub,
            grex_weights=W,
            gene_ids=gene_ids,
            snp_ids=ref_sub["SNP"].astype(str).tolist(),
            n_ref=n_ref,
        )
        out = self.run(
            blocks=[blk],
            gene_f_stats=gene_f_stats,
            output_dir=output_dir,
            input_files=[gwas_path, ref_snps_path, ld_matrix_path],
            extra_deviations=extra_dev,
            extra_run_log=extra_log,
            study_name=study_name,
        )
        out.stage_manifest["Stage1_Weights"] = "EXECUTED_SUMMARY_FISTA_FROM_FILES"
        return out
