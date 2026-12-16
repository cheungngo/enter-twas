"""Selection-aware multi-tissue omnibus inference and true replication accounting (TWAS-05 & TWAS-06).

Implements ENTER-SIS 2.0 Section 8.6 & 8.7 (and benchmark E103-07):
  - TWAS-05: Five-stage selection-aware multi-tissue workflow:
      Stage 1: Prespecify gene x tissue analysis family.
      Stage 2: Collect eligible valid tissue tests (preserving missingness & exposure validity).
      Stage 3: Compute valid gene-level omnibus p-value (ACAT / Bonferroni min-p / prespecified primary tissue).
      Stage 4: Apply Benjamini-Hochberg across gene-level omnibus p-values (never across cherry-picked best-tissue p-values).
      Stage 5: Descriptive tissue attribution separated from confirmatory gene-level inference.
  - TWAS-06: `ReplicationAccounting` separating `n_nominally_associated_tissues`,
    `n_directionally_concordant_tissues`, `n_independent_expression_cohorts`,
    `n_independent_outcome_cohorts`, and `n_independently_replicated_associations`.
    Never inflates replication from `pp_h4 >= 0.75` or same-GWAS cross-tissue hits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .ld_audit import cauchy_acat
from .types import BAR_INCREMENT, MaybeFloat, MissingReason, MissingSentinel, is_missing


class OmnibusMethod(str, Enum):
    """Valid gene-level omnibus test methods across prespecified tissues (TWAS-05)."""

    ACAT = "acat"
    BONFERRONI_MIN_P = "bonferroni_min_p"
    PRIMARY_TISSUE = "primary_tissue"


@dataclass(frozen=True)
class TissueAssociationRecord:
    """Single gene x tissue association record with cohort provenance."""

    gene_id: str
    tissue: str
    p_value: MaybeFloat
    beta: MaybeFloat
    se: MaybeFloat
    expression_cohort_id: str = ""
    outcome_cohort_id: str = ""
    exposure_valid: bool = True
    invalid_reason: str = ""
    pp_h4: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "Colocalization PP.H4 not evaluated.")


@dataclass(frozen=True)
class GeneOmnibusResult:
    """Gene-level selection-aware omnibus inference result (TWAS-05)."""

    gene_id: str
    omnibus_method: OmnibusMethod
    omnibus_p: MaybeFloat
    bh_q: MaybeFloat
    n_prespecified_tissues: int
    n_eligible_tissues: int
    n_invalid_or_missing_tissues: int
    descriptive_top_tissue: Optional[str]
    descriptive_top_tissue_p: MaybeFloat
    selection_aware: bool = True
    bar_increment: int = BAR_INCREMENT


@dataclass(frozen=True)
class MultiTissueInferenceReport:
    """Complete five-stage selection-aware multi-tissue report (TWAS-05)."""

    prespecified_genes: Tuple[str, ...]
    prespecified_tissues: Tuple[str, ...]
    omnibus_method: OmnibusMethod
    gene_results: Dict[str, GeneOmnibusResult]
    n_genes_tested: int
    n_genes_bh_significant: int
    fdr_alpha: float
    bar_increment: int = BAR_INCREMENT


def _benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Exact step-up Benjamini-Hochberg adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=float))
    sorted_p = np.asarray(p_values, dtype=float)[order]
    q_sorted = np.empty(m, dtype=float)
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        val = float(sorted_p[rank_idx]) * float(m) / float(rank)
        running_min = min(running_min, val)
        q_sorted[rank_idx] = min(1.0, max(0.0, running_min))
    q_out = np.empty(m, dtype=float)
    q_out[order] = q_sorted
    return [float(x) for x in q_out]


def run_selection_aware_tissue_inference(
    records: Sequence[TissueAssociationRecord],
    prespecified_genes: Sequence[str],
    prespecified_tissues: Sequence[str],
    *,
    method: OmnibusMethod = OmnibusMethod.ACAT,
    primary_tissue: Optional[str] = None,
    fdr_alpha: float = 0.05,
) -> MultiTissueInferenceReport:
    """Execute the 5-stage selection-aware multi-tissue omnibus workflow (TWAS-05, E103-07).

    Never selects best tissue before gene-level BH correction.
    """
    if method == OmnibusMethod.PRIMARY_TISSUE and not primary_tissue:
        raise ValueError("primary_tissue must be specified when method is OmnibusMethod.PRIMARY_TISSUE.")

    genes_tuple = tuple(prespecified_genes)
    tissues_tuple = tuple(prespecified_tissues)
    tissue_set = set(tissues_tuple)

    # Index records by (gene_id, tissue) restricted to prespecified family
    by_gene: Dict[str, List[TissueAssociationRecord]] = {g: [] for g in genes_tuple}
    for rec in records:
        if rec.gene_id in by_gene and rec.tissue in tissue_set:
            by_gene[rec.gene_id].append(rec)

    gene_omnibus_p: Dict[str, MaybeFloat] = {}
    gene_meta: Dict[str, Tuple[int, int, Optional[str], MaybeFloat]] = {}
    testable_genes: List[str] = []
    testable_pvals: List[float] = []

    for gene_id in genes_tuple:
        recs = by_gene[gene_id]
        eligible = [
            r
            for r in recs
            if r.exposure_valid
            and (not is_missing(r.p_value))
            and isinstance(r.p_value, (int, float))
            and math.isfinite(float(r.p_value))
            and 0.0 < float(r.p_value) <= 1.0
        ]
        n_elig = len(eligible)
        n_miss_or_inv = max(0, len(tissues_tuple) - n_elig)

        if n_elig == 0:
            gene_omnibus_p[gene_id] = MissingSentinel(
                MissingReason.NOT_EVALUATED,
                f"No eligible valid tissue tests for gene {gene_id}.",
            )
            gene_meta[gene_id] = (
                0,
                n_miss_or_inv,
                None,
                MissingSentinel(MissingReason.NOT_EVALUATED, "No eligible tissues."),
            )
            continue

        # Stage 5 descriptive top tissue (strictly separated from omnibus test)
        top_rec = min(eligible, key=lambda r: (float(r.p_value), r.tissue))
        top_tissue = top_rec.tissue
        top_p = float(top_rec.p_value)

        # Stage 3 gene-level omnibus test
        if method == OmnibusMethod.PRIMARY_TISSUE:
            prim_matches = [r for r in eligible if r.tissue == primary_tissue]
            if not prim_matches:
                gene_omnibus_p[gene_id] = MissingSentinel(
                    MissingReason.NOT_EVALUATED,
                    f"Prespecified primary tissue '{primary_tissue}' unavailable/invalid for {gene_id}.",
                )
                gene_meta[gene_id] = (n_elig, n_miss_or_inv, top_tissue, top_p)
                continue
            omni_p = float(prim_matches[0].p_value)
        elif method == OmnibusMethod.BONFERRONI_MIN_P:
            omni_p = float(min(1.0, float(n_elig) * top_p))
        else:
            p_arr = np.asarray([float(r.p_value) for r in eligible], dtype=float)
            acat_res = cauchy_acat(p_arr)
            if is_missing(acat_res):
                gene_omnibus_p[gene_id] = acat_res
                gene_meta[gene_id] = (n_elig, n_miss_or_inv, top_tissue, top_p)
                continue
            omni_p = float(acat_res)

        gene_omnibus_p[gene_id] = omni_p
        gene_meta[gene_id] = (n_elig, n_miss_or_inv, top_tissue, top_p)
        testable_genes.append(gene_id)
        testable_pvals.append(omni_p)

    # Stage 4: BH across gene-level omnibus p-values
    bh_q_list = _benjamini_hochberg(testable_pvals)
    bh_map: Dict[str, float] = dict(zip(testable_genes, bh_q_list))

    results: Dict[str, GeneOmnibusResult] = {}
    n_sig = 0
    for gene_id in genes_tuple:
        n_elig, n_miss_or_inv, top_tissue, top_p = gene_meta[gene_id]
        omni_val = gene_omnibus_p[gene_id]
        if gene_id in bh_map:
            q_val: MaybeFloat = bh_map[gene_id]
            if bh_map[gene_id] <= fdr_alpha:
                n_sig += 1
        else:
            q_val = MissingSentinel(
                MissingReason.NOT_EVALUATED,
                f"Gene {gene_id} had no valid omnibus p-value for BH adjustment.",
            )
        results[gene_id] = GeneOmnibusResult(
            gene_id=gene_id,
            omnibus_method=method,
            omnibus_p=omni_val,
            bh_q=q_val,
            n_prespecified_tissues=len(tissues_tuple),
            n_eligible_tissues=n_elig,
            n_invalid_or_missing_tissues=n_miss_or_inv,
            descriptive_top_tissue=top_tissue,
            descriptive_top_tissue_p=top_p,
            selection_aware=True,
            bar_increment=BAR_INCREMENT,
        )

    return MultiTissueInferenceReport(
        prespecified_genes=genes_tuple,
        prespecified_tissues=tissues_tuple,
        omnibus_method=method,
        gene_results=results,
        n_genes_tested=len(testable_genes),
        n_genes_bh_significant=n_sig,
        fdr_alpha=float(fdr_alpha),
        bar_increment=BAR_INCREMENT,
    )


@dataclass(frozen=True)
class ReplicationAccounting:
    """Explicit separation of cross-tissue consistency vs independent replication (TWAS-06)."""

    gene_id: str
    n_nominally_associated_tissues: int
    n_directionally_concordant_tissues: int
    n_independent_expression_cohorts: int
    n_independent_outcome_cohorts: int
    n_independently_replicated_associations: int
    shared_outcome_warning: bool
    pp_h4_ignored_for_replication: bool
    replication_classification: str
    bar_increment: int = BAR_INCREMENT


def compute_replication_accounting(
    gene_id: str,
    records: Sequence[TissueAssociationRecord],
    *,
    nominal_alpha: float = 0.05,
) -> ReplicationAccounting:
    """Compute true independent replication counts without conflating tissues or PP.H4 (TWAS-06).

    Invariants enforced:
      - `pp_h4 >= 0.75` NEVER increments `n_independently_replicated_associations` (ESI-004).
      - Multiple tissues tested against the same outcome GWAS (e.g., FinnGen R12) increase
        `n_nominally_associated_tissues` and `n_directionally_concordant_tissues`, NOT
        `n_independent_outcome_cohorts` or `n_independently_replicated_associations` (ESI-005).
    """
    valid_nominal = [
        r
        for r in records
        if r.gene_id == gene_id
        and r.exposure_valid
        and (not is_missing(r.p_value))
        and (not is_missing(r.beta))
        and isinstance(r.p_value, (int, float))
        and isinstance(r.beta, (int, float))
        and math.isfinite(float(r.p_value))
        and math.isfinite(float(r.beta))
        and float(r.p_value) < nominal_alpha
    ]

    if not valid_nominal:
        return ReplicationAccounting(
            gene_id=gene_id,
            n_nominally_associated_tissues=0,
            n_directionally_concordant_tissues=0,
            n_independent_expression_cohorts=0,
            n_independent_outcome_cohorts=0,
            n_independently_replicated_associations=0,
            shared_outcome_warning=False,
            pp_h4_ignored_for_replication=True,
            replication_classification="NONE",
            bar_increment=BAR_INCREMENT,
        )

    nominal_tissues: Set[str] = {r.tissue for r in valid_nominal}
    pos_recs = [r for r in valid_nominal if float(r.beta) > 0.0]
    neg_recs = [r for r in valid_nominal if float(r.beta) < 0.0]
    pos_tissues = {r.tissue for r in pos_recs}
    neg_tissues = {r.tissue for r in neg_recs}

    if len(pos_tissues) >= len(neg_tissues):
        concordant_recs = pos_recs
        concordant_tissues = pos_tissues
    else:
        concordant_recs = neg_recs
        concordant_tissues = neg_tissues

    expr_cohorts: Set[str] = {r.expression_cohort_id for r in concordant_recs if r.expression_cohort_id}
    out_cohorts: Set[str] = {r.outcome_cohort_id for r in concordant_recs if r.outcome_cohort_id}

    # Count maximally disjoint (expression_cohort_id, outcome_cohort_id) pairs
    # where neither expression nor outcome cohort is reused across independent hits.
    used_expr: Set[str] = set()
    used_out: Set[str] = set()
    disjoint_pairs = 0
    for r in sorted(concordant_recs, key=lambda x: (float(x.p_value), x.expression_cohort_id, x.outcome_cohort_id)):
        if r.expression_cohort_id and r.outcome_cohort_id:
            if r.expression_cohort_id not in used_expr and r.outcome_cohort_id not in used_out:
                used_expr.add(r.expression_cohort_id)
                used_out.add(r.outcome_cohort_id)
                disjoint_pairs += 1

    # Independent replications beyond the discovery cohort pair:
    n_indep_rep = max(0, disjoint_pairs - 1)
    shared_outcome_warn = len(concordant_tissues) >= 2 and len(out_cohorts) <= 1

    if n_indep_rep >= 1:
        classification = "INDEPENDENT_REPLICATION"
    elif len(concordant_tissues) >= 2:
        classification = "CROSS_TISSUE_CONSISTENCY_ONLY"
    else:
        classification = "SINGLE_ASSOCIATION_ONLY"

    return ReplicationAccounting(
        gene_id=gene_id,
        n_nominally_associated_tissues=len(nominal_tissues),
        n_directionally_concordant_tissues=len(concordant_tissues),
        n_independent_expression_cohorts=len(expr_cohorts),
        n_independent_outcome_cohorts=len(out_cohorts),
        n_independently_replicated_associations=n_indep_rep,
        shared_outcome_warning=shared_outcome_warn,
        pp_h4_ignored_for_replication=True,
        replication_classification=classification,
        bar_increment=BAR_INCREMENT,
    )
