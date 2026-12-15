"""Empirical competitive-null testing, discovery-selection correction, and LOGO validation (enter-twas v2.1.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Mapping, Sequence

import numpy as np

from enter_twas.types import MissingReason, MissingSentinel


class SelectionState(str, Enum):
    """Explicit discovery vs selection vs replication state."""

    DISCOVERY_ONLY = "DISCOVERY_ONLY"
    POST_SELECTION_UNCORRECTED = "POST_SELECTION_UNCORRECTED"
    SELECTION_ADJUSTED = "SELECTION_ADJUSTED"
    HELD_OUT_GENES = "HELD_OUT_GENES"
    INDEPENDENT_COHORT_REPLICATION = "INDEPENDENT_COHORT_REPLICATION"


@dataclass(frozen=True)
class GeneRecord:
    """Empirical genome-wide TWAS gene entry with matching covariates and LD block ID."""

    gene_id: str
    score: float
    ld_block: str
    covariates: Mapping[str, float]
    origin: str = "EMPIRICAL_DERIVED"


@dataclass(frozen=True)
class EmpiricalCompetitiveResult:
    """Result of an empirical covariate-matched, LD-block-preserving competitive test."""

    observed_mean: float | MissingSentinel
    null_mean: float | MissingSentinel
    null_sd: float | MissingSentinel
    empirical_p: float | MissingSentinel
    monte_carlo_se: float | MissingSentinel
    n_observed: int
    n_matched_background: int
    failed_match_count: int
    selection_state: SelectionState
    matching_balance: Mapping[str, float]
    flags: tuple[str, ...] = ()


def empirical_competitive_test(
    observed_genes: Sequence[str],
    universe: Sequence[GeneRecord],
    *,
    match_on: Sequence[str] = ("gene_length", "cis_snp_count", "ld_score"),
    preserve_ld_blocks: bool = True,
    selection_policy: Callable[[Sequence[GeneRecord]], Sequence[GeneRecord]] | None = None,
    already_selected_on_same_data: bool = False,
    n_permutations: int = 1000,
    seed: int = 0,
    n_bins: int = 3,
) -> EmpiricalCompetitiveResult:
    """Run an empirical matched competitive-null test against a real genome-wide universe.

    Refuses any universe containing SIMULATED or SYNTHETIC background records (E097-04).
    If *already_selected_on_same_data* is True without a *selection_policy* repeated inside
    the null, flags POST_SELECTION_UNCORRECTED (E097-05) and withholds inferential p-value.
    """
    non_emp = [g for g in universe if g.origin.upper() in {"SIMULATED", "SYNTHETIC", "HYBRID", "CURATED_BENCHMARK"}]
    if non_emp:
        raise ValueError(
            "Refusing empirical_competitive_test on synthetic/simulated background pool: "
            "empirical competitive enrichment requires an empirical genome-wide universe."
        )

    by_id = {g.gene_id: g for g in universe}
    obs_recs = [by_id[gid] for gid in observed_genes if gid in by_id and math.isfinite(by_id[gid].score)]
    if not obs_recs:
        return EmpiricalCompetitiveResult(
            observed_mean=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OBSERVED_GENES"),
            null_mean=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OBSERVED_GENES"),
            null_sd=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OBSERVED_GENES"),
            empirical_p=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OBSERVED_GENES"),
            monte_carlo_se=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OBSERVED_GENES"),
            n_observed=0,
            n_matched_background=0,
            failed_match_count=len(observed_genes),
            selection_state=SelectionState.DISCOVERY_ONLY,
            matching_balance={},
            flags=("NO_OBSERVED_GENES",),
        )

    obs_mean = float(np.mean([g.score for g in obs_recs]))

    # E097-05: Selection circularity guard
    if already_selected_on_same_data and selection_policy is None:
        return EmpiricalCompetitiveResult(
            observed_mean=obs_mean,
            null_mean=MissingSentinel(MissingReason.QC_FAIL, "SELECTION_CIRCULARITY"),
            null_sd=MissingSentinel(MissingReason.QC_FAIL, "SELECTION_CIRCULARITY"),
            empirical_p=MissingSentinel(MissingReason.QC_FAIL, "POST_SELECTION_UNCORRECTED"),
            monte_carlo_se=MissingSentinel(MissingReason.QC_FAIL, "POST_SELECTION_UNCORRECTED"),
            n_observed=len(obs_recs),
            n_matched_background=len(universe) - len(obs_recs),
            failed_match_count=0,
            selection_state=SelectionState.POST_SELECTION_UNCORRECTED,
            matching_balance={},
            flags=("SELECTION_CIRCULARITY_FLAGGED", "REPEAT_SELECTION_IN_NULL_REQUIRED"),
        )

    obs_set = {g.gene_id for g in obs_recs}
    bg_recs = [g for g in universe if g.gene_id not in obs_set and math.isfinite(g.score)]
    if len(bg_recs) < len(obs_recs):
        return EmpiricalCompetitiveResult(
            observed_mean=obs_mean,
            null_mean=MissingSentinel(MissingReason.LOW_COVERAGE, "INSUFFICIENT_BACKGROUND"),
            null_sd=MissingSentinel(MissingReason.LOW_COVERAGE, "INSUFFICIENT_BACKGROUND"),
            empirical_p=MissingSentinel(MissingReason.LOW_COVERAGE, "INSUFFICIENT_BACKGROUND"),
            monte_carlo_se=MissingSentinel(MissingReason.LOW_COVERAGE, "INSUFFICIENT_BACKGROUND"),
            n_observed=len(obs_recs),
            n_matched_background=len(bg_recs),
            failed_match_count=len(obs_recs),
            selection_state=SelectionState.DISCOVERY_ONLY,
            matching_balance={},
            flags=("INSUFFICIENT_EMPIRICAL_BACKGROUND",),
        )

    # Quantile-stratum matching on all requested covariates
    active_covs = [
        c for c in match_on
        if all(c in g.covariates and math.isfinite(g.covariates[c]) for g in obs_recs)
        and all(c in g.covariates and math.isfinite(g.covariates[c]) for g in bg_recs)
    ]

    edges: dict[str, np.ndarray] = {}
    for c in active_covs:
        vals = np.array([g.covariates[c] for g in universe if c in g.covariates], dtype=float)
        qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        edges[c] = np.quantile(vals, qs)

    def stratum_key(g: GeneRecord) -> tuple[int, ...]:
        return tuple(int(np.searchsorted(edges[c], g.covariates[c])) for c in active_covs)

    bg_by_stratum: dict[tuple[int, ...], list[GeneRecord]] = {}
    for g in bg_recs:
        bg_by_stratum.setdefault(stratum_key(g), []).append(g)

    rng = np.random.default_rng(seed)
    null_stats: list[float] = []
    failed_matches = 0

    for _ in range(n_permutations):
        drawn: list[GeneRecord] = []
        used_blocks: set[str] = set()
        for og in obs_recs:
            sk = stratum_key(og)
            pool = bg_by_stratum.get(sk) or bg_recs
            if preserve_ld_blocks:
                elig = [c for c in pool if c.ld_block not in used_blocks]
                if not elig:
                    elig = pool
            else:
                elig = pool
            if not elig:
                failed_matches += 1
                continue
            pick = elig[int(rng.integers(0, len(elig)))]
            drawn.append(pick)
            used_blocks.add(pick.ld_block)
        if selection_policy is not None:
            drawn = list(selection_policy(drawn))
        if drawn:
            null_stats.append(float(np.mean([d.score for d in drawn])))

    if not null_stats:
        return EmpiricalCompetitiveResult(
            observed_mean=obs_mean,
            null_mean=MissingSentinel(MissingReason.NOT_COMPUTED, "NO_NULL_DRAWS"),
            null_sd=MissingSentinel(MissingReason.NOT_COMPUTED, "NO_NULL_DRAWS"),
            empirical_p=MissingSentinel(MissingReason.NOT_COMPUTED, "NO_NULL_DRAWS"),
            monte_carlo_se=MissingSentinel(MissingReason.NOT_COMPUTED, "NO_NULL_DRAWS"),
            n_observed=len(obs_recs),
            n_matched_background=len(bg_recs),
            failed_match_count=failed_matches,
            selection_state=SelectionState.DISCOVERY_ONLY,
            matching_balance={},
            flags=("NULL_DRAW_FAILURE",),
        )

    null_arr = np.asarray(null_stats, dtype=float)
    n_eff = int(null_arr.size)
    emp_p = float((1 + int(np.sum(null_arr >= obs_mean))) / (n_eff + 1))
    mc_se = math.sqrt(emp_p * (1.0 - emp_p) / max(1, n_eff))

    balance: dict[str, float] = {}
    for c in active_covs:
        o_m = float(np.mean([g.covariates[c] for g in obs_recs]))
        b_m = float(np.mean([g.covariates[c] for g in bg_recs]))
        b_sd = float(np.std([g.covariates[c] for g in bg_recs]))
        balance[c] = (o_m - b_m) / b_sd if b_sd > 1e-12 else 0.0

    sel_state = (
        SelectionState.SELECTION_ADJUSTED
        if selection_policy is not None
        else SelectionState.DISCOVERY_ONLY
    )
    return EmpiricalCompetitiveResult(
        observed_mean=obs_mean,
        null_mean=float(np.mean(null_arr)),
        null_sd=float(np.std(null_arr, ddof=1)) if n_eff > 1 else 0.0,
        empirical_p=emp_p,
        monte_carlo_se=mc_se,
        n_observed=len(obs_recs),
        n_matched_background=len(bg_recs),
        failed_match_count=failed_matches,
        selection_state=sel_state,
        matching_balance=balance,
        flags=(),
    )


@dataclass(frozen=True)
class PathwayRobustnessResult:
    """Explicit separation of LOGO/block stability from directional out-of-set replication."""

    discovery_z: float | MissingSentinel
    min_logo_z: float | MissingSentinel
    min_block_drop_z: float | MissingSentinel
    out_of_set_z: float | MissingSentinel
    logo_stable: bool
    block_stable: bool
    competitive_enrichment_supported: bool
    out_of_set_direction_replicated: bool
    out_of_set_direction_reversed: bool
    independent_replication_supported: bool
    selection_state: SelectionState
    flags: tuple[str, ...] = ()


def evaluate_pathway_robustness(
    discovery_scores: Mapping[str, float],
    out_of_set_scores: Mapping[str, float] | None = None,
    *,
    ld_blocks: Mapping[str, str] | None = None,
    competitive_p: float | None = None,
    independent_cohort_z: float | None = None,
    require_directional_replication: bool = True,
    stability_z_threshold: float = 1.96,
) -> PathwayRobustnessResult:
    """Evaluate LOGO/block stability separately from out-of-set directional replication.

    Actively reports OUT_OF_SET_DIRECTION_REVERSED when out-of-set genes oppose the
    discovery direction (e.g., negative CNS OOS score despite positive discovery Z).
    Never conflates held-out genes from the same GWAS with independent cohort replication.
    """
    vals = np.array([float(v) for v in discovery_scores.values() if math.isfinite(v)], dtype=float)
    genes = [k for k, v in discovery_scores.items() if math.isfinite(v)]
    if vals.size < 2:
        return PathwayRobustnessResult(
            discovery_z=MissingSentinel(MissingReason.LOW_COVERAGE, "INSUFFICIENT_GENES"),
            min_logo_z=MissingSentinel(MissingReason.LOW_COVERAGE, "INSUFFICIENT_GENES"),
            min_block_drop_z=MissingSentinel(MissingReason.LOW_COVERAGE, "INSUFFICIENT_GENES"),
            out_of_set_z=MissingSentinel(MissingReason.NOT_EVALUATED, "NOT_EVALUATED"),
            logo_stable=False,
            block_stable=False,
            competitive_enrichment_supported=False,
            out_of_set_direction_replicated=False,
            out_of_set_direction_reversed=False,
            independent_replication_supported=False,
            selection_state=SelectionState.DISCOVERY_ONLY,
            flags=("INSUFFICIENT_DISCOVERY_GENES",),
        )

    disc_z = float(np.sum(vals) / math.sqrt(vals.size))
    disc_sign = 1.0 if disc_z >= 0.0 else -1.0

    # Leave-one-gene-out minimum signed Z
    logo_zs = [
        float(np.sum(np.delete(vals, i)) / math.sqrt(vals.size - 1))
        for i in range(vals.size)
    ]
    min_logo = float(min(logo_zs, key=lambda z: disc_sign * z))
    logo_stable = (disc_sign * min_logo) >= stability_z_threshold

    # Leave-one-LD-block-out stability
    if ld_blocks:
        blocks = sorted({ld_blocks.get(g, g) for g in genes})
        block_zs: list[float] = []
        for b in blocks:
            rem = [discovery_scores[g] for g in genes if ld_blocks.get(g, g) != b]
            if rem:
                block_zs.append(float(np.sum(rem) / math.sqrt(len(rem))))
        min_block: float | MissingSentinel = (
            float(min(block_zs, key=lambda z: disc_sign * z)) if block_zs else MissingSentinel(MissingReason.LOW_COVERAGE, "SINGLE_BLOCK")
        )
        block_stable = (not isinstance(min_block, MissingSentinel)) and ((disc_sign * float(min_block)) >= stability_z_threshold)
    else:
        min_block = min_logo
        block_stable = logo_stable

    # Out-of-set genes (held-out genes from same GWAS — NOT independent cohort replication)
    flags: list[str] = []
    oos_z: float | MissingSentinel = MissingSentinel(MissingReason.NOT_EVALUATED, "NOT_PROVIDED")
    oos_rep = False
    oos_rev = False
    sel_state = SelectionState.DISCOVERY_ONLY
    if out_of_set_scores:
        ov = np.array([float(v) for v in out_of_set_scores.values() if math.isfinite(v)], dtype=float)
        if ov.size > 0:
            oos_z = float(np.sum(ov) / math.sqrt(ov.size))
            sel_state = SelectionState.HELD_OUT_GENES
            if disc_sign * oos_z >= stability_z_threshold:
                oos_rep = True
            elif disc_sign * oos_z < 0.0:
                oos_rev = True
                flags.append("OUT_OF_SET_DIRECTION_REVERSED")
            else:
                flags.append("OUT_OF_SET_INSUFFICIENT_SUPPORT")

    comp_ok = competitive_p is not None and math.isfinite(competitive_p) and competitive_p < 0.05

    indep_ok = False
    if independent_cohort_z is not None and math.isfinite(independent_cohort_z):
        sel_state = SelectionState.INDEPENDENT_COHORT_REPLICATION
        indep_ok = (disc_sign * independent_cohort_z) >= stability_z_threshold
        if not indep_ok:
            flags.append("INDEPENDENT_COHORT_NOT_REPLICATED")

    if require_directional_replication and not oos_rep and not indep_ok:
        flags.append("DIRECTIONAL_REPLICATION_NOT_MET")

    return PathwayRobustnessResult(
        discovery_z=disc_z,
        min_logo_z=min_logo,
        min_block_drop_z=min_block,
        out_of_set_z=oos_z,
        logo_stable=logo_stable,
        block_stable=block_stable,
        competitive_enrichment_supported=comp_ok,
        out_of_set_direction_replicated=oos_rep,
        out_of_set_direction_reversed=oos_rev,
        independent_replication_supported=indep_ok,
        selection_state=sel_state,
        flags=tuple(flags),
    )
