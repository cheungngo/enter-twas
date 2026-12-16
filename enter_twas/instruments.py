"""LD-aware instrument selection policy and reporting (TWAS-02).

Implements ENTER-SIS 2.0 Section 8.3:
  - `InstrumentSelectionPolicy`: significance threshold, LD reference identity,
    genome build, ancestry, allele harmonization, `r2_threshold`, conditional
    strength, and missing-LD behavior.
  - `InstrumentSelectionReport`: `n_candidate_instruments`, `n_harmonized_instruments`,
    `n_ld_eligible`, `n_selected`, `maximum_pairwise_r2`, `effective_instrument_rank`,
    `conditional_strength`, and `ld_reference_digest`.
  - Distance-pruned fallback is strictly labeled `DISTANCE_PRUNED_EXPLORATORY`
    and never `LD_INDEPENDENT_MR`.
  - Empty threshold pass returns `NO_INSTRUMENT_MEETS_SELECTION_POLICY` (never
    silently picks the strongest sub-threshold SNP).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .correlated_mr import compute_effective_instrument_rank, compute_weak_iv_diagnostics
from .types import BAR_INCREMENT, MaybeFloat, MissingReason, MissingSentinel

_PALINDROMIC_PAIRS = frozenset({("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")})


class MissingLDBehavior(str, Enum):
    """Behavior when reference LD is unavailable during instrument selection."""

    FAIL_CLOSED = "fail_closed"
    DISTANCE_PRUNED_EXPLORATORY = "distance_pruned_exploratory"


class InstrumentSelectionMode(str, Enum):
    """Explicit classification of how instruments were selected (never conflated)."""

    LD_INDEPENDENT_MR = "LD_INDEPENDENT_MR"
    DISTANCE_PRUNED_EXPLORATORY = "DISTANCE_PRUNED_EXPLORATORY"
    NO_INSTRUMENT_MEETS_SELECTION_POLICY = "NO_INSTRUMENT_MEETS_SELECTION_POLICY"
    LD_REFERENCE_UNAVAILABLE = "LD_REFERENCE_UNAVAILABLE"


@dataclass(frozen=True)
class InstrumentSelectionPolicy:
    """Prespecified LD-aware instrument selection policy (TWAS-02)."""

    p_threshold: float = 5e-8
    z_threshold: Optional[float] = None
    r2_threshold: float = 0.01
    ld_reference_id: str = ""
    genome_build: str = "GRCh38"
    ancestry: str = "EUR"
    harmonize_alleles: bool = True
    drop_palindromic: bool = True
    min_conditional_f: float = 10.0
    missing_ld_behavior: MissingLDBehavior = MissingLDBehavior.FAIL_CLOSED
    distance_window_bp: int = 250_000
    max_ld_distortion: float = 0.25


@dataclass(frozen=True)
class CandidateInstrument:
    """Candidate cis-eQTL/sQTL instrument record."""

    variant_id: str
    chrom: str
    pos: int
    effect_allele: str
    other_allele: str
    beta: float
    se: float
    p_value: float
    outcome_effect_allele: Optional[str] = None
    outcome_other_allele: Optional[str] = None
    genome_build: str = "GRCh38"
    input_kind: str = "eqtl_marginal"
    uncertainty_provenance: str = "observed"


@dataclass(frozen=True)
class InstrumentSelectionReport:
    """Full accounting report from LD-aware instrument selection (TWAS-02)."""

    selection_mode: InstrumentSelectionMode
    n_candidate_instruments: int
    n_harmonized_instruments: int
    n_ld_eligible: int
    n_selected: int
    selected_variant_ids: Tuple[str, ...]
    maximum_pairwise_r2: MaybeFloat
    effective_instrument_rank: MaybeFloat
    conditional_strength: MaybeFloat
    ld_reference_digest: str
    policy: InstrumentSelectionPolicy
    warnings: Tuple[str, ...]
    is_exploratory: bool
    bar_increment: int = BAR_INCREMENT


def _compute_ld_digest(
    ld_matrix: np.ndarray,
    ld_variant_ids: Sequence[str],
    ld_reference_id: str,
) -> str:
    h = hashlib.sha256()
    h.update(ld_reference_id.encode("utf-8"))
    h.update(json.dumps(list(ld_variant_ids), separators=(",", ":")).encode("utf-8"))
    arr = np.ascontiguousarray(np.asarray(ld_matrix, dtype=np.float64))
    h.update(arr.tobytes())
    return h.hexdigest()


def _harmonize_candidate(
    cand: CandidateInstrument,
    policy: InstrumentSelectionPolicy,
) -> Optional[CandidateInstrument]:
    """Harmonize genome build and alleles; return None if incompatible or palindromic."""
    if cand.genome_build != policy.genome_build:
        return None
    if not (
        math.isfinite(cand.beta)
        and math.isfinite(cand.se)
        and cand.se > 0.0
        and math.isfinite(cand.p_value)
        and 0.0 <= cand.p_value <= 1.0
    ):
        return None

    ea = cand.effect_allele.upper()
    oa = cand.other_allele.upper()
    if policy.drop_palindromic and (ea, oa) in _PALINDROMIC_PAIRS:
        return None

    if not policy.harmonize_alleles or cand.outcome_effect_allele is None or cand.outcome_other_allele is None:
        return cand

    oea = cand.outcome_effect_allele.upper()
    ooa = cand.outcome_other_allele.upper()
    if ea == oea and oa == ooa:
        return cand
    if ea == ooa and oa == oea:
        return CandidateInstrument(
            variant_id=cand.variant_id,
            chrom=cand.chrom,
            pos=cand.pos,
            effect_allele=oea,
            other_allele=ooa,
            beta=-cand.beta,
            se=cand.se,
            p_value=cand.p_value,
            outcome_effect_allele=oea,
            outcome_other_allele=ooa,
            genome_build=cand.genome_build,
            input_kind=cand.input_kind,
            uncertainty_provenance=cand.uncertainty_provenance,
        )
    return None


def _passes_significance(cand: CandidateInstrument, policy: InstrumentSelectionPolicy) -> bool:
    if policy.z_threshold is not None:
        return abs(cand.beta / cand.se) >= float(policy.z_threshold)
    return cand.p_value <= float(policy.p_threshold)


def select_instruments(
    candidates: Sequence[CandidateInstrument],
    policy: InstrumentSelectionPolicy,
    *,
    ld_matrix: Optional[np.ndarray] = None,
    ld_variant_ids: Optional[Sequence[str]] = None,
) -> InstrumentSelectionReport:
    """Execute prespecified LD-aware instrument selection (TWAS-02).

    - Rejects prediction weights and synthetic SE (fixed F=16) upfront.
    - Returns `NO_INSTRUMENT_MEETS_SELECTION_POLICY` when 0 harmonized SNPs pass the
      significance threshold (never silently falls back to the strongest sub-threshold SNP).
    - Labels distance-pruned fallback strictly as `DISTANCE_PRUNED_EXPLORATORY`
      (`is_exploratory=True`), never `LD_INDEPENDENT_MR`.
    """
    n_candidates = len(candidates)
    warnings_list: List[str] = []

    # Upfront domain & synthetic-SE validation (TWAS-01 / E103-05 / E103-06)
    for cand in candidates:
        if str(cand.input_kind).lower() == "prediction_weight":
            raise ValueError(
                f"PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT: variant {cand.variant_id} is a prediction weight, "
                "not a marginal eQTL instrument."
            )
        if str(cand.uncertainty_provenance).lower() == "synthetic":
            raise ValueError(
                f"SYNTHETIC_UNCERTAINTY_REJECTED: variant {cand.variant_id} has synthetic uncertainty."
            )
        if abs(cand.beta) > 0.0 and math.isclose(cand.se, abs(cand.beta) / 4.0, rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(
                f"SYNTHETIC_SE_FIXED_F16_REJECTED: variant {cand.variant_id} has se == abs(beta)/4.0 (fixed F=16)."
            )

    harmonized: List[CandidateInstrument] = []
    for cand in candidates:
        h_cand = _harmonize_candidate(cand, policy)
        if h_cand is not None:
            harmonized.append(h_cand)
    n_harmonized = len(harmonized)

    passing = [c for c in harmonized if _passes_significance(c, policy)]
    passing.sort(key=lambda c: (c.p_value, -abs(c.beta / c.se), c.variant_id))

    if len(passing) == 0:
        ld_digest = "UNAVAILABLE"
        if ld_matrix is not None and ld_variant_ids is not None:
            ld_digest = _compute_ld_digest(ld_matrix, ld_variant_ids, policy.ld_reference_id)
        return InstrumentSelectionReport(
            selection_mode=InstrumentSelectionMode.NO_INSTRUMENT_MEETS_SELECTION_POLICY,
            n_candidate_instruments=n_candidates,
            n_harmonized_instruments=n_harmonized,
            n_ld_eligible=0,
            n_selected=0,
            selected_variant_ids=(),
            maximum_pairwise_r2=MissingSentinel(
                MissingReason.NO_INSTRUMENT_MEETS_SELECTION_POLICY,
                "No candidate instrument met the prespecified selection threshold.",
            ),
            effective_instrument_rank=MissingSentinel(
                MissingReason.NO_INSTRUMENT_MEETS_SELECTION_POLICY,
                "No candidate instrument met the prespecified selection threshold.",
            ),
            conditional_strength=MissingSentinel(
                MissingReason.NO_INSTRUMENT_MEETS_SELECTION_POLICY,
                "No candidate instrument met the prespecified selection threshold.",
            ),
            ld_reference_digest=ld_digest,
            policy=policy,
            warnings=tuple(warnings_list),
            is_exploratory=False,
            bar_increment=BAR_INCREMENT,
        )

    # Handle missing reference LD
    if ld_matrix is None or ld_variant_ids is None:
        if policy.missing_ld_behavior == MissingLDBehavior.FAIL_CLOSED:
            warnings_list.append("LD_REFERENCE_UNAVAILABLE_FAIL_CLOSED")
            return InstrumentSelectionReport(
                selection_mode=InstrumentSelectionMode.LD_REFERENCE_UNAVAILABLE,
                n_candidate_instruments=n_candidates,
                n_harmonized_instruments=n_harmonized,
                n_ld_eligible=0,
                n_selected=0,
                selected_variant_ids=(),
                maximum_pairwise_r2=MissingSentinel(
                    MissingReason.LD_UNRESOLVED,
                    "Reference LD unavailable and policy.missing_ld_behavior is FAIL_CLOSED.",
                ),
                effective_instrument_rank=MissingSentinel(
                    MissingReason.LD_UNRESOLVED,
                    "Reference LD unavailable.",
                ),
                conditional_strength=MissingSentinel(
                    MissingReason.LD_UNRESOLVED,
                    "Reference LD unavailable.",
                ),
                ld_reference_digest="UNAVAILABLE",
                policy=policy,
                warnings=tuple(warnings_list),
                is_exploratory=False,
                bar_increment=BAR_INCREMENT,
            )

        # Explicitly labeled DISTANCE_PRUNED_EXPLORATORY (never LD_INDEPENDENT_MR)
        selected_dist: List[CandidateInstrument] = []
        for cand in passing:
            too_close = any(
                (cand.chrom == prev.chrom and abs(cand.pos - prev.pos) < policy.distance_window_bp)
                for prev in selected_dist
            )
            if not too_close:
                selected_dist.append(cand)
        warnings_list.append(
            "DISTANCE_PRUNED_EXPLORATORY_ONLY: physical distance does not establish LD independence."
        )
        cond_f_val: MaybeFloat
        if len(selected_dist) == 1:
            cond_f_val = float((selected_dist[0].beta / selected_dist[0].se) ** 2)
        else:
            cond_f_val = MissingSentinel(
                MissingReason.LD_UNRESOLVED,
                "Conditional F requires reference LD for multi-instrument sets.",
            )
        return InstrumentSelectionReport(
            selection_mode=InstrumentSelectionMode.DISTANCE_PRUNED_EXPLORATORY,
            n_candidate_instruments=n_candidates,
            n_harmonized_instruments=n_harmonized,
            n_ld_eligible=0,
            n_selected=len(selected_dist),
            selected_variant_ids=tuple(c.variant_id for c in selected_dist),
            maximum_pairwise_r2=MissingSentinel(
                MissingReason.LD_UNRESOLVED,
                "Pairwise r^2 unavailable under distance-pruned exploratory mode.",
            ),
            effective_instrument_rank=MissingSentinel(
                MissingReason.LD_UNRESOLVED,
                "Effective instrument rank unavailable without reference LD.",
            ),
            conditional_strength=cond_f_val,
            ld_reference_digest="UNAVAILABLE",
            policy=policy,
            warnings=tuple(warnings_list),
            is_exploratory=True,
            bar_increment=BAR_INCREMENT,
        )

    # Full LD-aware clumping
    R_full = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
    if R_full.ndim != 2 or R_full.shape[0] != R_full.shape[1] or R_full.shape[0] != len(ld_variant_ids):
        raise ValueError("ld_matrix must be square with dimensions matching ld_variant_ids.")
    ld_digest = _compute_ld_digest(R_full, ld_variant_ids, policy.ld_reference_id)
    idx_map: Dict[str, int] = {vid: i for i, vid in enumerate(ld_variant_ids)}

    ld_eligible = [c for c in passing if c.variant_id in idx_map]
    n_ld_eligible = len(ld_eligible)
    if n_ld_eligible == 0:
        warnings_list.append("NO_SIGNIFICANT_VARIANTS_IN_LD_REFERENCE")
        return InstrumentSelectionReport(
            selection_mode=InstrumentSelectionMode.NO_INSTRUMENT_MEETS_SELECTION_POLICY,
            n_candidate_instruments=n_candidates,
            n_harmonized_instruments=n_harmonized,
            n_ld_eligible=0,
            n_selected=0,
            selected_variant_ids=(),
            maximum_pairwise_r2=MissingSentinel(
                MissingReason.LD_UNRESOLVED,
                "No threshold-passing harmonized variants found in LD reference.",
            ),
            effective_instrument_rank=MissingSentinel(
                MissingReason.LD_UNRESOLVED,
                "No threshold-passing harmonized variants found in LD reference.",
            ),
            conditional_strength=MissingSentinel(
                MissingReason.LD_UNRESOLVED,
                "No threshold-passing harmonized variants found in LD reference.",
            ),
            ld_reference_digest=ld_digest,
            policy=policy,
            warnings=tuple(warnings_list),
            is_exploratory=False,
            bar_increment=BAR_INCREMENT,
        )

    selected: List[CandidateInstrument] = []
    selected_indices: List[int] = []
    for cand in ld_eligible:
        ci = idx_map[cand.variant_id]
        if all(float(R_full[ci, si] ** 2) <= policy.r2_threshold for si in selected_indices):
            selected.append(cand)
            selected_indices.append(ci)

    R_sel = R_full[np.ix_(selected_indices, selected_indices)]
    n_sel = len(selected)
    if n_sel == 1:
        max_pair_r2: MaybeFloat = MissingSentinel(
            MissingReason.NOT_APPLICABLE_SINGLE_IV,
            "Single selected instrument; pairwise r^2 is not applicable.",
        )
        eff_rank: MaybeFloat = 1.0
    else:
        r2_mat = R_sel * R_sel
        off_diag = r2_mat[~np.eye(n_sel, dtype=bool)]
        max_pair_r2 = float(np.max(off_diag))
        eff_rank = compute_effective_instrument_rank(R_sel)

    weak_diag = compute_weak_iv_diagnostics(
        [c.beta for c in selected],
        [c.se for c in selected],
        ld_matrix=R_sel if n_sel >= 2 else None,
        f_threshold=policy.min_conditional_f,
        selection_p_threshold=policy.p_threshold,
    )
    if weak_diag.weak_iv_flag:
        warnings_list.extend(weak_diag.weak_iv_warnings)

    return InstrumentSelectionReport(
        selection_mode=InstrumentSelectionMode.LD_INDEPENDENT_MR,
        n_candidate_instruments=n_candidates,
        n_harmonized_instruments=n_harmonized,
        n_ld_eligible=n_ld_eligible,
        n_selected=n_sel,
        selected_variant_ids=tuple(c.variant_id for c in selected),
        maximum_pairwise_r2=max_pair_r2,
        effective_instrument_rank=eff_rank,
        conditional_strength=weak_diag.conditional_f,
        ld_reference_digest=ld_digest,
        policy=policy,
        warnings=tuple(warnings_list),
        is_exploratory=False,
        bar_increment=BAR_INCREMENT,
    )
