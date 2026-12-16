"""Molecular phenotype identity, exposure orientation separation, and Steiger 2.0 (TWAS-07 & TWAS-08).

Implements ENTER-SIS 2.0 Section 8.8 & 8.9:
  - TWAS-07: MolecularPhenotypeIdentity preserving gene/transcript/junction identity,
    quantification method, junction-to-isoform mapping, orientation status, and functional
    interpretation status. Strictly separates raw molecular association, user-defined
    exposure orientation, and oriented statistical estimate (never auto-converting to
    drug efficacy or clinical recommendation).
  - TWAS-08: Steiger 2.0 directionality diagnostic (`steiger_directionality_v2`) distinguishing
    quantitative exposures vs binary outcomes, observed vs liability scales, effective vs total
    sample sizes (`N_eff = 4 / (1/N_case + 1/N_ctrl)`), and correlated instruments via LD R.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from .types import BAR_INCREMENT, MaybeFloat, MissingReason, MissingSentinel


class OrientationStatus(str, Enum):
    """Explicit status of molecular exposure orientation."""

    UNORIENTED = "unoriented"
    USER_DEFINED_ORIENTATION = "user_defined_orientation"
    UNRESOLVED = "unresolved"


class FunctionalInterpretationStatus(str, Enum):
    """Explicit functional interpretation status (never conflated with statistical sign)."""

    UNVERIFIED = "unverified"
    ISOFORM_MAPPED = "isoform_mapped"
    JUNCTION_ONLY = "junction_only"
    INTERVENTION_NOT_INFERRED = "intervention_not_inferred"


class OutcomeScale(str, Enum):
    """Explicit outcome trait scale for Steiger 2.0 variance-explained calculations."""

    QUANTITATIVE = "quantitative"
    BINARY_OBSERVED = "binary_observed"
    BINARY_LIABILITY = "binary_liability"


@dataclass(frozen=True)
class MolecularPhenotypeIdentity:
    """Complete molecular identity contract for expression, isoform, and splice-junction traits."""

    gene_id: str
    transcript_id: Optional[str] = None
    junction_id: Optional[str] = None
    molecular_phenotype: str = "gene_expression"
    quantification_method: str = "unknown"
    junction_to_isoform_mapping: Optional[str] = None
    orientation_status: OrientationStatus = OrientationStatus.UNORIENTED
    functional_interpretation_status: FunctionalInterpretationStatus = FunctionalInterpretationStatus.UNVERIFIED


@dataclass(frozen=True)
class OrientedAssociationResult:
    """Strict separation of raw molecular association, user orientation, and oriented estimate."""

    identity: MolecularPhenotypeIdentity
    raw_beta: float
    raw_se: float
    raw_p_value: float
    user_orientation_multiplier: Optional[float]
    user_orientation_rationale: str
    oriented_beta: MaybeFloat
    oriented_se: MaybeFloat
    drug_efficacy_inferred: bool = False
    drug_safety_inferred: bool = False
    intervention_recommended: bool = False
    clinical_claim_status: str = "NOT_INFERRED_FROM_STATISTICAL_ORIENTATION"
    bar_increment: int = BAR_INCREMENT


def orient_molecular_association(
    identity: MolecularPhenotypeIdentity,
    raw_beta: float,
    raw_se: float,
    raw_p_value: float,
    *,
    orientation_multiplier: Optional[float] = None,
    orientation_rationale: str = "",
) -> OrientedAssociationResult:
    """Separate raw molecular association from user-defined orientation (TWAS-07).

    Never auto-converts statistical orientation into drug efficacy, safety, or intervention.
    For splice-junction phenotypes lacking an established junction-to-isoform mapping,
    preserves `JUNCTION_ONLY` functional status and `UNRESOLVED` orientation when no
    explicit user multiplier is supplied.
    """
    if not (math.isfinite(raw_beta) and math.isfinite(raw_se) and raw_se > 0.0 and math.isfinite(raw_p_value)):
        raise ValueError("raw_beta, raw_se (>0), and raw_p_value must be finite numbers.")

    if orientation_multiplier is not None and orientation_multiplier not in (-1.0, 1.0):
        raise ValueError("orientation_multiplier must be +1.0, -1.0, or None.")

    is_splice = identity.molecular_phenotype in ("splice_junction", "sqtl", "intron_excision")
    func_status = identity.functional_interpretation_status
    if is_splice and not identity.junction_to_isoform_mapping:
        func_status = FunctionalInterpretationStatus.JUNCTION_ONLY

    if orientation_multiplier is None:
        orient_status = OrientationStatus.UNRESOLVED if is_splice else OrientationStatus.UNORIENTED
        oriented_beta: MaybeFloat = MissingSentinel(
            MissingReason.NOT_EVALUATED,
            "No user-defined exposure orientation multiplier supplied; raw_beta preserved separately.",
        )
        oriented_se: MaybeFloat = MissingSentinel(
            MissingReason.NOT_EVALUATED,
            "No user-defined exposure orientation multiplier supplied; raw_se preserved separately.",
        )
    else:
        orient_status = OrientationStatus.USER_DEFINED_ORIENTATION
        oriented_beta = float(orientation_multiplier * raw_beta)
        oriented_se = float(raw_se)

    updated_identity = MolecularPhenotypeIdentity(
        gene_id=identity.gene_id,
        transcript_id=identity.transcript_id,
        junction_id=identity.junction_id,
        molecular_phenotype=identity.molecular_phenotype,
        quantification_method=identity.quantification_method,
        junction_to_isoform_mapping=identity.junction_to_isoform_mapping,
        orientation_status=orient_status,
        functional_interpretation_status=func_status,
    )

    return OrientedAssociationResult(
        identity=updated_identity,
        raw_beta=float(raw_beta),
        raw_se=float(raw_se),
        raw_p_value=float(raw_p_value),
        user_orientation_multiplier=orientation_multiplier,
        user_orientation_rationale=str(orientation_rationale),
        oriented_beta=oriented_beta,
        oriented_se=oriented_se,
        drug_efficacy_inferred=False,
        drug_safety_inferred=False,
        intervention_recommended=False,
        clinical_claim_status="NOT_INFERRED_FROM_STATISTICAL_ORIENTATION",
        bar_increment=BAR_INCREMENT,
    )


def compute_binary_effective_n(n_cases: float, n_controls: float) -> float:
    """Compute effective sample size for a binary case-control trait: 4 / (1/N_case + 1/N_ctrl)."""
    nc = float(n_cases)
    n0 = float(n_controls)
    if not (math.isfinite(nc) and math.isfinite(n0) and nc > 0.0 and n0 > 0.0):
        raise ValueError("n_cases and n_controls must be positive finite numbers.")
    return float(4.0 / (1.0 / nc + 1.0 / n0))


@dataclass(frozen=True)
class SteigerV2Result:
    """Diagnostic-only Steiger 2.0 directionality audit result (TWAS-08)."""

    r2_exposure: MaybeFloat
    r2_outcome: MaybeFloat
    n_exposure_effective: float
    n_outcome_effective: MaybeFloat
    n_outcome_total: float
    outcome_scale: OutcomeScale
    effective_instrument_rank: float
    steiger_z: MaybeFloat
    steiger_p: MaybeFloat
    direction: str
    is_diagnostic_only: bool = True
    warnings: Tuple[str, ...] = ()
    bar_increment: int = BAR_INCREMENT


def _joint_variance_explained(
    z_vec: np.ndarray,
    n_eff: float,
    ld_matrix: Optional[np.ndarray],
) -> Tuple[float, float]:
    """Compute joint R^2 from Z-scores accounting for LD correlation when k >= 2.

    For k=1: R^2 = z^2 / (z^2 + n_eff).
    For k>=2 with LD R: Q = z^T R^{-1} z, R^2 = Q / (Q + n_eff).
    """
    k = int(z_vec.size)
    if k == 1:
        q_stat = float(z_vec[0] ** 2)
        return float(q_stat / (q_stat + n_eff)), 1.0

    if ld_matrix is None:
        raise ValueError("ld_matrix is required for multi-instrument Steiger 2.0 (k >= 2).")

    R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
    if R.shape != (k, k):
        raise ValueError(f"ld_matrix shape {R.shape} does not match k={k}.")

    eigvals = np.linalg.eigvalsh(R)
    min_eig = float(np.min(eigvals))
    if min_eig <= 1e-10:
        raise ValueError(f"ld_matrix is not positive definite (min eigenvalue={min_eig:.3e}).")

    tr_r = float(np.trace(R))
    tr_r2 = float(np.sum(R * R))
    eff_rank = float((tr_r * tr_r) / tr_r2) if tr_r2 > 0.0 else float(k)

    r_inv_z = np.linalg.solve(R, z_vec)
    q_stat = max(0.0, float(z_vec @ r_inv_z))
    r2_joint = float(q_stat / (q_stat + n_eff))
    return r2_joint, eff_rank


def _observed_to_liability_r2(r2_obs: float, prevalence: float, sample_case_prop: float) -> float:
    """Lee et al. (2011) observed-to-liability variance transformation for binary outcomes."""
    k_prev = float(prevalence)
    p_case = float(sample_case_prop)
    if not (0.0 < k_prev < 1.0 and 0.0 < p_case < 1.0):
        raise ValueError("prevalence and sample_case_prop must lie strictly in (0, 1).")
    t_thresh = float(stats.norm.ppf(1.0 - k_prev))
    z_height = float(stats.norm.pdf(t_thresh))
    factor = (k_prev * k_prev * (1.0 - k_prev) * (1.0 - k_prev)) / (z_height * z_height * p_case * (1.0 - p_case))
    return float(min(0.999999, max(0.0, r2_obs * factor)))


def steiger_directionality_v2(
    beta_x: Sequence[float],
    se_x: Sequence[float],
    beta_y: Sequence[float],
    se_y: Sequence[float],
    *,
    n_exposure: float,
    outcome_scale: OutcomeScale = OutcomeScale.QUANTITATIVE,
    n_outcome: Optional[float] = None,
    n_outcome_cases: Optional[float] = None,
    n_outcome_controls: Optional[float] = None,
    outcome_prevalence: Optional[float] = None,
    ld_matrix: Optional[np.ndarray] = None,
    sample_overlap_fraction: float = 0.0,
    selection_p_threshold: Optional[float] = None,
    alpha: float = 0.05,
) -> SteigerV2Result:
    """Steiger 2.0 sensitivity diagnostic for exposure-vs-outcome directionality (TWAS-08).

    Distinguishes:
      - Quantitative exposure vs binary outcome (observed or liability scale).
      - Effective sample size `N_eff = 4 / (1/N_case + 1/N_ctrl)` vs total sample size.
      - Correlated instruments via LD matrix `R` (never summing correlated marginal r^2).
      - Sample overlap and instrument-selection winner's curse warnings.

    Remains strictly a sensitivity diagnostic (`is_diagnostic_only=True`), never proof of causality.
    """
    bx = np.asarray(beta_x, dtype=float).ravel()
    sx = np.asarray(se_x, dtype=float).ravel()
    by = np.asarray(beta_y, dtype=float).ravel()
    sy = np.asarray(se_y, dtype=float).ravel()

    if not (bx.size == sx.size == by.size == sy.size and bx.size >= 1):
        raise ValueError("beta_x, se_x, beta_y, se_y must have identical non-zero length.")
    if not (
        np.all(np.isfinite(bx))
        and np.all(np.isfinite(sx))
        and np.all(sx > 0.0)
        and np.all(np.isfinite(by))
        and np.all(np.isfinite(sy))
        and np.all(sy > 0.0)
    ):
        raise ValueError("All betas must be finite and all SEs must be strictly positive finite numbers.")

    n_exp = float(n_exposure)
    if not (math.isfinite(n_exp) and n_exp > 3.0):
        raise ValueError("n_exposure must be finite and > 3.")

    warnings_list: List[str] = []

    # Resolve outcome sample size and effective sample size
    if outcome_scale in (OutcomeScale.BINARY_OBSERVED, OutcomeScale.BINARY_LIABILITY):
        if n_outcome_cases is not None and n_outcome_controls is not None:
            n_out_eff = compute_binary_effective_n(n_outcome_cases, n_outcome_controls)
            n_out_total = float(n_outcome_cases) + float(n_outcome_controls)
            sample_case_prop = float(n_outcome_cases) / n_out_total
        elif n_outcome is not None and math.isfinite(float(n_outcome)) and float(n_outcome) > 3.0:
            # Missing case/control breakdown for binary trait -> fail closed on liability, warn strongly
            warnings_list.append(
                "BINARY_OUTCOME_MISSING_CASE_CONTROL_COUNTS: total N cannot be assumed equal to effective N."
            )
            return SteigerV2Result(
                r2_exposure=MissingSentinel(MissingReason.INVALID_INPUT, "Binary outcome requires n_outcome_cases and n_outcome_controls."),
                r2_outcome=MissingSentinel(MissingReason.INVALID_INPUT, "Binary outcome requires n_outcome_cases and n_outcome_controls."),
                n_exposure_effective=n_exp,
                n_outcome_effective=MissingSentinel(MissingReason.INVALID_INPUT, "Binary outcome requires n_outcome_cases and n_outcome_controls."),
                n_outcome_total=float(n_outcome),
                outcome_scale=outcome_scale,
                effective_instrument_rank=float(bx.size),
                steiger_z=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Case/control counts required for binary Steiger 2.0."),
                steiger_p=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Case/control counts required for binary Steiger 2.0."),
                direction="UNIDENTIFIABLE",
                is_diagnostic_only=True,
                warnings=tuple(warnings_list),
                bar_increment=BAR_INCREMENT,
            )
        else:
            raise ValueError("Binary outcome requires n_outcome_cases and n_outcome_controls.")
    else:
        if n_outcome is None or not (math.isfinite(float(n_outcome)) and float(n_outcome) > 3.0):
            raise ValueError("Quantitative outcome requires finite n_outcome > 3.")
        n_out_eff = float(n_outcome)
        n_out_total = float(n_outcome)
        sample_case_prop = 0.5

    if bx.size >= 2 and ld_matrix is None:
        warnings_list.append("MULTI_INSTRUMENT_MISSING_LD: LD matrix required to avoid double-counting correlated SNPs.")
        return SteigerV2Result(
            r2_exposure=MissingSentinel(MissingReason.LD_UNRESOLVED, "Missing LD matrix for multi-instrument Steiger 2.0."),
            r2_outcome=MissingSentinel(MissingReason.LD_UNRESOLVED, "Missing LD matrix for multi-instrument Steiger 2.0."),
            n_exposure_effective=n_exp,
            n_outcome_effective=n_out_eff,
            n_outcome_total=n_out_total,
            outcome_scale=outcome_scale,
            effective_instrument_rank=float(bx.size),
            steiger_z=MissingSentinel(MissingReason.LD_UNRESOLVED, "Missing LD matrix for multi-instrument Steiger 2.0."),
            steiger_p=MissingSentinel(MissingReason.LD_UNRESOLVED, "Missing LD matrix for multi-instrument Steiger 2.0."),
            direction="UNIDENTIFIABLE",
            is_diagnostic_only=True,
            warnings=tuple(warnings_list),
            bar_increment=BAR_INCREMENT,
        )

    zx = bx / sx
    zy = by / sy

    try:
        r2_exp, eff_rank = _joint_variance_explained(zx, n_exp, ld_matrix)
        r2_out_raw, _ = _joint_variance_explained(zy, n_out_eff, ld_matrix)
    except ValueError as exc:
        warnings_list.append(f"LD_COVARIANCE_UNIDENTIFIABLE: {exc}")
        return SteigerV2Result(
            r2_exposure=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, str(exc)),
            r2_outcome=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, str(exc)),
            n_exposure_effective=n_exp,
            n_outcome_effective=n_out_eff,
            n_outcome_total=n_out_total,
            outcome_scale=outcome_scale,
            effective_instrument_rank=float(bx.size),
            steiger_z=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, str(exc)),
            steiger_p=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, str(exc)),
            direction="UNIDENTIFIABLE",
            is_diagnostic_only=True,
            warnings=tuple(warnings_list),
            bar_increment=BAR_INCREMENT,
        )

    r2_out = r2_out_raw
    if outcome_scale == OutcomeScale.BINARY_LIABILITY:
        if outcome_prevalence is None:
            warnings_list.append("MISSING_OUTCOME_PREVALENCE_FOR_LIABILITY_SCALE")
            return SteigerV2Result(
                r2_exposure=r2_exp,
                r2_outcome=MissingSentinel(MissingReason.INVALID_INPUT, "outcome_prevalence required for BINARY_LIABILITY scale."),
                n_exposure_effective=n_exp,
                n_outcome_effective=n_out_eff,
                n_outcome_total=n_out_total,
                outcome_scale=outcome_scale,
                effective_instrument_rank=eff_rank,
                steiger_z=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Missing prevalence for liability scale."),
                steiger_p=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Missing prevalence for liability scale."),
                direction="UNIDENTIFIABLE",
                is_diagnostic_only=True,
                warnings=tuple(warnings_list),
                bar_increment=BAR_INCREMENT,
            )
        r2_out = _observed_to_liability_r2(r2_out_raw, outcome_prevalence, sample_case_prop)

    if sample_overlap_fraction > 0.0:
        warnings_list.append(
            f"SAMPLE_OVERLAP_WARNING: overlap_fraction={sample_overlap_fraction:.3f} may bias Steiger Z."
        )
    if selection_p_threshold is not None:
        warnings_list.append(
            "EXPOSURE_SELECTION_WINNERS_CURSE_WARNING: instruments selected on exposure p-values inflate r2_exposure."
        )
    if outcome_scale in (OutcomeScale.BINARY_OBSERVED, OutcomeScale.BINARY_LIABILITY) and n_out_eff < 0.5 * n_out_total:
        warnings_list.append(
            f"IMBALANCED_CASE_CONTROL_N_EFF: N_eff={n_out_eff:.1f} vs N_total={n_out_total:.1f}."
        )

    # Fisher z-transformation comparison using effective sample sizes
    r_exp = math.sqrt(min(0.999999, max(0.0, r2_exp)))
    r_out = math.sqrt(min(0.999999, max(0.0, r2_out)))
    fz_exp = 0.5 * math.log((1.0 + r_exp) / (1.0 - r_exp))
    fz_out = 0.5 * math.log((1.0 + r_out) / (1.0 - r_out))
    se_diff = math.sqrt(1.0 / (n_exp - 3.0) + 1.0 / (n_out_eff - 3.0))
    z_steiger = float((fz_exp - fz_out) / se_diff)
    p_steiger = float(2.0 * stats.norm.sf(abs(z_steiger)))

    if p_steiger < alpha and z_steiger > 0.0:
        direction = "EXPOSURE_TO_OUTCOME"
    elif p_steiger < alpha and z_steiger < 0.0:
        direction = "OUTCOME_TO_EXPOSURE"
    else:
        direction = "AMBIGUOUS_OR_INCONCLUSIVE"

    return SteigerV2Result(
        r2_exposure=r2_exp,
        r2_outcome=r2_out,
        n_exposure_effective=n_exp,
        n_outcome_effective=n_out_eff,
        n_outcome_total=n_out_total,
        outcome_scale=outcome_scale,
        effective_instrument_rank=eff_rank,
        steiger_z=z_steiger,
        steiger_p=p_steiger,
        direction=direction,
        is_diagnostic_only=True,
        warnings=tuple(warnings_list),
        bar_increment=BAR_INCREMENT,
    )
