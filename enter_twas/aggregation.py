"""Covariance-aware cross-tissue aggregation and trait-contrast inference (enter-twas v2.1.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from enter_twas.types import MissingReason, MissingSentinel


def _two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


@dataclass(frozen=True)
class TissueAggregationResult:
    """Covariance-aware cross-tissue aggregation output."""

    z_meta: float | MissingSentinel
    p_value: float | MissingSentinel
    n_tissues: int
    effective_n_tissues: float | MissingSentinel
    cochran_q: float | MissingSentinel
    method: str
    signed: bool
    flags: tuple[str, ...] = ()


def aggregate_tissue_z(
    tissue_z: Sequence[float] | Mapping[str, float],
    covariance: np.ndarray,
    *,
    weights: Sequence[float] | None = None,
    method: str = "correlated_stouffer",
) -> TissueAggregationResult:
    """Aggregate tissue Z-scores using explicit cross-tissue covariance C.

    Z_meta = (a^T Z) / sqrt(a^T C a)
    T_eff  = (sum(a_i))^2 / (a^T C a)

    For T identical tissue models (C = 11^T), Z_meta equals Z_1 and T_eff = 1.0,
    preventing artificial sqrt(T) inflation.
    """
    z_arr = np.asarray(
        list(tissue_z.values()) if isinstance(tissue_z, Mapping) else list(tissue_z),
        dtype=float,
    )
    t = int(z_arr.size)
    if t == 0 or not np.all(np.isfinite(z_arr)):
        return TissueAggregationResult(
            z_meta=MissingSentinel(MissingReason.INVALID_INPUT, "INVALID_INPUT"),
            p_value=MissingSentinel(MissingReason.INVALID_INPUT, "INVALID_INPUT"),
            n_tissues=t,
            effective_n_tissues=MissingSentinel(MissingReason.INVALID_INPUT, "INVALID_INPUT"),
            cochran_q=MissingSentinel(MissingReason.INVALID_INPUT, "INVALID_INPUT"),
            method=method,
            signed=(method != "acat_unsigned"),
            flags=("INVALID_TISSUE_Z",),
        )

    cov = np.asarray(covariance, dtype=float)
    if cov.shape != (t, t) or not np.all(np.isfinite(cov)):
        raise ValueError(f"covariance must be finite ({t}, {t}); got {cov.shape}")

    if method == "acat_unsigned":
        # Unsigned omnibus ACAT across tissue two-sided p-values
        ps = np.clip(np.array([_two_sided_p(float(z)) for z in z_arr], dtype=float), 1e-300, 1.0 - 1e-15)
        w = np.ones(t, dtype=float) / t if weights is None else np.asarray(weights, dtype=float)
        w = w / np.sum(w)
        stat = float(np.sum(w * np.tan((0.5 - ps) * math.pi)))
        p_acat = float(0.5 - math.atan(stat) / math.pi)
        return TissueAggregationResult(
            z_meta=MissingSentinel(MissingReason.NOT_COMPUTED, "UNSIGNED_OMNIBUS_NO_SIGNED_Z"),
            p_value=min(1.0, max(0.0, p_acat)),
            n_tissues=t,
            effective_n_tissues=MissingSentinel(MissingReason.NOT_COMPUTED, "UNSIGNED_OMNIBUS"),
            cochran_q=MissingSentinel(MissingReason.NOT_COMPUTED, "UNSIGNED_OMNIBUS"),
            method=method,
            signed=False,
            flags=("UNSIGNED_AGGREGATION",),
        )

    if method != "correlated_stouffer":
        raise ValueError(f"Unsupported method: {method!r}")

    a = np.ones(t, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if a.shape != (t,) or not np.all(np.isfinite(a)):
        raise ValueError("weights must match tissue count and be finite.")

    denom_var = float(a @ cov @ a)
    if denom_var <= 1e-12:
        return TissueAggregationResult(
            z_meta=MissingSentinel(MissingReason.QC_FAIL, "DEGENERATE_COVARIANCE"),
            p_value=MissingSentinel(MissingReason.QC_FAIL, "DEGENERATE_COVARIANCE"),
            n_tissues=t,
            effective_n_tissues=MissingSentinel(MissingReason.QC_FAIL, "DEGENERATE_COVARIANCE"),
            cochran_q=MissingSentinel(MissingReason.QC_FAIL, "DEGENERATE_COVARIANCE"),
            method=method,
            signed=True,
            flags=("DEGENERATE_TISSUE_COVARIANCE",),
        )

    z_meta = float((a @ z_arr) / math.sqrt(denom_var))
    t_eff = float((float(np.sum(a)) ** 2) / denom_var)
    mean_z = float(np.mean(z_arr))
    q_stat = float(np.sum((z_arr - mean_z) ** 2))
    return TissueAggregationResult(
        z_meta=z_meta,
        p_value=_two_sided_p(z_meta),
        n_tissues=t,
        effective_n_tissues=t_eff,
        cochran_q=q_stat,
        method=method,
        signed=True,
        flags=(),
    )


@dataclass(frozen=True)
class TraitContrastResult:
    """Covariance-aware linear trait contrast D_g = (c^T Z_g) / sqrt(c^T Sigma_g c)."""

    raw_contrast: float | MissingSentinel
    adjusted_z: float | MissingSentinel
    p_value: float | MissingSentinel
    inferential: bool
    state: str
    strict_quadrant_match: bool
    individual_p_values: Mapping[str, float]
    joint_directional_support: bool
    flags: tuple[str, ...] = ()


def compute_trait_contrast(
    results: Mapping[str, float],
    contrast: Mapping[str, float],
    covariance: np.ndarray | None = None,
    *,
    quadrant_z_threshold: float = 1.96,
) -> TraitContrastResult:
    """Compute trait contrast D_g preserving raw, covariance-adjusted, and quadrant estimands.

    If *covariance* is None, returns an explicitly descriptive-only score
    (``inferential=False``, ``state='DESCRIPTIVE_ONLY'``) instead of an inferential Z-score.
    """
    traits = list(contrast.keys())
    if not traits or any(t not in results for t in traits):
        return TraitContrastResult(
            raw_contrast=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "MISSING_TRAIT"),
            adjusted_z=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "MISSING_TRAIT"),
            p_value=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "MISSING_TRAIT"),
            inferential=False,
            state="MISSING_INPUT",
            strict_quadrant_match=False,
            individual_p_values={},
            joint_directional_support=False,
            flags=("MISSING_CONTRAST_TRAIT",),
        )

    z_vec = np.array([float(results[t]) for t in traits], dtype=float)
    c_vec = np.array([float(contrast[t]) for t in traits], dtype=float)
    if not (np.all(np.isfinite(z_vec)) and np.all(np.isfinite(c_vec))):
        return TraitContrastResult(
            raw_contrast=MissingSentinel(MissingReason.INVALID_INPUT, "NON_FINITE"),
            adjusted_z=MissingSentinel(MissingReason.INVALID_INPUT, "NON_FINITE"),
            p_value=MissingSentinel(MissingReason.INVALID_INPUT, "NON_FINITE"),
            inferential=False,
            state="INVALID_INPUT",
            strict_quadrant_match=False,
            individual_p_values={},
            joint_directional_support=False,
            flags=("NON_FINITE_INPUT",),
        )

    raw_score = float(c_vec @ z_vec)
    indiv_p = {t: _two_sided_p(float(results[t])) for t in traits}
    strict_quad = all(
        (float(results[t]) * float(contrast[t]) > 0.0 and abs(float(results[t])) >= quadrant_z_threshold)
        for t in traits
        if float(contrast[t]) != 0.0
    )

    if covariance is None:
        return TraitContrastResult(
            raw_contrast=raw_score,
            adjusted_z=MissingSentinel(MissingReason.NOT_COMPUTED, "COVARIANCE_UNAVAILABLE"),
            p_value=MissingSentinel(MissingReason.NOT_COMPUTED, "COVARIANCE_UNAVAILABLE"),
            inferential=False,
            state="DESCRIPTIVE_ONLY",
            strict_quadrant_match=strict_quad,
            individual_p_values=indiv_p,
            joint_directional_support=strict_quad,
            flags=("NO_TRAIT_COVARIANCE_DESCRIPTIVE_ONLY",),
        )

    cov = np.asarray(covariance, dtype=float)
    k = len(traits)
    if cov.shape != (k, k) or not np.all(np.isfinite(cov)):
        raise ValueError(f"covariance must be finite ({k}, {k}); got {cov.shape}")
    denom_var = float(c_vec @ cov @ c_vec)
    if denom_var <= 1e-12:
        return TraitContrastResult(
            raw_contrast=raw_score,
            adjusted_z=MissingSentinel(MissingReason.QC_FAIL, "DEGENERATE_COVARIANCE"),
            p_value=MissingSentinel(MissingReason.QC_FAIL, "DEGENERATE_COVARIANCE"),
            inferential=False,
            state="DEGENERATE_COVARIANCE",
            strict_quadrant_match=strict_quad,
            individual_p_values=indiv_p,
            joint_directional_support=strict_quad,
            flags=("DEGENERATE_CONTRAST_VARIANCE",),
        )

    adj_z = raw_score / math.sqrt(denom_var)
    p_val = _two_sided_p(adj_z)
    return TraitContrastResult(
        raw_contrast=raw_score,
        adjusted_z=float(adj_z),
        p_value=p_val,
        inferential=True,
        state="COVARIANCE_ADJUSTED",
        strict_quadrant_match=strict_quad,
        individual_p_values=indiv_p,
        joint_directional_support=(strict_quad and p_val < 0.05),
        flags=(),
    )
