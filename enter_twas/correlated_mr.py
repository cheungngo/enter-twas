"""Correlated-instrument GLS-IVW and weak-instrument diagnostics (TWAS-03 & TWAS-04).

Implements ENTER-SIS 2.0 Section 8.4 & 8.5 (and benchmark E103-08):
  - TWAS-03: Generalized least-squares IVW for correlated instruments:
      Sigma_Y = D_Y R D_Y
      theta_hat = (beta_X^T Sigma_Y^{-1} beta_Y) / (beta_X^T Sigma_Y^{-1} beta_X)
    with explicit rank & condition-number diagnostics, effective instrument rank,
    and fail-closed unidentifiability handling (never falling back to independent IVW
    when instrument correlation is unknown).
  - TWAS-04: Weak-instrument diagnostics (min/median/max/mean marginal F, conditional F,
    effective instrument rank, exposure variance explained, selection-bias warning)
    and explicit `HeterogeneityStatus.NOT_APPLICABLE_SINGLE_IV` for single-instrument
    Wald rows (never reporting Q=0, Q_p=1, I^2=0 as evidence of homogeneity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .governance import HeterogeneityStatus
from .types import BAR_INCREMENT, MaybeFloat, MissingReason, MissingSentinel


@dataclass(frozen=True)
class WeakIVDiagnostics:
    """Comprehensive weak-instrument and identification diagnostics (TWAS-04)."""

    n_instruments: int
    min_marginal_f: float
    median_marginal_f: float
    max_marginal_f: float
    mean_marginal_f: float
    conditional_f: MaybeFloat
    effective_instrument_rank: float
    exposure_r2_explained: MaybeFloat
    selection_bias_warning: bool
    weak_iv_flag: bool
    weak_iv_warnings: Tuple[str, ...]


@dataclass(frozen=True)
class CorrelatedMRResult:
    """Correlated-instrument GLS-IVW or single-instrument Wald MR result (TWAS-03 & TWAS-04)."""

    theta: MaybeFloat
    se: MaybeFloat
    z_score: MaybeFloat
    p_value: MaybeFloat
    n_instruments: int
    effective_instrument_rank: float
    covariance_rank: int
    condition_number: MaybeFloat
    q_statistic: MaybeFloat
    q_df: int
    q_p_value: MaybeFloat
    i_squared: MaybeFloat
    heterogeneity_status: HeterogeneityStatus
    weak_iv: WeakIVDiagnostics
    identifiable: bool
    failure_reason: Optional[str]
    method: str
    bar_increment: int = BAR_INCREMENT


def _check_synthetic_fixed_f16(beta_x: np.ndarray, se_x: np.ndarray) -> None:
    """Reject synthetic SE = abs(w) / 4.0 (fixed F = 16) substitutions (E103-06)."""
    for idx in range(int(beta_x.size)):
        bx = float(beta_x[idx])
        sx = float(se_x[idx])
        if abs(bx) > 0.0 and math.isclose(sx, abs(bx) / 4.0, rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(
                f"SYNTHETIC_SE_FIXED_F16_REJECTED: instrument index {idx} has se_x == abs(beta_x)/4.0 "
                "(fixed F=16 synthetic substitution is forbidden in MR)."
            )


def compute_effective_instrument_rank(ld_matrix: np.ndarray) -> float:
    """Participation-ratio effective rank: (tr(R))^2 / tr(R^2)."""
    R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
    tr_r = float(np.trace(R))
    tr_r2 = float(np.sum(R * R))
    if tr_r2 <= 0.0:
        return 0.0
    return float((tr_r * tr_r) / tr_r2)


def compute_weak_iv_diagnostics(
    beta_x: Sequence[float],
    se_x: Sequence[float],
    *,
    ld_matrix: Optional[np.ndarray] = None,
    n_exposure: Optional[float] = None,
    f_threshold: float = 10.0,
    selection_p_threshold: Optional[float] = None,
) -> WeakIVDiagnostics:
    """Compute marginal F distribution, conditional F, effective rank, and weak-IV warnings."""
    bx = np.asarray(beta_x, dtype=float).ravel()
    sx = np.asarray(se_x, dtype=float).ravel()
    if bx.size == 0 or bx.size != sx.size:
        raise ValueError("beta_x and se_x must be non-empty arrays of identical length.")
    if not (np.all(np.isfinite(bx)) and np.all(np.isfinite(sx)) and np.all(sx > 0.0)):
        raise ValueError("beta_x must be finite and se_x must be strictly positive finite.")

    k = int(bx.size)
    f_vals = (bx / sx) ** 2
    min_f = float(np.min(f_vals))
    med_f = float(np.median(f_vals))
    max_f = float(np.max(f_vals))
    mean_f = float(np.mean(f_vals))

    warnings_list: List[str] = []
    conditional_f: MaybeFloat
    eff_rank: float
    r2_exp: MaybeFloat

    if k == 1:
        eff_rank = 1.0
        conditional_f = min_f
        if n_exposure is not None and math.isfinite(float(n_exposure)) and float(n_exposure) > 0.0:
            r2_exp = float(min_f / (min_f + float(n_exposure)))
        else:
            r2_exp = MissingSentinel(MissingReason.NOT_EVALUATED, "n_exposure not provided for R^2_exp.")
    else:
        if ld_matrix is None:
            eff_rank = float(k)
            conditional_f = MissingSentinel(
                MissingReason.LD_UNRESOLVED,
                "LD matrix required to compute conditional F and effective rank for k >= 2 instruments.",
            )
            r2_exp = MissingSentinel(
                MissingReason.LD_UNRESOLVED,
                "LD matrix required to compute joint exposure R^2 for k >= 2 instruments.",
            )
            warnings_list.append("LD_UNRESOLVED_FOR_CONDITIONAL_F")
        else:
            R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
            if R.shape != (k, k):
                raise ValueError(f"ld_matrix shape {R.shape} does not match k={k}.")
            eff_rank = compute_effective_instrument_rank(R)
            eigvals = np.linalg.eigvalsh(R)
            if float(np.min(eigvals)) <= 1e-10:
                conditional_f = MissingSentinel(
                    MissingReason.UNIDENTIFIABLE_MODEL,
                    "Rank-deficient LD matrix prevents conditional F estimation.",
                )
                r2_exp = MissingSentinel(
                    MissingReason.UNIDENTIFIABLE_MODEL,
                    "Rank-deficient LD matrix prevents joint exposure R^2 estimation.",
                )
                warnings_list.append("RANK_DEFICIENT_LD_CONDITIONAL_F")
            else:
                z_x = bx / sx
                q_x = max(0.0, float(z_x @ np.linalg.solve(R, z_x)))
                conditional_f = float(q_x / max(1.0, eff_rank))
                if n_exposure is not None and math.isfinite(float(n_exposure)) and float(n_exposure) > 0.0:
                    r2_exp = float(q_x / (q_x + float(n_exposure)))
                else:
                    r2_exp = MissingSentinel(MissingReason.NOT_EVALUATED, "n_exposure not provided for R^2_exp.")

    weak_flag = False
    if min_f < f_threshold:
        weak_flag = True
        warnings_list.append(f"MIN_MARGINAL_F_BELOW_THRESHOLD ({min_f:.2f} < {f_threshold:.2f})")
    if isinstance(conditional_f, float) and conditional_f < f_threshold:
        weak_flag = True
        warnings_list.append(f"CONDITIONAL_F_BELOW_THRESHOLD ({conditional_f:.2f} < {f_threshold:.2f})")

    selection_bias_warning = bool(
        weak_flag or (selection_p_threshold is not None and min_f < 20.0)
    )
    if selection_p_threshold is not None and min_f < 20.0:
        warnings_list.append("WINNERS_CURSE_SELECTION_BIAS_RISK")

    return WeakIVDiagnostics(
        n_instruments=k,
        min_marginal_f=min_f,
        median_marginal_f=med_f,
        max_marginal_f=max_f,
        mean_marginal_f=mean_f,
        conditional_f=conditional_f,
        effective_instrument_rank=eff_rank,
        exposure_r2_explained=r2_exp,
        selection_bias_warning=selection_bias_warning,
        weak_iv_flag=weak_flag,
        weak_iv_warnings=tuple(warnings_list),
    )


def correlated_gls_ivw(
    beta_x: Sequence[float],
    se_x: Sequence[float],
    beta_y: Sequence[float],
    se_y: Sequence[float],
    *,
    ld_matrix: Optional[np.ndarray] = None,
    f_threshold: float = 10.0,
    max_condition_number: float = 1e8,
    n_exposure: Optional[float] = None,
    selection_p_threshold: Optional[float] = None,
) -> CorrelatedMRResult:
    """Generalized least-squares IVW for correlated instruments (TWAS-03 & TWAS-04).

    For k = 1:
      - Returns Wald ratio with `HeterogeneityStatus.NOT_APPLICABLE_SINGLE_IV`
        and typed `MissingSentinel` for Q, Q_p, and I^2 (never Q=0, Q_p=1, I^2=0).
    For k >= 2:
      - Requires explicit `ld_matrix` R (fails closed if missing; never assumes R = I).
      - Computes Sigma_Y = D_Y R D_Y, checks rank and condition number, and solves:
          theta_hat = (beta_X^T Sigma_Y^{-1} beta_Y) / (beta_X^T Sigma_Y^{-1} beta_X)
          Var(theta_hat) = 1 / (beta_X^T Sigma_Y^{-1} beta_X)
      - Computes covariance-aware heterogeneity Q = (beta_Y - theta_hat * beta_X)^T Sigma_Y^{-1} (beta_Y - theta_hat * beta_X).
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
        raise ValueError("All betas must be finite and all SEs must be strictly positive finite.")

    _check_synthetic_fixed_f16(bx, sx)

    k = int(bx.size)
    weak_diag = compute_weak_iv_diagnostics(
        bx,
        sx,
        ld_matrix=ld_matrix,
        n_exposure=n_exposure,
        f_threshold=f_threshold,
        selection_p_threshold=selection_p_threshold,
    )

    # Single-instrument Wald ratio (TWAS-04: explicit NOT_APPLICABLE_SINGLE_IV)
    if k == 1:
        if abs(float(bx[0])) <= 1e-15:
            return CorrelatedMRResult(
                theta=MissingSentinel(MissingReason.DIVISION_BY_ZERO, "Exposure beta is zero."),
                se=MissingSentinel(MissingReason.DIVISION_BY_ZERO, "Exposure beta is zero."),
                z_score=MissingSentinel(MissingReason.DIVISION_BY_ZERO, "Exposure beta is zero."),
                p_value=MissingSentinel(MissingReason.DIVISION_BY_ZERO, "Exposure beta is zero."),
                n_instruments=1,
                effective_instrument_rank=1.0,
                covariance_rank=0,
                condition_number=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Zero exposure beta."),
                q_statistic=MissingSentinel(MissingReason.NOT_APPLICABLE_SINGLE_IV, "Single IV: Q not estimable."),
                q_df=0,
                q_p_value=MissingSentinel(MissingReason.NOT_APPLICABLE_SINGLE_IV, "Single IV: Q_p not estimable."),
                i_squared=MissingSentinel(MissingReason.NOT_APPLICABLE_SINGLE_IV, "Single IV: I^2 not estimable."),
                heterogeneity_status=HeterogeneityStatus.NOT_APPLICABLE_SINGLE_IV,
                weak_iv=weak_diag,
                identifiable=False,
                failure_reason="ZERO_EXPOSURE_EFFECT",
                method="wald_ratio",
                bar_increment=BAR_INCREMENT,
            )

        theta_val = float(by[0] / bx[0])
        se_val = float(abs(sy[0] / bx[0]))
        z_val = float(theta_val / se_val)
        p_val = float(2.0 * stats.norm.sf(abs(z_val)))
        return CorrelatedMRResult(
            theta=theta_val,
            se=se_val,
            z_score=z_val,
            p_value=p_val,
            n_instruments=1,
            effective_instrument_rank=1.0,
            covariance_rank=1,
            condition_number=1.0,
            q_statistic=MissingSentinel(MissingReason.NOT_APPLICABLE_SINGLE_IV, "Single IV: Q not estimable."),
            q_df=0,
            q_p_value=MissingSentinel(MissingReason.NOT_APPLICABLE_SINGLE_IV, "Single IV: Q_p not estimable."),
            i_squared=MissingSentinel(MissingReason.NOT_APPLICABLE_SINGLE_IV, "Single IV: I^2 not estimable."),
            heterogeneity_status=HeterogeneityStatus.NOT_APPLICABLE_SINGLE_IV,
            weak_iv=weak_diag,
            identifiable=True,
            failure_reason=None,
            method="wald_ratio",
            bar_increment=BAR_INCREMENT,
        )

    # Multi-instrument GLS-IVW requires explicit LD matrix (fail closed if missing)
    if ld_matrix is None:
        return CorrelatedMRResult(
            theta=MissingSentinel(MissingReason.LD_UNRESOLVED, "Correlated GLS-IVW requires an explicit LD matrix."),
            se=MissingSentinel(MissingReason.LD_UNRESOLVED, "Correlated GLS-IVW requires an explicit LD matrix."),
            z_score=MissingSentinel(MissingReason.LD_UNRESOLVED, "Correlated GLS-IVW requires an explicit LD matrix."),
            p_value=MissingSentinel(MissingReason.LD_UNRESOLVED, "Correlated GLS-IVW requires an explicit LD matrix."),
            n_instruments=k,
            effective_instrument_rank=weak_diag.effective_instrument_rank,
            covariance_rank=0,
            condition_number=MissingSentinel(MissingReason.LD_UNRESOLVED, "LD matrix missing."),
            q_statistic=MissingSentinel(MissingReason.LD_UNRESOLVED, "LD matrix missing."),
            q_df=k - 1,
            q_p_value=MissingSentinel(MissingReason.LD_UNRESOLVED, "LD matrix missing."),
            i_squared=MissingSentinel(MissingReason.LD_UNRESOLVED, "LD matrix missing."),
            heterogeneity_status=HeterogeneityStatus.INVALID_COVARIANCE,
            weak_iv=weak_diag,
            identifiable=False,
            failure_reason="MISSING_LD_MATRIX_FOR_CORRELATED_IVW",
            method="correlated_gls_ivw",
            bar_increment=BAR_INCREMENT,
        )

    R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
    if R.shape != (k, k) or not np.all(np.isfinite(R)):
        return CorrelatedMRResult(
            theta=MissingSentinel(MissingReason.INVALID_INPUT, "Invalid LD matrix shape or non-finite values."),
            se=MissingSentinel(MissingReason.INVALID_INPUT, "Invalid LD matrix shape or non-finite values."),
            z_score=MissingSentinel(MissingReason.INVALID_INPUT, "Invalid LD matrix shape or non-finite values."),
            p_value=MissingSentinel(MissingReason.INVALID_INPUT, "Invalid LD matrix shape or non-finite values."),
            n_instruments=k,
            effective_instrument_rank=weak_diag.effective_instrument_rank,
            covariance_rank=0,
            condition_number=MissingSentinel(MissingReason.INVALID_INPUT, "Invalid LD matrix."),
            q_statistic=MissingSentinel(MissingReason.INVALID_INPUT, "Invalid LD matrix."),
            q_df=k - 1,
            q_p_value=MissingSentinel(MissingReason.INVALID_INPUT, "Invalid LD matrix."),
            i_squared=MissingSentinel(MissingReason.INVALID_INPUT, "Invalid LD matrix."),
            heterogeneity_status=HeterogeneityStatus.INVALID_COVARIANCE,
            weak_iv=weak_diag,
            identifiable=False,
            failure_reason="INVALID_LD_MATRIX",
            method="correlated_gls_ivw",
            bar_increment=BAR_INCREMENT,
        )

    sigma_y = (sy[:, None] * R) * sy[None, :]
    sigma_y = 0.5 * (sigma_y + sigma_y.T)

    eigvals_r = np.linalg.eigvalsh(R)
    eigvals_sig = np.linalg.eigvalsh(sigma_y)
    min_eig_r = float(np.min(eigvals_r))
    min_eig_sig = float(np.min(eigvals_sig))
    max_eig_sig = float(np.max(eigvals_sig))
    cov_rank = int(np.sum(eigvals_r > 1e-10))

    if min_eig_r <= 1e-10 or min_eig_sig <= 1e-18:
        cond_val: MaybeFloat = MissingSentinel(
            MissingReason.UNIDENTIFIABLE_MODEL,
            f"Rank-deficient covariance (rank={cov_rank}/{k}, min_eig_R={min_eig_r:.3e}).",
        )
        return CorrelatedMRResult(
            theta=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Rank-deficient instrument covariance."),
            se=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Rank-deficient instrument covariance."),
            z_score=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Rank-deficient instrument covariance."),
            p_value=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Rank-deficient instrument covariance."),
            n_instruments=k,
            effective_instrument_rank=weak_diag.effective_instrument_rank,
            covariance_rank=cov_rank,
            condition_number=cond_val,
            q_statistic=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Rank-deficient covariance."),
            q_df=k - 1,
            q_p_value=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Rank-deficient covariance."),
            i_squared=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Rank-deficient covariance."),
            heterogeneity_status=HeterogeneityStatus.INVALID_COVARIANCE,
            weak_iv=weak_diag,
            identifiable=False,
            failure_reason="RANK_DEFICIENT_COVARIANCE",
            method="correlated_gls_ivw",
            bar_increment=BAR_INCREMENT,
        )

    cond_num = float(max_eig_sig / min_eig_sig)
    if cond_num > max_condition_number:
        return CorrelatedMRResult(
            theta=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, f"Ill-conditioned covariance (cond={cond_num:.3e})."),
            se=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, f"Ill-conditioned covariance (cond={cond_num:.3e})."),
            z_score=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, f"Ill-conditioned covariance (cond={cond_num:.3e})."),
            p_value=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, f"Ill-conditioned covariance (cond={cond_num:.3e})."),
            n_instruments=k,
            effective_instrument_rank=weak_diag.effective_instrument_rank,
            covariance_rank=cov_rank,
            condition_number=cond_num,
            q_statistic=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Ill-conditioned covariance."),
            q_df=k - 1,
            q_p_value=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Ill-conditioned covariance."),
            i_squared=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Ill-conditioned covariance."),
            heterogeneity_status=HeterogeneityStatus.INVALID_COVARIANCE,
            weak_iv=weak_diag,
            identifiable=False,
            failure_reason="ILL_CONDITIONED_COVARIANCE",
            method="correlated_gls_ivw",
            bar_increment=BAR_INCREMENT,
        )

    sig_inv_bx = np.linalg.solve(sigma_y, bx)
    sig_inv_by = np.linalg.solve(sigma_y, by)
    denom = float(bx @ sig_inv_bx)
    if denom <= 1e-18:
        return CorrelatedMRResult(
            theta=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Zero GLS information denominator."),
            se=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Zero GLS information denominator."),
            z_score=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Zero GLS information denominator."),
            p_value=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Zero GLS information denominator."),
            n_instruments=k,
            effective_instrument_rank=weak_diag.effective_instrument_rank,
            covariance_rank=cov_rank,
            condition_number=cond_num,
            q_statistic=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Zero GLS denominator."),
            q_df=k - 1,
            q_p_value=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Zero GLS denominator."),
            i_squared=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Zero GLS denominator."),
            heterogeneity_status=HeterogeneityStatus.INVALID_COVARIANCE,
            weak_iv=weak_diag,
            identifiable=False,
            failure_reason="ZERO_GLS_INFORMATION",
            method="correlated_gls_ivw",
            bar_increment=BAR_INCREMENT,
        )

    theta_hat = float((bx @ sig_inv_by) / denom)
    se_hat = float(math.sqrt(1.0 / denom))
    z_hat = float(theta_hat / se_hat)
    p_hat = float(2.0 * stats.norm.sf(abs(z_hat)))

    resid = by - theta_hat * bx
    q_stat = max(0.0, float(resid @ np.linalg.solve(sigma_y, resid)))
    q_df = k - 1
    q_p = float(stats.chi2.sf(q_stat, df=q_df))
    i2 = float(max(0.0, (q_stat - float(q_df)) / q_stat)) if q_stat > 0.0 else 0.0

    if weak_diag.weak_iv_flag:
        het_status = HeterogeneityStatus.WEAK_INSTRUMENT
    elif q_p < 0.05:
        het_status = HeterogeneityStatus.HETEROGENEITY_DETECTED
    else:
        het_status = HeterogeneityStatus.NO_HETEROGENEITY_DETECTED

    return CorrelatedMRResult(
        theta=theta_hat,
        se=se_hat,
        z_score=z_hat,
        p_value=p_hat,
        n_instruments=k,
        effective_instrument_rank=weak_diag.effective_instrument_rank,
        covariance_rank=cov_rank,
        condition_number=cond_num,
        q_statistic=q_stat,
        q_df=q_df,
        q_p_value=q_p,
        i_squared=i2,
        heterogeneity_status=het_status,
        weak_iv=weak_diag,
        identifiable=True,
        failure_reason=None,
        method="correlated_gls_ivw",
        bar_increment=BAR_INCREMENT,
    )
