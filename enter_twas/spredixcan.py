"""Canonical S-PrediXcan engine with explicit weight/covariance scale contracts (enter-twas v2.1.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from enter_twas.types import MissingReason, MissingSentinel

_COMPLEMENT: dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _is_palindromic(a1: str, a2: str) -> bool:
    u1, u2 = a1.upper(), a2.upper()
    return _COMPLEMENT.get(u1) == u2


@dataclass(frozen=True)
class ModelSNP:
    """Single variant entry in a PrediXcan/PredictDB gene expression model."""

    snp_id: str
    effect_allele: str
    other_allele: str
    weight: float


@dataclass(frozen=True)
class GWASSNP:
    """Single variant GWAS summary entry."""

    snp_id: str
    effect_allele: str
    other_allele: str
    z_score: float


@dataclass(frozen=True)
class SPrediXcanResult:
    """Audited S-PrediXcan result with full scale and alignment diagnostics."""

    gene_id: str
    z_score: float | MissingSentinel
    p_value: float | MissingSentinel
    n_model_snps: int
    n_matched_snps: int
    n_allele_aligned: int
    n_palindromic_dropped: int
    model_variance: float | MissingSentinel
    variance_coverage: float | MissingSentinel
    weight_scale: str
    covariance_scale: str
    model_strength_metric: float | MissingSentinel
    ld_audit_status: str
    flags: tuple[str, ...] = ()


def _align_allele_sign(
    m_ea: str,
    m_oa: str,
    g_ea: str,
    g_oa: str,
    *,
    allele_policy: str,
) -> float | None:
    """Return +1.0, -1.0, or None if unresolved / palindromic under STRICT policy."""
    mea, moa = m_ea.upper(), m_oa.upper()
    gea, goa = g_ea.upper(), g_oa.upper()
    if allele_policy == "STRICT" and _is_palindromic(mea, moa):
        return None
    if mea == gea and moa == goa:
        return 1.0
    if mea == goa and moa == gea:
        return -1.0
    c_mea, c_moa = _COMPLEMENT.get(mea), _COMPLEMENT.get(moa)
    if c_mea == gea and c_moa == goa:
        return 1.0
    if c_mea == goa and c_moa == gea:
        return -1.0
    return None


def _two_sided_p_from_z(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def compute_spredixcan(
    gene_id: str,
    model: Sequence[ModelSNP],
    gwas: Mapping[str, GWASSNP],
    covariance: np.ndarray | None,
    covariance_snps: Sequence[str] | None = None,
    *,
    weight_scale: str = "RAW_DOSAGE",
    allele_policy: str = "STRICT",
    missing_covariance: str = "REFUSE",
    model_r2: float | None = None,
) -> SPrediXcanResult:
    """Compute canonical S-PrediXcan Z_g with explicit RAW_DOSAGE vs STANDARDIZED scaling.

    - RAW_DOSAGE (PredictDB genotype covariance Sigma):
        Z_g = (sum_j w_j * sigma_j * Z_j) / sqrt(w^T Sigma w),  sigma_j = sqrt(Sigma_jj)
    - STANDARDIZED (correlation matrix R with unit diagonal):
        Z_g = (sum_j w_j * Z_j) / sqrt(w^T R w)

    For a single-SNP model with nonzero weight w_1, both formulations reduce exactly to
    sign(w_1) * Z_1 (aligned to the model effect allele).
    """
    if weight_scale not in {"RAW_DOSAGE", "STANDARDIZED"}:
        raise ValueError(f"Unsupported weight_scale: {weight_scale!r}")
    if allele_policy not in {"STRICT", "PERMISSIVE"}:
        raise ValueError(f"Unsupported allele_policy: {allele_policy!r}")
    if missing_covariance not in {"REFUSE"}:
        raise ValueError("Only missing_covariance='REFUSE' is permitted in empirical S-PrediXcan.")

    cov_scale = "GENOTYPE_COVARIANCE" if weight_scale == "RAW_DOSAGE" else "CORRELATION"
    n_model = len(model)
    strength: float | MissingSentinel = (
        float(model_r2) if model_r2 is not None and math.isfinite(model_r2) else MissingSentinel(MissingReason.NOT_EVALUATED, "NOT_PROVIDED")
    )

    if covariance is None or covariance_snps is None or n_model == 0:
        return SPrediXcanResult(
            gene_id=gene_id,
            z_score=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "MISSING_COVARIANCE"),
            p_value=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "MISSING_COVARIANCE"),
            n_model_snps=n_model,
            n_matched_snps=0,
            n_allele_aligned=0,
            n_palindromic_dropped=0,
            model_variance=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "MISSING_COVARIANCE"),
            variance_coverage=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "MISSING_COVARIANCE"),
            weight_scale=weight_scale,
            covariance_scale=cov_scale,
            model_strength_metric=strength,
            ld_audit_status="MISSING_COVARIANCE",
            flags=("COVARIANCE_MISSING_REFUSED",),
        )

    cov_arr = np.asarray(covariance, dtype=float)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1] or cov_arr.shape[0] != len(covariance_snps):
        raise ValueError("covariance matrix must be square matching covariance_snps.")
    if not np.all(np.isfinite(cov_arr)):
        return SPrediXcanResult(
            gene_id=gene_id,
            z_score=MissingSentinel(MissingReason.INVALID_INPUT, "NON_FINITE_COVARIANCE"),
            p_value=MissingSentinel(MissingReason.INVALID_INPUT, "NON_FINITE_COVARIANCE"),
            n_model_snps=n_model,
            n_matched_snps=0,
            n_allele_aligned=0,
            n_palindromic_dropped=0,
            model_variance=MissingSentinel(MissingReason.INVALID_INPUT, "NON_FINITE_COVARIANCE"),
            variance_coverage=MissingSentinel(MissingReason.INVALID_INPUT, "NON_FINITE_COVARIANCE"),
            weight_scale=weight_scale,
            covariance_scale=cov_scale,
            model_strength_metric=strength,
            ld_audit_status="NON_FINITE_COVARIANCE",
            flags=("NON_FINITE_COVARIANCE",),
        )

    cov_idx = {sid: idx for idx, sid in enumerate(covariance_snps)}
    model_cov_indices: list[int] = []
    model_weights_all: list[float] = []
    matched_cov_indices: list[int] = []
    matched_weights: list[float] = []
    matched_z: list[float] = []
    n_palindromic = 0
    n_matched_raw = 0

    for msnp in model:
        if msnp.snp_id in cov_idx:
            model_cov_indices.append(cov_idx[msnp.snp_id])
            model_weights_all.append(float(msnp.weight))
        gsnp = gwas.get(msnp.snp_id)
        if gsnp is None or msnp.snp_id not in cov_idx:
            continue
        n_matched_raw += 1
        if allele_policy == "STRICT" and _is_palindromic(msnp.effect_allele, msnp.other_allele):
            n_palindromic += 1
            continue
        sgn = _align_allele_sign(
            msnp.effect_allele,
            msnp.other_allele,
            gsnp.effect_allele,
            gsnp.other_allele,
            allele_policy=allele_policy,
        )
        if sgn is None or not math.isfinite(gsnp.z_score) or not math.isfinite(msnp.weight):
            continue
        matched_cov_indices.append(cov_idx[msnp.snp_id])
        matched_weights.append(float(msnp.weight))
        matched_z.append(float(sgn * gsnp.z_score))

    n_aligned = len(matched_cov_indices)
    if n_aligned == 0:
        return SPrediXcanResult(
            gene_id=gene_id,
            z_score=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OVERLAP_SNPS"),
            p_value=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OVERLAP_SNPS"),
            n_model_snps=n_model,
            n_matched_snps=n_matched_raw,
            n_allele_aligned=0,
            n_palindromic_dropped=n_palindromic,
            model_variance=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OVERLAP_SNPS"),
            variance_coverage=MissingSentinel(MissingReason.NO_OVERLAP_SNPS, "NO_OVERLAP_SNPS"),
            weight_scale=weight_scale,
            covariance_scale=cov_scale,
            model_strength_metric=strength,
            ld_audit_status="NO_OVERLAP_SNPS",
            flags=("NO_ALIGNED_SNPS",),
        )

    sub_cov = cov_arr[np.ix_(matched_cov_indices, matched_cov_indices)]
    diag = np.diag(sub_cov)
    if np.any(diag <= 0.0):
        return SPrediXcanResult(
            gene_id=gene_id,
            z_score=MissingSentinel(MissingReason.INVALID_INPUT, "INVALID_COVARIANCE"),
            p_value=MissingSentinel(MissingReason.INVALID_INPUT, "INVALID_COVARIANCE"),
            n_model_snps=n_model,
            n_matched_snps=n_matched_raw,
            n_allele_aligned=n_aligned,
            n_palindromic_dropped=n_palindromic,
            model_variance=MissingSentinel(MissingReason.INVALID_INPUT, "INVALID_COVARIANCE"),
            variance_coverage=MissingSentinel(MissingReason.INVALID_INPUT, "INVALID_COVARIANCE"),
            weight_scale=weight_scale,
            covariance_scale=cov_scale,
            model_strength_metric=strength,
            ld_audit_status="NON_POSITIVE_VARIANCE",
            flags=("NON_POSITIVE_COVARIANCE_DIAGONAL",),
        )

    if weight_scale == "STANDARDIZED" and not np.allclose(diag, 1.0, atol=1e-3):
        return SPrediXcanResult(
            gene_id=gene_id,
            z_score=MissingSentinel(MissingReason.INVALID_INPUT, "INCOMPATIBLE_SCALE"),
            p_value=MissingSentinel(MissingReason.INVALID_INPUT, "INCOMPATIBLE_SCALE"),
            n_model_snps=n_model,
            n_matched_snps=n_matched_raw,
            n_allele_aligned=n_aligned,
            n_palindromic_dropped=n_palindromic,
            model_variance=MissingSentinel(MissingReason.INVALID_INPUT, "INCOMPATIBLE_SCALE"),
            variance_coverage=MissingSentinel(MissingReason.INVALID_INPUT, "INCOMPATIBLE_SCALE"),
            weight_scale=weight_scale,
            covariance_scale=cov_scale,
            model_strength_metric=strength,
            ld_audit_status="SCALE_MISMATCH_CORRELATION_EXPECTED",
            flags=("STANDARDIZED_WEIGHT_WITH_NON_UNIT_DIAG",),
        )

    w_vec = np.asarray(matched_weights, dtype=float)
    z_vec = np.asarray(matched_z, dtype=float)
    matched_var = float(w_vec @ sub_cov @ w_vec)
    if matched_var <= 0.0 or not math.isfinite(matched_var):
        return SPrediXcanResult(
            gene_id=gene_id,
            z_score=MissingSentinel(MissingReason.QC_FAIL, "ZERO_MODEL_VARIANCE"),
            p_value=MissingSentinel(MissingReason.QC_FAIL, "ZERO_MODEL_VARIANCE"),
            n_model_snps=n_model,
            n_matched_snps=n_matched_raw,
            n_allele_aligned=n_aligned,
            n_palindromic_dropped=n_palindromic,
            model_variance=MissingSentinel(MissingReason.QC_FAIL, "ZERO_MODEL_VARIANCE"),
            variance_coverage=MissingSentinel(MissingReason.QC_FAIL, "ZERO_MODEL_VARIANCE"),
            weight_scale=weight_scale,
            covariance_scale=cov_scale,
            model_strength_metric=strength,
            ld_audit_status="ZERO_MODEL_VARIANCE",
            flags=("ZERO_MODEL_VARIANCE",),
        )

    full_cov = cov_arr[np.ix_(model_cov_indices, model_cov_indices)]
    w_full = np.asarray(model_weights_all, dtype=float)
    full_var = float(w_full @ full_cov @ w_full)
    var_cov: float | MissingSentinel = (
        min(1.0, max(0.0, matched_var / full_var))
        if full_var > 0.0 and math.isfinite(full_var)
        else MissingSentinel(MissingReason.NOT_COMPUTED, "FULL_MODEL_VARIANCE_UNAVAILABLE")
    )

    if weight_scale == "RAW_DOSAGE":
        sigmas = np.sqrt(diag)
        numerator = float(np.sum(w_vec * sigmas * z_vec))
    else:
        numerator = float(np.dot(w_vec, z_vec))

    z_g = numerator / math.sqrt(matched_var)
    p_g = _two_sided_p_from_z(z_g)
    return SPrediXcanResult(
        gene_id=gene_id,
        z_score=float(z_g),
        p_value=float(p_g),
        n_model_snps=n_model,
        n_matched_snps=n_matched_raw,
        n_allele_aligned=n_aligned,
        n_palindromic_dropped=n_palindromic,
        model_variance=matched_var,
        variance_coverage=var_cov,
        weight_scale=weight_scale,
        covariance_scale=cov_scale,
        model_strength_metric=strength,
        ld_audit_status="PASS",
        flags=(),
    )
