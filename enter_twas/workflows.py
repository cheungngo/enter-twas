"""Strict separation of four top-level transcriptomic-genetic workflows (TWAS-01).

Implements ENTER-SIS 2.0 Section 8.2 (and benchmarks E103-05, E103-06):
  1. `PredictionTWASWorkflow`: Prediction-based TWAS using
       Z_TWAS = (w^T Z) / sqrt(w^T R w)
     with explicit weight-scaling validation (standardized vs raw genotype scale).
  2. `MarginalCisMRWorkflow`: Marginal cis-MR requiring genuine marginal eQTL
     effects and standard errors. Explicitly REJECTS prediction weights
     (`PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT`, E103-05) and REJECTS synthetic SE /
     fixed-F=16 substitutions (`se == abs(w)/4.0` or `uncertainty_provenance == "synthetic"`,
     E103-06) before any statistic is calculated.
  3. `SplicingAssociationWorkflow`: Junction- or transcript-specific splicing
     association preserving `MolecularPhenotypeIdentity`.
  4. `ColocalizationInputContract`: Harmonized regional summary-statistics contract
     rejecting prediction weights and synthetic uncertainty before colocalization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from ._compat import ENTER_CORE_WIRED
from .correlated_mr import CorrelatedMRResult, correlated_gls_ivw
from .molecular_direction import (
    MolecularPhenotypeIdentity,
    OrientedAssociationResult,
    orient_molecular_association,
)
from .types import BAR_INCREMENT, MaybeFloat, MissingReason, MissingSentinel, is_missing


class ExposureInputKind(str, Enum):
    """Explicit exposure domain type preventing invalid cross-workflow composition."""

    PREDICTION_WEIGHT = "prediction_weight"
    EQTL_MARGINAL = "eqtl_marginal"
    SQTL_JUNCTION = "sqtl_junction"
    SQTL_TRANSCRIPT = "sqtl_transcript"
    COLOC_SUMMARY = "coloc_summary"


class UncertaintyProvenance(str, Enum):
    """Provenance of standard errors / uncertainty estimates."""

    OBSERVED = "observed"
    ESTIMATED = "estimated"
    SYNTHETIC = "synthetic"
    MISSING = "missing"


class WorkflowValidationError(ValueError):
    """Fail-closed domain or uncertainty validation error raised before inference."""

    def __init__(self, error_code: str, detail: str) -> None:
        self.error_code = str(error_code)
        self.detail = str(detail)
        super().__init__(f"{self.error_code}: {self.detail}")


@dataclass(frozen=True)
class ExposureRecord:
    """Typed exposure input record carrying domain kind and uncertainty provenance."""

    gene_id: str
    variant_id: str
    effect: float
    se: MaybeFloat
    p_value: MaybeFloat
    input_kind: ExposureInputKind
    uncertainty_provenance: UncertaintyProvenance = UncertaintyProvenance.OBSERVED
    weight_scale: str = "standardized"
    genotype_sd: Optional[float] = None
    tissue: str = ""
    cohort_id: str = ""
    genome_build: str = "GRCh38"
    molecular_phenotype: str = "gene_expression"
    junction_id: Optional[str] = None
    transcript_id: Optional[str] = None


def _is_synthetic_fixed_f16(effect: float, se: float) -> bool:
    return abs(effect) > 0.0 and math.isclose(se, abs(effect) / 4.0, rel_tol=1e-6, abs_tol=1e-12)


def validate_mr_exposure_records(
    records: Sequence[ExposureRecord],
    *,
    allowed_kinds: Tuple[ExposureInputKind, ...] = (ExposureInputKind.EQTL_MARGINAL,),
) -> None:
    """Validate exposure records before MR or splicing inference (TWAS-01, E103-05, E103-06).

    Raises `WorkflowValidationError` on:
      - `PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT` (E103-05)
      - `SYNTHETIC_UNCERTAINTY_REJECTED` / `SYNTHETIC_SE_FIXED_F16_REJECTED` (E103-06)
      - Invalid or missing standard errors
    """
    if len(records) == 0:
        raise WorkflowValidationError("EMPTY_EXPOSURE_RECORDS", "At least one exposure record is required.")

    # Optional cross-check via enter-core v2.0.0 contracts when wired
    if ENTER_CORE_WIRED:
        from enter_core.contracts.measurement import QuantityKind, ScientificQuantity, validate_operation

        for rec in records:
            if rec.input_kind == ExposureInputKind.PREDICTION_WEIGHT:
                q = ScientificQuantity(
                    kind=QuantityKind.PREDICTION_WEIGHT,
                    entity_id=rec.gene_id,
                    molecular_phenotype=rec.molecular_phenotype,
                    scale=rec.weight_scale,
                    units="sd",
                    source_dataset=rec.cohort_id if rec.cohort_id else "UNSPECIFIED",
                    genome_build=rec.genome_build,
                    uncertainty_provenance=str(rec.uncertainty_provenance.value),
                )
                chk = validate_operation("cis_mr", q)
                if not chk.valid:
                    raise WorkflowValidationError(
                        "PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT",
                        f"Variant {rec.variant_id} ({rec.gene_id}): {chk.message}",
                    )

    for rec in records:
        kind = rec.input_kind if isinstance(rec.input_kind, ExposureInputKind) else ExposureInputKind(str(rec.input_kind))
        prov = (
            rec.uncertainty_provenance
            if isinstance(rec.uncertainty_provenance, UncertaintyProvenance)
            else UncertaintyProvenance(str(rec.uncertainty_provenance))
        )
        if kind == ExposureInputKind.PREDICTION_WEIGHT:
            raise WorkflowValidationError(
                "PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT",
                f"Variant {rec.variant_id} ({rec.gene_id}) is a prediction weight, not a marginal eQTL effect.",
            )
        if kind not in allowed_kinds:
            raise WorkflowValidationError(
                "INCOMPATIBLE_EXPOSURE_WORKFLOW_KIND",
                f"Variant {rec.variant_id} has kind={kind.value}, expected one of {[k.value for k in allowed_kinds]}.",
            )
        if prov == UncertaintyProvenance.SYNTHETIC:
            raise WorkflowValidationError(
                "SYNTHETIC_UNCERTAINTY_REJECTED",
                f"Variant {rec.variant_id} ({rec.gene_id}) carries synthetic uncertainty_provenance='synthetic'.",
            )
        if is_missing(rec.se) or not isinstance(rec.se, (int, float)):
            raise WorkflowValidationError(
                "MISSING_EXPOSURE_SE",
                f"Variant {rec.variant_id} ({rec.gene_id}) has missing standard error.",
            )
        se_val = float(rec.se)
        eff_val = float(rec.effect)
        if not (math.isfinite(eff_val) and math.isfinite(se_val) and se_val > 0.0):
            raise WorkflowValidationError(
                "INVALID_EXPOSURE_SE",
                f"Variant {rec.variant_id} ({rec.gene_id}) has non-finite effect or non-positive SE.",
            )
        if _is_synthetic_fixed_f16(eff_val, se_val):
            raise WorkflowValidationError(
                "SYNTHETIC_SE_FIXED_F16_REJECTED",
                f"Variant {rec.variant_id} ({rec.gene_id}) exhibits synthetic se == abs(w)/4.0 (fixed F=16).",
            )


@dataclass(frozen=True)
class PredictionTWASResult:
    """Output of PredictionTWASWorkflow (TWAS-01)."""

    gene_id: str
    z_twas: MaybeFloat
    p_value: MaybeFloat
    n_snps: int
    weight_scale: str
    variance_term: float
    workflow_kind: str = "prediction_twas"
    bar_increment: int = BAR_INCREMENT


class PredictionTWASWorkflow:
    """Workflow 1: Prediction-based TWAS using Z_TWAS = w^T Z / sqrt(w^T R w) with scale validation."""

    def run(
        self,
        gene_id: str,
        weights: Sequence[float],
        gwas_z: Sequence[float],
        ld_matrix: np.ndarray,
        *,
        weight_scale: str = "standardized",
        genotype_sds: Optional[Sequence[float]] = None,
    ) -> PredictionTWASResult:
        if weight_scale not in ("standardized", "raw_genotype"):
            raise WorkflowValidationError(
                "INVALID_WEIGHT_SCALE",
                f"weight_scale must be 'standardized' or 'raw_genotype', got {weight_scale!r}.",
            )
        w = np.asarray(weights, dtype=float).ravel()
        z = np.asarray(gwas_z, dtype=float).ravel()
        R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
        if w.size == 0 or w.size != z.size or R.shape != (w.size, w.size):
            raise WorkflowValidationError(
                "DIMENSION_MISMATCH",
                f"weights ({w.size}), gwas_z ({z.size}), and ld_matrix ({R.shape}) must match.",
            )
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(z)) and np.all(np.isfinite(R))):
            raise WorkflowValidationError("NON_FINITE_INPUT", "weights, gwas_z, and ld_matrix must be finite.")

        if weight_scale == "raw_genotype":
            if genotype_sds is None:
                raise WorkflowValidationError(
                    "MISSING_GENOTYPE_VARIANCE_SCALING",
                    "raw_genotype weights require genotype_sds to transform to standardized correlation scale.",
                )
            sds = np.asarray(genotype_sds, dtype=float).ravel()
            if sds.size != w.size or not (np.all(np.isfinite(sds)) and np.all(sds > 0.0)):
                raise WorkflowValidationError(
                    "INVALID_GENOTYPE_SDS",
                    "genotype_sds must be positive finite values matching weights length.",
                )
            w_eff = w * sds
        else:
            w_eff = w

        var_term = float(w_eff @ R @ w_eff)
        if not math.isfinite(var_term) or var_term <= 1e-18:
            return PredictionTWASResult(
                gene_id=gene_id,
                z_twas=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Non-positive w^T R w variance term."),
                p_value=MissingSentinel(MissingReason.UNIDENTIFIABLE_MODEL, "Non-positive w^T R w variance term."),
                n_snps=int(w.size),
                weight_scale=weight_scale,
                variance_term=var_term,
                workflow_kind="prediction_twas",
                bar_increment=BAR_INCREMENT,
            )

        z_twas = float((w_eff @ z) / math.sqrt(var_term))
        p_val = float(2.0 * stats.norm.sf(abs(z_twas)))
        return PredictionTWASResult(
            gene_id=gene_id,
            z_twas=z_twas,
            p_value=p_val,
            n_snps=int(w.size),
            weight_scale=weight_scale,
            variance_term=var_term,
            workflow_kind="prediction_twas",
            bar_increment=BAR_INCREMENT,
        )


@dataclass(frozen=True)
class MarginalCisMRResult:
    """Output of MarginalCisMRWorkflow (TWAS-01)."""

    gene_id: str
    mr_result: CorrelatedMRResult
    workflow_kind: str = "marginal_cis_mr"
    bar_increment: int = BAR_INCREMENT


class MarginalCisMRWorkflow:
    """Workflow 2: Marginal cis-MR strictly rejecting prediction weights and synthetic SEs."""

    def run(
        self,
        gene_id: str,
        exposures: Sequence[ExposureRecord],
        outcome_betas: Sequence[float],
        outcome_ses: Sequence[float],
        *,
        ld_matrix: Optional[np.ndarray] = None,
        f_threshold: float = 10.0,
        n_exposure: Optional[float] = None,
    ) -> MarginalCisMRResult:
        validate_mr_exposure_records(exposures, allowed_kinds=(ExposureInputKind.EQTL_MARGINAL,))
        bx = [float(r.effect) for r in exposures]
        sx = [float(r.se) for r in exposures]
        mr_res = correlated_gls_ivw(
            bx,
            sx,
            outcome_betas,
            outcome_ses,
            ld_matrix=ld_matrix,
            f_threshold=f_threshold,
            n_exposure=n_exposure,
        )
        return MarginalCisMRResult(
            gene_id=gene_id,
            mr_result=mr_res,
            workflow_kind="marginal_cis_mr",
            bar_increment=BAR_INCREMENT,
        )


@dataclass(frozen=True)
class SplicingAssociationResult:
    """Output of SplicingAssociationWorkflow preserving junction/transcript identity (TWAS-01 & TWAS-07)."""

    identity: MolecularPhenotypeIdentity
    mr_result: CorrelatedMRResult
    oriented_result: Optional[OrientedAssociationResult]
    workflow_kind: str = "splicing_association"
    bar_increment: int = BAR_INCREMENT


class SplicingAssociationWorkflow:
    """Workflow 3: Junction- or transcript-specific splicing association workflow."""

    def run(
        self,
        identity: MolecularPhenotypeIdentity,
        exposures: Sequence[ExposureRecord],
        outcome_betas: Sequence[float],
        outcome_ses: Sequence[float],
        *,
        ld_matrix: Optional[np.ndarray] = None,
        orientation_multiplier: Optional[float] = None,
        orientation_rationale: str = "",
        f_threshold: float = 10.0,
    ) -> SplicingAssociationResult:
        validate_mr_exposure_records(
            exposures,
            allowed_kinds=(ExposureInputKind.SQTL_JUNCTION, ExposureInputKind.SQTL_TRANSCRIPT),
        )
        bx = [float(r.effect) for r in exposures]
        sx = [float(r.se) for r in exposures]
        mr_res = correlated_gls_ivw(
            bx,
            sx,
            outcome_betas,
            outcome_ses,
            ld_matrix=ld_matrix,
            f_threshold=f_threshold,
        )
        oriented: Optional[OrientedAssociationResult] = None
        if mr_res.identifiable and isinstance(mr_res.theta, float) and isinstance(mr_res.se, float) and isinstance(mr_res.p_value, float):
            oriented = orient_molecular_association(
                identity,
                raw_beta=mr_res.theta,
                raw_se=mr_res.se,
                raw_p_value=mr_res.p_value,
                orientation_multiplier=orientation_multiplier,
                orientation_rationale=orientation_rationale,
            )
        return SplicingAssociationResult(
            identity=oriented.identity if oriented is not None else identity,
            mr_result=mr_res,
            oriented_result=oriented,
            workflow_kind="splicing_association",
            bar_increment=BAR_INCREMENT,
        )


@dataclass(frozen=True)
class ColocContractValidation:
    """Validation outcome for ColocalizationInputContract."""

    valid: bool
    n_aligned_variants: int
    reference_coverage: MaybeFloat
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]
    bar_increment: int = BAR_INCREMENT


@dataclass(frozen=True)
class ColocalizationInputContract:
    """Workflow 4: Harmonized regional summary-statistics contract for colocalization (TWAS-01)."""

    gene_id: str
    region_id: str
    genome_build: str
    variant_ids: Tuple[str, ...]
    beta_exposure: Tuple[float, ...]
    se_exposure: Tuple[float, ...]
    beta_outcome: Tuple[float, ...]
    se_outcome: Tuple[float, ...]
    exposure_kind: ExposureInputKind
    uncertainty_provenance: UncertaintyProvenance = UncertaintyProvenance.OBSERVED
    n_reference_variants: Optional[int] = None
    min_aligned_variants: int = 50

    def validate(self) -> ColocContractValidation:
        """Validate regional summary statistics before colocalization inference."""
        errors: List[str] = []
        warnings_list: List[str] = []

        if self.exposure_kind == ExposureInputKind.PREDICTION_WEIGHT:
            errors.append("PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT")
        if self.uncertainty_provenance == UncertaintyProvenance.SYNTHETIC:
            errors.append("SYNTHETIC_UNCERTAINTY_REJECTED")

        n_var = len(self.variant_ids)
        if not (
            n_var == len(self.beta_exposure) == len(self.se_exposure) == len(self.beta_outcome) == len(self.se_outcome)
        ):
            errors.append("LENGTH_MISMATCH_IN_REGIONAL_SUMMARY_STATISTICS")
        elif n_var == 0:
            errors.append("EMPTY_COLOC_LOCUS")
        else:
            for idx in range(n_var):
                bx = float(self.beta_exposure[idx])
                sx = float(self.se_exposure[idx])
                by = float(self.beta_outcome[idx])
                sy = float(self.se_outcome[idx])
                if not (math.isfinite(bx) and math.isfinite(sx) and sx > 0.0 and math.isfinite(by) and math.isfinite(sy) and sy > 0.0):
                    errors.append(f"NON_FINITE_OR_NON_POSITIVE_SE_AT_INDEX_{idx}")
                    break
                if _is_synthetic_fixed_f16(bx, sx):
                    errors.append("SYNTHETIC_SE_FIXED_F16_REJECTED")
                    break

        if n_var < self.min_aligned_variants:
            warnings_list.append(
                f"LOW_REGIONAL_COVERAGE: n_aligned_variants={n_var} < min_aligned_variants={self.min_aligned_variants}"
            )

        ref_cov: MaybeFloat
        if self.n_reference_variants is not None and self.n_reference_variants > 0:
            ref_cov = float(n_var) / float(self.n_reference_variants)
        else:
            ref_cov = MissingSentinel(MissingReason.NOT_EVALUATED, "n_reference_variants not provided.")

        return ColocContractValidation(
            valid=(len(errors) == 0),
            n_aligned_variants=n_var,
            reference_coverage=ref_cov,
            errors=tuple(errors),
            warnings=tuple(warnings_list),
            bar_increment=BAR_INCREMENT,
        )
