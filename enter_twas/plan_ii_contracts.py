"""ENTER-SIS 2.0 Plan I (TW-1..TW-3) & Plan II (TW-5..TW-12) contracts for enter-twas v3.1.0."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# TW-1 & TW-5: Separate PredictionWeightSet, MarginalQTLStatistics, InstrumentSet
# ---------------------------------------------------------------------------
class UncertaintyOrigin(str, Enum):
    REPORTED = "reported"
    IMPUTED = "imputed"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class PredictionWeightRecord:
    rsid: str
    weight: float
    se: float | None
    uncertainty_origin: UncertaintyOrigin
    source_db: str


@dataclass(frozen=True)
class PredictionWeightSet:
    gene_id: str
    tissue: str
    records: tuple[PredictionWeightRecord, ...]
    has_covariance_matrix: bool = False

    def compute_mr_f_statistic(self) -> float:
        raise TypeError(
            "TW-1/TW-5 violation: PredictionWeightSet cannot produce an MR F-statistic; "
            "marginal eQTL statistics with empirical SEs are required."
        )


@dataclass(frozen=True)
class MarginalQTLStatistics:
    gene_id: str
    tissue: str
    rsids: tuple[str, ...]
    betas: tuple[float, ...]
    ses: tuple[float, ...]
    uncertainty_origin: UncertaintyOrigin = UncertaintyOrigin.REPORTED


@dataclass(frozen=True)
class InstrumentSet:
    gene_id: str
    tissue: str
    rsids: tuple[str, ...]
    betas: tuple[float, ...]
    ses: tuple[float, ...]
    status: str  # "ELIGIBLE" or "NO_ELIGIBLE_INSTRUMENT"


def load_prediction_db_weights(
    rows: Sequence[Mapping[str, Any]],
    *,
    gene_id: str,
    tissue: str,
    source_db: str = "MASHR_DB",
) -> PredictionWeightSet:
    """Load prediction-model weights without fabricating SE = abs(w)/4 (TW-1)."""
    recs: list[PredictionWeightRecord] = []
    for row in rows:
        w = float(row["weight"])
        raw_se = row.get("se")
        if raw_se is not None and math.isfinite(float(raw_se)) and float(raw_se) > 0.0:
            se_val: float | None = float(raw_se)
            origin = UncertaintyOrigin.REPORTED
        else:
            se_val = None
            origin = UncertaintyOrigin.UNAVAILABLE
        recs.append(
            PredictionWeightRecord(
                rsid=str(row["rsid"]),
                weight=w,
                se=se_val,
                uncertainty_origin=origin,
                source_db=source_db,
            )
        )
    return PredictionWeightSet(gene_id=gene_id, tissue=tissue, records=tuple(recs))


def select_eligible_instruments(
    qtl: MarginalQTLStatistics,
    *,
    min_f: float = 10.0,
) -> InstrumentSet:
    """Strict instrument selection returning NO_ELIGIBLE_INSTRUMENT instead of silent fallback (TW-6)."""
    if qtl.uncertainty_origin != UncertaintyOrigin.REPORTED:
        return InstrumentSet(qtl.gene_id, qtl.tissue, (), (), (), status="NO_ELIGIBLE_INSTRUMENT")
    rsids, bs, ss = [], [], []
    for r, b, s in zip(qtl.rsids, qtl.betas, qtl.ses):
        if math.isfinite(b) and math.isfinite(s) and s > 0.0 and ((b / s) ** 2) >= min_f:
            rsids.append(r)
            bs.append(b)
            ss.append(s)
    status = "ELIGIBLE" if rsids else "NO_ELIGIBLE_INSTRUMENT"
    return InstrumentSet(qtl.gene_id, qtl.tissue, tuple(rsids), tuple(bs), tuple(ss), status=status)


# ---------------------------------------------------------------------------
# TW-2: Palindromic allele harmonisation with explicit drop counts
# ---------------------------------------------------------------------------
_COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
_PALINDROMIC_PAIRS = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}


@dataclass(frozen=True)
class HarmonisationDropSummary:
    aligned_ids: tuple[str, ...]
    aligned_signs: tuple[float, ...]
    n_aligned: int
    n_palindromic_ambiguous: int
    n_allele_mismatch: int
    n_missing_freq_palindromic: int


def align_alleles_palindromic(
    records: Sequence[Mapping[str, Any]],
    *,
    maf_band: tuple[float, float] = (0.42, 0.58),
    freq_tol: float = 0.15,
) -> HarmonisationDropSummary:
    """Align exposure/outcome alleles with explicit drop counts for ledger reporting (TW-2)."""
    lo, hi = maf_band
    aligned_ids: list[str] = []
    aligned_signs: list[float] = []
    n_pal_amb = 0
    n_mismatch = 0
    n_miss_freq = 0

    for rec in records:
        rsid = str(rec["rsid"])
        ea1 = str(rec["ea1"]).upper()
        oa1 = str(rec["oa1"]).upper()
        ea2 = str(rec["ea2"]).upper()
        oa2 = str(rec["oa2"]).upper()
        eaf1 = rec.get("eaf1")
        eaf2 = rec.get("eaf2")

        is_pal = (ea1, oa1) in _PALINDROMIC_PAIRS
        if is_pal:
            if eaf1 is None or eaf2 is None or not (math.isfinite(float(eaf1)) and math.isfinite(float(eaf2))):
                n_miss_freq += 1
                n_pal_amb += 1
                continue
            f1, f2 = float(eaf1), float(eaf2)
            if (lo <= f1 <= hi) or (lo <= f2 <= hi):
                n_pal_amb += 1
                continue
            if (ea1 == ea2 and oa1 == oa2) and abs(f1 - f2) <= freq_tol:
                aligned_ids.append(rsid)
                aligned_signs.append(1.0)
            elif (ea1 == oa2 and oa1 == ea2) and abs(f1 - (1.0 - f2)) <= freq_tol:
                aligned_ids.append(rsid)
                aligned_signs.append(-1.0)
            else:
                n_pal_amb += 1
            continue

        if ea1 == ea2 and oa1 == oa2:
            aligned_ids.append(rsid)
            aligned_signs.append(1.0)
        elif ea1 == oa2 and oa1 == ea2:
            aligned_ids.append(rsid)
            aligned_signs.append(-1.0)
        elif _COMP.get(ea1) == ea2 and _COMP.get(oa1) == oa2:
            aligned_ids.append(rsid)
            aligned_signs.append(1.0)
        elif _COMP.get(ea1) == oa2 and _COMP.get(oa1) == ea2:
            aligned_ids.append(rsid)
            aligned_signs.append(-1.0)
        else:
            n_mismatch += 1

    return HarmonisationDropSummary(
        aligned_ids=tuple(aligned_ids),
        aligned_signs=tuple(aligned_signs),
        n_aligned=len(aligned_ids),
        n_palindromic_ambiguous=n_pal_amb,
        n_allele_mismatch=n_mismatch,
        n_missing_freq_palindromic=n_miss_freq,
    )


# ---------------------------------------------------------------------------
# TW-10: Sample Size Contract
# ---------------------------------------------------------------------------
class SampleSizeKind(str, Enum):
    N_TOTAL = "N_TOTAL"
    N_EFFECTIVE = "N_EFFECTIVE"
    N_CASES = "N_CASES"
    N_CONTROLS = "N_CONTROLS"
    N_VARIANT_SPECIFIC = "N_VARIANT_SPECIFIC"
    N_UNKNOWN = "N_UNKNOWN"


@dataclass(frozen=True)
class SampleSizeContract:
    value: int | None
    kind: SampleSizeKind
    derivation_note: str
    verified_case_control_split: bool = False


# ---------------------------------------------------------------------------
# TW-12: Joint Gene-SNP Design Identifiability Audit
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JointDesignIdentifiabilityReport:
    joint_design_rank: int
    n_columns: int
    effective_rank: float
    nullspace_dimension: int
    condition_number: float
    status: str  # "IDENTIFIABLE" or "ASSOCIATION_IDENTIFIED_ATTRIBUTION_UNIDENTIFIABLE"


def audit_joint_gene_snp_identifiability(
    design_matrix: np.ndarray,
    *,
    max_cond: float = 1e6,
) -> JointDesignIdentifiabilityReport:
    """Diagnose collinearity between predicted gene expression and constituent cis-SNPs (TW-12)."""
    X = np.asarray(design_matrix, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        return JointDesignIdentifiabilityReport(0, 0, 0.0, 0, math.inf, "ASSOCIATION_IDENTIFIED_ATTRIBUTION_UNIDENTIFIABLE")
    s = np.linalg.svd(X, compute_uv=False)
    tol = max(X.shape) * np.finfo(np.float64).eps * (float(s[0]) if s.size > 0 else 1.0)
    rank = int(np.sum(s > tol))
    null_dim = int(X.shape[1] - rank)
    cond = float(s[0] / s[-1]) if (s.size > 0 and s[-1] > tol) else math.inf
    # Shannon effective rank
    s_pos = s[s > tol]
    p = s_pos / np.sum(s_pos) if s_pos.size > 0 else np.array([1.0])
    eff_rank = float(math.exp(-float(np.sum(p * np.log(p)))))
    status = (
        "ASSOCIATION_IDENTIFIED_ATTRIBUTION_UNIDENTIFIABLE"
        if (null_dim > 0 or cond > max_cond)
        else "IDENTIFIABLE"
    )
    return JointDesignIdentifiabilityReport(
        joint_design_rank=rank,
        n_columns=int(X.shape[1]),
        effective_rank=eff_rank,
        nullspace_dimension=null_dim,
        condition_number=cond,
        status=status,
    )
