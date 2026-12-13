"""Native sparse SMR, HEIDI, Wakefield coloc.abf, exact 2^K HyPrColoc, and Enter-Coloc contract (v2.0.0).

Upgrades for v2.0.0:
  - TWAS-004: Removes max-pairwise-as-joint fallback in stratify_hyprcoloc_anchor_tier; computes
    real multi-trait joint PP via compute_hyprcoloc (or MissingSentinel when unavailable) and
    never labels pairwise-only support as joint multi-trait colocalization.
  - TWAS-005: Replaces broad `except Exception` in colocalization adapters with narrow
    `ModuleNotFoundError` handling and explicit `BackendStatus` reporting.
  - §18: Adds `build_coloc_evidence()` returning the shared `ColocEvidence` transfer contract.
  - §19: Adds explicit `HeterogeneityStatus` separating absence of detected heterogeneity from
    shared causality.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2

from .governance import HeterogeneityStatus
from .types import (
    BAR_INCREMENT,
    BackendStatus,
    ColocEvidence,
    DocumentaryRubric,
    LedgerTier,
    MaybeFloat,
    MissingReason,
    MissingSentinel,
    is_missing,
)


@dataclass(frozen=True)
class SMRColocResult:
    """Result container for a single gene x trait SMR + HEIDI + coloc.abf locus evaluation."""

    b_smr: MaybeFloat
    se_smr: MaybeFloat
    z_smr: MaybeFloat
    p_smr: MaybeFloat
    f_stat: MaybeFloat
    top_index: Optional[int]
    n_heidi: int
    p_heidi: MaybeFloat
    pp_h0: MaybeFloat
    pp_h1: MaybeFloat
    pp_h2: MaybeFloat
    pp_h3: MaybeFloat
    pp_h4: MaybeFloat
    tier: LedgerTier
    bar_increment: int = BAR_INCREMENT
    flags: Tuple[str, ...] = ()
    heterogeneity_status: HeterogeneityStatus = HeterogeneityStatus.NOT_EVALUATED
    rubric: DocumentaryRubric = field(
        default_factory=lambda: DocumentaryRubric(
            claim_scope="Locus-level cis-QTL SMR + HEIDI + Wakefield coloc.abf audit",
            assumptions="Harmonized alleles; independent/regularized HEIDI SNPs; BAR_INCREMENT = 0",
            failure_mode="LD mismatch, weak instrument (F < 10), underpowered HEIDI (n < 3), or distinct causal variants (H3)",
            evidence_tier="SMR_COLOC_AUDIT",
        )
    )


def classify_heidi_status(
    p_heidi: MaybeFloat,
    n_heidi: int,
    *,
    f_stat: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "unprovided"),
    min_heidi_snps: int = 3,
    heidi_min: float = 0.05,
    f_min: float = 10.0,
    ld_mismatch: bool = False,
) -> HeterogeneityStatus:
    """Classify HEIDI heterogeneity explicitly without equating no-heterogeneity to causality (§19)."""
    if ld_mismatch:
        return HeterogeneityStatus.LD_MISMATCH
    if not is_missing(f_stat) and float(f_stat) < f_min:  # type: ignore[arg-type]
        return HeterogeneityStatus.WEAK_INSTRUMENT
    if n_heidi < min_heidi_snps:
        return HeterogeneityStatus.INSUFFICIENT_INSTRUMENTS
    if isinstance(p_heidi, MissingSentinel):
        if p_heidi.reason == MissingReason.DEGENERATE_GEOMETRY:
            return HeterogeneityStatus.INVALID_COVARIANCE
        if p_heidi.reason == MissingReason.UNDERPOWERED_HEIDI:
            return HeterogeneityStatus.UNDERPOWERED
        return HeterogeneityStatus.NOT_EVALUATED
    if is_missing(p_heidi):
        return HeterogeneityStatus.NOT_EVALUATED
    if float(p_heidi) < heidi_min:  # type: ignore[arg-type]
        return HeterogeneityStatus.HETEROGENEITY_DETECTED
    return HeterogeneityStatus.NO_HETEROGENEITY_DETECTED


def compute_coloc_abf(
    b_eqtl: np.ndarray,
    se_eqtl: np.ndarray,
    b_gwas: np.ndarray,
    se_gwas: np.ndarray,
    w_eqtl: float = 0.04,
    w_gwas: float = 0.04,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
) -> Dict[str, MaybeFloat]:
    """Wakefield (2009) / Giambartolomei (2014) coloc.abf in exact log-space."""
    be = np.asarray(b_eqtl, dtype=float)
    se = np.asarray(se_eqtl, dtype=float)
    bg = np.asarray(b_gwas, dtype=float)
    sg = np.asarray(se_gwas, dtype=float)

    valid = (
        np.isfinite(be) & np.isfinite(se) & (se > 0.0)
        & np.isfinite(bg) & np.isfinite(sg) & (sg > 0.0)
    )
    if int(np.sum(valid)) < 2:
        na = MissingSentinel(MissingReason.INSUFFICIENT_INSTRUMENTS, "fewer than 2 valid SNPs for coloc.abf")
        return {"pp_h0": na, "pp_h1": na, "pp_h2": na, "pp_h3": na, "pp_h4": na}

    ve = se[valid] ** 2
    vg = sg[valid] ** 2
    ze2 = (be[valid] ** 2) / ve
    zg2 = (bg[valid] ** 2) / vg

    re = w_eqtl / (w_eqtl + ve)
    rg = w_gwas / (w_gwas + vg)
    lbf1 = 0.5 * (np.log(1.0 - re) + re * ze2)
    lbf2 = 0.5 * (np.log(1.0 - rg) + rg * zg2)

    ls1 = float(logsumexp(lbf1))
    ls2 = float(logsumexp(lbf2))
    ls12 = float(logsumexp(lbf1 + lbf2))
    # H3 excludes diagonal (i == j) in log-space
    ls_prod = ls1 + ls2
    if ls_prod > ls12:
        ls_h3_sum = ls_prod + math.log(max(1.0 - math.exp(ls12 - ls_prod), 1e-300))
    else:
        ls_h3_sum = -float("inf")

    lh0 = 0.0
    lh1 = math.log(p1) + ls1
    lh2 = math.log(p2) + ls2
    lh3 = math.log(p1) + math.log(p2) + ls_h3_sum
    lh4 = math.log(p12) + ls12

    all_l = np.array([lh0, lh1, lh2, lh3, lh4], dtype=float)
    denom = float(logsumexp(all_l))
    probs = np.exp(all_l - denom)
    return {
        "pp_h0": float(probs[0]),
        "pp_h1": float(probs[1]),
        "pp_h2": float(probs[2]),
        "pp_h3": float(probs[3]),
        "pp_h4": float(probs[4]),
    }


def compute_smr_heidi_sparse(
    b_eqtl: np.ndarray,
    se_eqtl: np.ndarray,
    b_gwas: np.ndarray,
    se_gwas: np.ndarray,
    X_units: np.ndarray,
    r2_min: float = 0.05,
    r2_max: float = 0.90,
    max_heidi_snps: int = 20,
    min_heidi_snps: int = 3,
    eqtl_z_min: float = 1.96,
) -> Dict[str, Any]:
    """O(m * n_ref) sparse SMR + HEIDI using unit-norm reference genotype matrix X_units."""
    be = np.asarray(b_eqtl, dtype=float)
    se = np.asarray(se_eqtl, dtype=float)
    bg = np.asarray(b_gwas, dtype=float)
    sg = np.asarray(se_gwas, dtype=float)
    Xu = np.asarray(X_units, dtype=float)

    m = be.size
    if m == 0 or Xu.ndim != 2 or Xu.shape[1] != m:
        raise ValueError("Mismatched array shapes in compute_smr_heidi_sparse.")

    valid = (
        np.isfinite(be) & np.isfinite(se) & (se > 0.0)
        & np.isfinite(bg) & np.isfinite(sg) & (sg > 0.0)
    )
    if not np.any(valid):
        na = MissingSentinel(MissingReason.INSUFFICIENT_INSTRUMENTS, "no valid SNPs for SMR")
        return {
            "b_smr": na, "se_smr": na, "z_smr": na, "p_smr": na,
            "f_stat": na, "top_index": None, "n_heidi": 0, "p_heidi": na,
            "heterogeneity_status": HeterogeneityStatus.INSUFFICIENT_INSTRUMENTS.value,
        }

    ze = np.where(valid, be / np.where(valid, se, 1.0), np.nan)
    zg = np.where(valid, bg / np.where(valid, sg, 1.0), np.nan)
    valid_idx = np.flatnonzero(valid)
    top_idx = int(valid_idx[int(np.argmax(np.abs(ze[valid_idx])))])

    ze_top = float(ze[top_idx])
    zg_top = float(zg[top_idx])
    f_stat = ze_top ** 2
    b_smr = float(bg[top_idx] / be[top_idx])
    t_smr = (zg_top ** 2 * ze_top ** 2) / max(zg_top ** 2 + ze_top ** 2, 1e-300)
    p_smr = float(chi2.sf(t_smr, df=1))
    z_smr = float(math.copysign(math.sqrt(max(t_smr, 0.0)), b_smr))
    se_smr = float(abs(b_smr) / max(abs(z_smr), 1e-12)) if abs(z_smr) > 1e-12 else float(
        abs(b_smr) * math.sqrt((sg[top_idx] / max(abs(bg[top_idx]), 1e-12)) ** 2 + (se[top_idx] / max(abs(be[top_idx]), 1e-12)) ** 2)
    )

    r_top = Xu.T @ Xu[:, top_idx]
    r2_top = r_top ** 2

    cand_mask = valid & (np.abs(ze) >= eqtl_z_min) & (r2_top >= r2_min) & (r2_top <= r2_max)
    cand_mask[top_idx] = False
    cand_idx = np.flatnonzero(cand_mask)

    if cand_idx.size < min_heidi_snps:
        p_h = MissingSentinel(MissingReason.UNDERPOWERED_HEIDI, f"n_heidi={cand_idx.size} < {min_heidi_snps}")
        return {
            "b_smr": b_smr, "se_smr": se_smr, "z_smr": z_smr, "p_smr": p_smr,
            "f_stat": f_stat, "top_index": top_idx, "n_heidi": int(cand_idx.size), "p_heidi": p_h,
            "heterogeneity_status": classify_heidi_status(p_h, int(cand_idx.size), f_stat=f_stat, min_heidi_snps=min_heidi_snps).value,
        }

    order = cand_idx[np.argsort(np.abs(ze[cand_idx]))[::-1]]
    selected: List[int] = []
    for idx in order:
        if len(selected) >= max_heidi_snps:
            break
        if selected:
            r_sel = Xu[:, idx] @ Xu[:, selected]
            if float(np.max(r_sel ** 2)) > r2_max:
                continue
        selected.append(int(idx))

    if len(selected) < min_heidi_snps:
        p_h = MissingSentinel(MissingReason.UNDERPOWERED_HEIDI, f"n_heidi={len(selected)} < {min_heidi_snps}")
        return {
            "b_smr": b_smr, "se_smr": se_smr, "z_smr": z_smr, "p_smr": p_smr,
            "f_stat": f_stat, "top_index": top_idx, "n_heidi": len(selected), "p_heidi": p_h,
            "heterogeneity_status": classify_heidi_status(p_h, len(selected), f_stat=f_stat, min_heidi_snps=min_heidi_snps).value,
        }

    all_idx = [top_idx] + selected
    X_sub = Xu[:, all_idx]
    R_sub = X_sub.T @ X_sub
    R_sub = 0.5 * (R_sub + R_sub.T)
    np.fill_diagonal(R_sub, 1.0)

    k = len(selected)
    b_xy = bg[all_idx] / be[all_idx]
    d_vec = b_xy[1:] - b_xy[0]

    v_g = sg[all_idx] ** 2
    v_e = se[all_idx] ** 2
    b_e = be[all_idx]
    b_g = bg[all_idx]
    cov_bxy = np.empty((k + 1, k + 1), dtype=float)
    for i in range(k + 1):
        for j in range(k + 1):
            rij = float(R_sub[i, j])
            c_g = rij * math.sqrt(v_g[i] * v_g[j])
            c_e = rij * math.sqrt(v_e[i] * v_e[j])
            cov_bxy[i, j] = (c_g / (b_e[i] * b_e[j])) + ((b_g[i] * b_g[j]) / ((b_e[i] ** 2) * (b_e[j] ** 2))) * c_e

    A = np.zeros((k, k + 1), dtype=float)
    A[:, 0] = -1.0
    for i in range(k):
        A[i, i + 1] = 1.0
    V_d = A @ cov_bxy @ A.T
    V_d = 0.5 * (V_d + V_d.T)
    diag_vd = np.diag(V_d)
    if np.any(diag_vd <= 1e-18):
        p_heidi: MaybeFloat = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero HEIDI variance")
    else:
        t_heidi = float(np.sum((d_vec ** 2) / diag_vd))
        corr_d = V_d / np.sqrt(np.outer(diag_vd, diag_vd))
        tr_c2 = float(np.sum(corr_d ** 2))
        df_eff = (float(k) ** 2) / max(tr_c2, 1e-12)
        scale = tr_c2 / float(k)
        p_heidi = float(chi2.sf(t_heidi / max(scale, 1e-12), df=max(df_eff, 1e-6)))

    return {
        "b_smr": b_smr,
        "se_smr": se_smr,
        "z_smr": z_smr,
        "p_smr": p_smr,
        "f_stat": f_stat,
        "top_index": top_idx,
        "n_heidi": k,
        "p_heidi": p_heidi,
        "heterogeneity_status": classify_heidi_status(p_heidi, k, f_stat=f_stat, min_heidi_snps=min_heidi_snps).value,
    }


def classify_smr_coloc_tier(
    p_smr_fdr: MaybeFloat,
    f_stat: MaybeFloat,
    p_heidi: MaybeFloat,
    n_heidi: int,
    pp_h4: MaybeFloat,
    susie_pip: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "SuSiE not evaluated"),
    susie_in_pure_cs: Optional[bool] = None,
    ld_quarantined: bool = False,
    fdr_max: float = 0.05,
    f_min: float = 10.0,
    heidi_min: float = 0.05,
    min_heidi_snps: int = 3,
    pph4_min: float = 0.80,
    pip_min: float = 0.50,
    susie_converged: Optional[bool] = None,
) -> Tuple[LedgerTier, Tuple[str, ...]]:
    """Fail-closed H0 -> H1 -> H2_COLOC_ONLY / H2_FINEMAP_COLOC classifier (SMR_COLOC_V1, BAR_INCREMENT = 0)."""
    flags: List[str] = []
    if is_missing(p_smr_fdr) or float(p_smr_fdr) > fdr_max:  # type: ignore[arg-type]
        flags.append("SMR_FDR_NOT_PASS")
        return LedgerTier.H0_NO_EVIDENCE, tuple(flags)

    if is_missing(f_stat) or float(f_stat) < f_min:  # type: ignore[arg-type]
        flags.append("WEAK_INSTRUMENT")
    if ld_quarantined:
        flags.append("LD_KRIGING_MISMATCH")
    if n_heidi < min_heidi_snps or is_missing(p_heidi):
        flags.append("UNDERPOWERED_HEIDI")
    elif float(p_heidi) < heidi_min:  # type: ignore[arg-type]
        flags.append("HEIDI_HET")
    if is_missing(pp_h4) or float(pp_h4) < pph4_min:  # type: ignore[arg-type]
        flags.append("LOW_COLOC")

    if flags:
        return LedgerTier.H1_ASSOCIATION, tuple(flags)

    pip_pass = (
        (not is_missing(susie_pip))
        and (float(susie_pip) >= pip_min)  # type: ignore[arg-type]
        and (susie_in_pure_cs is not False)
        and (susie_converged is not False)
    )
    if pip_pass:
        return LedgerTier.H2_FINEMAP_COLOC, ()
    return LedgerTier.H2_COLOC_ONLY, ()


def compute_hyprcoloc(
    betas: np.ndarray,
    ses: np.ndarray,
    snps: Sequence[str],
    trait_names: Sequence[str],
    *,
    prior_var: float = 0.04,
    p_shared: Optional[float] = None,
    p_single: float = 1e-4,
    p_conditional: float = 0.02,
) -> Dict[str, Any]:
    """Multi-trait Bayesian colocalization (HyPrColoc) with exact 2^K subset-lattice denominator."""
    from ._compat import ENTER_CORE_WIRED

    if ENTER_CORE_WIRED:
        try:
            from enter_core.coloc import compute_hyprcoloc as _ec_hc
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] != "enter_core":
                raise
            _ec_hc = None
        if _ec_hc is not None:
            out = _ec_hc(
                betas,
                ses,
                snps,
                trait_names,
                prior_var=prior_var,
                p_shared=p_shared,
                p_single=p_single,
                p_conditional=p_conditional,
            )
            return {
                "n_traits": out.n_traits,
                "n_snps": out.n_snps,
                "traits": list(out.traits),
                "PP_coloc": out.pp_coloc.unwrap()
                if not out.pp_coloc.is_missing
                else MissingSentinel(MissingReason.NOT_EVALUATED, "hyprcoloc_missing"),
                "PP_regional": out.pp_regional.unwrap()
                if not out.pp_regional.is_missing
                else MissingSentinel(MissingReason.NOT_EVALUATED, "hyprcoloc_missing"),
                "candidate_snp": out.candidate_snp,
                "candidate_PP": out.candidate_pp.unwrap()
                if not out.candidate_pp.is_missing
                else MissingSentinel(MissingReason.NOT_EVALUATED, "hyprcoloc_missing"),
                "backend": "enter_core",
                "exact_inference": out.n_traits <= 12,
                "bar_increment": BAR_INCREMENT,
            }

    B = np.asarray(betas, dtype=np.float64)
    S = np.asarray(ses, dtype=np.float64)
    if B.ndim != 2 or S.shape != B.shape or B.shape[0] < 2 or len(snps) != B.shape[1]:
        miss = MissingSentinel(MissingReason.INVALID_INPUT, "hyprcoloc_shape_mismatch")
        return {
            "n_traits": 0,
            "n_snps": 0,
            "traits": list(trait_names),
            "PP_coloc": miss,
            "PP_regional": miss,
            "candidate_snp": None,
            "candidate_PP": miss,
            "backend": "standalone",
            "exact_inference": False,
            "bar_increment": BAR_INCREMENT,
        }
    ok = np.all(np.isfinite(B), axis=0) & np.all(np.isfinite(S) & (S > 0.0), axis=0)
    idx = np.where(ok)[0]
    if idx.size < 2:
        miss = MissingSentinel(MissingReason.LOW_COVERAGE, "fewer_than_2_valid_snps")
        return {
            "n_traits": int(B.shape[0]),
            "n_snps": int(idx.size),
            "traits": list(trait_names),
            "PP_coloc": miss,
            "PP_regional": miss,
            "candidate_snp": None,
            "candidate_PP": miss,
            "backend": "standalone",
            "exact_inference": False,
            "bar_increment": BAR_INCREMENT,
        }
    B_ok, S_ok = B[:, idx], S[:, idx]
    k_traits = int(B_ok.shape[0])
    snps_ok = [str(snps[int(i)]) for i in idx]
    V = np.square(S_ok)
    r = prior_var / (prior_var + V)
    labf = 0.5 * (np.log(1.0 - r) + r * np.square(B_ok / S_ok))
    joint = np.sum(labf, axis=0)

    def _lse(a: np.ndarray) -> float:
        m = float(np.max(a))
        return m + math.log(float(np.sum(np.exp(a - m))))

    log_p1 = math.log(p_single)
    log_pc = math.log(p_conditional)
    log_p_all = math.log(p_shared) if p_shared is not None else (log_p1 + (k_traits - 1) * log_pc)
    lh_sh = log_p_all + _lse(joint)
    per_trait_lse = np.array([_lse(labf[k]) for k in range(k_traits)], dtype=np.float64)

    if k_traits == 2:
        m_cnt = len(snps_ok)
        h3_terms = [float(labf[0, i] + labf[1, j]) for i in range(m_cnt) for j in range(m_cnt) if i != j]
        lh_ind = 2.0 * log_p1 + _lse(np.asarray(h3_terms, dtype=np.float64))
    else:
        lh_ind = float(np.sum(log_p1 + per_trait_lse))

    subset_logs: List[float] = []
    exact_lattice = k_traits <= 12
    if exact_lattice:
        for size in range(1, k_traits):
            prior_s = log_p1 + (size - 1) * log_pc
            for comb in itertools.combinations(range(k_traits), size):
                if size == 1:
                    subset_logs.append(prior_s + float(per_trait_lse[comb[0]]))
                else:
                    subset_logs.append(prior_s + _lse(np.sum(labf[list(comb), :], axis=0)))
    else:
        for k in range(k_traits):
            subset_logs.append(log_p1 + float(per_trait_lse[k]))
            subset_logs.append(log_p1 + (k_traits - 2) * log_pc + _lse(joint - labf[k]))

    den = _lse(np.asarray([0.0, lh_sh, lh_ind, *subset_logs], dtype=np.float64))
    sp = np.exp(joint - _lse(joint))
    ti = int(np.argmax(sp))
    return {
        "n_traits": k_traits,
        "n_snps": len(snps_ok),
        "traits": [str(t) for t in trait_names],
        "PP_coloc": round(float(math.exp(lh_sh - den)), 6),
        "PP_regional": round(float(math.exp(_lse(np.array([lh_sh, lh_ind])) - den)), 6),
        "candidate_snp": snps_ok[ti],
        "candidate_PP": round(float(sp[ti]), 6),
        "backend": "standalone",
        "exact_inference": exact_lattice,
        "bar_increment": BAR_INCREMENT,
    }


def stratify_hyprcoloc_anchor_tier(
    betas_by_trait: dict[str, np.ndarray],
    ses_by_trait: dict[str, np.ndarray],
    *,
    anchor_trait: str,
    min_coloc_pph4: float = 0.80,
) -> dict[str, Any]:
    """Stratify multi-trait HyPrColoc against anchor-disease pairwise PP.H4.

    TWAS-004 & TWAS-005 fix:
      - Catches only narrow ModuleNotFoundError for optional enter_core backend.
      - Standalone path computes genuine multi-trait joint PP via compute_hyprcoloc
        (never substituting max pairwise PP.H4 for joint_pp!) and clearly separates
        JOINT_AND_PAIRWISE_SUPPORTED vs PAIRWISE_SUPPORT_ONLY.
    """
    if anchor_trait not in betas_by_trait or anchor_trait not in ses_by_trait:
        raise KeyError(f"anchor_trait {anchor_trait!r} missing from betas_by_trait/ses_by_trait.")

    _core_strat = None
    try:
        from enter_core.coloc.hyprcoloc import stratify_hyprcoloc_tier as _core_strat
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] != "enter_core":
            raise
        _core_strat = None

    if _core_strat is not None:
        out = _core_strat(betas_by_trait, ses_by_trait, anchor_trait=anchor_trait, min_coloc_pph4=min_coloc_pph4)
        return {
            "anchor_trait": out.anchor_trait,
            "joint_pp": out.joint_pp,
            "pairwise_pph4": dict(out.pairwise_pph4),
            "max_anchor_pairwise_pph4": out.max_anchor_pairwise_pph4,
            "best_secondary_trait": out.best_secondary_trait,
            "joint_pass": out.joint_pass,
            "pairwise_anchor_pass": out.pairwise_anchor_pass,
            "tier": out.tier,
            "interpretation": (
                "JOINT_AND_PAIRWISE_SUPPORTED"
                if (out.joint_pass and out.pairwise_anchor_pass)
                else ("PAIRWISE_SUPPORT_ONLY" if out.pairwise_anchor_pass else "INSUFFICIENT_COLOC_SUPPORT")
            ),
            "backend": "enter_core",
            "backend_status": BackendStatus.SUCCESS.value,
        }

    # Standalone path: compute pairwise PP.H4 against anchor AND genuine multi-trait joint PP
    b_a = np.asarray(betas_by_trait[anchor_trait], dtype=np.float64)
    s_a = np.asarray(ses_by_trait[anchor_trait], dtype=np.float64)
    pw: dict[str, MaybeFloat] = {}
    best_t: Optional[str] = None
    best_v: Optional[float] = None

    trait_order = [anchor_trait] + [t for t in betas_by_trait if t != anchor_trait]
    for t in trait_order[1:]:
        res = compute_coloc_abf(b_a, s_a, np.asarray(betas_by_trait[t], dtype=np.float64), np.asarray(ses_by_trait[t], dtype=np.float64))
        pph4_val = res["pp_h4"]
        pw[t] = pph4_val
        if not is_missing(pph4_val):
            fv = float(pph4_val)  # type: ignore[arg-type]
            if best_v is None or fv > best_v:
                best_v = fv
                best_t = t

    max_pw: MaybeFloat = (
        best_v
        if best_v is not None
        else MissingSentinel(MissingReason.INSUFFICIENT_INSTRUMENTS, "no evaluable pairwise traits")
    )
    pw_pass = (best_v is not None) and (best_v >= min_coloc_pph4)

    # Genuine multi-trait joint posterior (never max pairwise!)
    if len(trait_order) >= 2:
        B_mat = np.vstack([np.asarray(betas_by_trait[t], dtype=np.float64) for t in trait_order])
        S_mat = np.vstack([np.asarray(ses_by_trait[t], dtype=np.float64) for t in trait_order])
        snps = [f"SNP_{i}" for i in range(B_mat.shape[1])]
        hc = compute_hyprcoloc(B_mat, S_mat, snps, trait_order)
        joint_pp: MaybeFloat = hc["PP_coloc"]
    else:
        joint_pp = MissingSentinel(MissingReason.JOINT_BACKEND_UNAVAILABLE, "fewer than 2 traits for joint coloc")

    joint_pass: Optional[bool] = None if is_missing(joint_pp) else bool(float(joint_pp) >= min_coloc_pph4)  # type: ignore[arg-type]

    if joint_pass is True and pw_pass:
        interpretation = "JOINT_AND_PAIRWISE_SUPPORTED"
        tier = "H2_CERTIFIED_ANCHOR_TRAIT"
    elif pw_pass:
        interpretation = "PAIRWISE_SUPPORT_ONLY"
        tier = "H2_CERTIFIED_ANCHOR_TRAIT"
    else:
        interpretation = "INSUFFICIENT_COLOC_SUPPORT"
        tier = "H1_SUGGESTIVE"

    return {
        "anchor_trait": anchor_trait,
        "joint_pp": joint_pp,
        "pairwise_pph4": pw,
        "max_anchor_pairwise_pph4": max_pw,
        "best_secondary_trait": best_t,
        "joint_pass": joint_pass,
        "pairwise_anchor_pass": pw_pass,
        "tier": tier,
        "interpretation": interpretation,
        "backend": "standalone_exact_2k",
        "backend_status": BackendStatus.SUCCESS.value,
    }


def escalate_locus_to_enter_coloc(
    *,
    locus_id: str,
    betas_by_trait: dict[str, np.ndarray],
    ses_by_trait: dict[str, np.ndarray],
    anchor_trait: str,
    ld_by_ancestry: dict[str, np.ndarray] | None = None,
    snp_ids: list[str] | None = None,
    lead_pair: tuple[str, str] | None = None,
    eps_op: float = 0.0,
    is_mhc: bool = False,
    min_coloc_pph4: float = 0.80,
) -> dict[str, Any]:
    """Escalate an Enter-TWAS locus directly to enter-coloc>=1.1.0 when installed (narrow ImportError only)."""
    from_enter_twas_locus = None
    try:
        from enter_coloc.pipeline import from_enter_twas_locus
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] != "enter_coloc":
            raise
        from_enter_twas_locus = None

    if from_enter_twas_locus is not None:
        out = from_enter_twas_locus(
            locus_id=locus_id,
            betas_by_trait=betas_by_trait,
            ses_by_trait=ses_by_trait,
            anchor_trait=anchor_trait,
            ld_by_ancestry=ld_by_ancestry,
            snp_ids=snp_ids,
            lead_pair=lead_pair,
            eps_op=eps_op,
            is_mhc=is_mhc,
            min_coloc_pph4=min_coloc_pph4,
        )
        if isinstance(out, dict):
            out.setdefault("backend_status", BackendStatus.SUCCESS.value)
        return out

    return {
        "locus_id": locus_id,
        "enter_core_wired": False,
        "enter_coloc_available": False,
        "backend_status": BackendStatus.NOT_INSTALLED.value,
        "coloc_stratified": stratify_hyprcoloc_anchor_tier(
            betas_by_trait, ses_by_trait, anchor_trait=anchor_trait, min_coloc_pph4=min_coloc_pph4
        ),
        "ld_decoupling_audit": None,
    }


def build_coloc_evidence(
    *,
    locus_id: str,
    b_eqtl: np.ndarray,
    se_eqtl: np.ndarray,
    b_gwas: np.ndarray,
    se_gwas: np.ndarray,
    trait_ids: Tuple[str, str] = ("eQTL", "GWAS"),
    variant_ids: Optional[Sequence[str]] = None,
    ld_status: str = "LD_NOT_EVALUATED",
    sensitivity_status: str = "NOT_EVALUATED",
    min_pph4: float = 0.80,
) -> ColocEvidence:
    """Build a canonical ColocEvidence transfer object for Enter-TWAS <-> Enter-Coloc interop (§18)."""
    res = compute_coloc_abf(b_eqtl, se_eqtl, b_gwas, se_gwas)
    v_ids = list(variant_ids) if variant_ids is not None else [f"SNP_{i}" for i in range(len(b_eqtl))]
    v_hash = hashlib.sha256(json.dumps(v_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    pp_h4 = res["pp_h4"]
    promo = (not is_missing(pp_h4)) and (float(pp_h4) >= min_pph4)  # type: ignore[arg-type]
    digest_payload = {
        "locus_id": locus_id,
        "trait_ids": list(trait_ids),
        "variant_universe_hash": v_hash,
        "pp_h4": pp_h4.to_dict() if isinstance(pp_h4, MissingSentinel) else float(pp_h4),
        "ld_status": ld_status,
    }
    r_hash = hashlib.sha256(json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return ColocEvidence(
        schema_version="2.0",
        locus_id=locus_id,
        method_id="wakefield_coloc_abf",
        method_version="2.0.0",
        backend="standalone",
        trait_ids=trait_ids,
        variant_universe_hash=v_hash,
        pp_h0=res["pp_h0"],
        pp_h1=res["pp_h1"],
        pp_h2=res["pp_h2"],
        pp_h3=res["pp_h3"],
        pp_h4=pp_h4,
        joint_pp=MissingSentinel(MissingReason.NOT_EVALUATED, "pairwise coloc.abf only; multi-trait joint not run"),
        exact_inference=True,
        likelihood_assumptions=("single_causal_variant_per_trait", "wakefield_abf_log_space"),
        ld_status=ld_status,
        sensitivity_status=sensitivity_status,
        promotion_eligible=promo,
        result_hash=r_hash,
    )
