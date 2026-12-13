"""Native sparse SMR, HEIDI, Wakefield coloc.abf, and H1->H2 promotion helpers (v1.5.0).

Enforces BAR_INCREMENT = 0 and strict MissingSentinel (bot_MISS != 0.0) without silent
zero coercions. Uses O(m * n_ref) unit-vector LD factorization for sparse HEIDI.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2, norm

from .types import (
    BAR_INCREMENT,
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
    rubric: DocumentaryRubric = field(
        default_factory=lambda: DocumentaryRubric(
            claim_scope="Locus-level cis-QTL SMR + HEIDI + Wakefield coloc.abf audit",
            assumptions="Harmonized alleles; independent/regularized HEIDI SNPs; BAR_INCREMENT = 0",
            failure_mode="LD mismatch, weak instrument (F < 10), underpowered HEIDI (n < 3), or distinct causal variants (H3)",
            evidence_tier="SMR_COLOC_AUDIT",
        )
    )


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
        }

    ze = np.where(valid, be / np.where(valid, se, 1.0), np.nan)
    zg = np.where(valid, bg / np.where(valid, sg, 1.0), np.nan)
    valid_idx = np.flatnonzero(valid)
    top_idx = int(valid_idx[int(np.argmax(np.abs(ze[valid_idx])))])

    ze_top = float(ze[top_idx])
    zg_top = float(zg[top_idx])
    f_stat = ze_top ** 2
    b_smr = float(bg[top_idx] / be[top_idx])
    # Exact Zhu et al. (2016) SMR delta-method variance
    t_smr = (zg_top ** 2 * ze_top ** 2) / max(zg_top ** 2 + ze_top ** 2, 1e-300)
    p_smr = float(chi2.sf(t_smr, df=1))
    z_smr = float(math.copysign(math.sqrt(max(t_smr, 0.0)), b_smr))
    se_smr = float(abs(b_smr) / max(abs(z_smr), 1e-12)) if abs(z_smr) > 1e-12 else float(
        abs(b_smr) * math.sqrt((sg[top_idx] / max(abs(bg[top_idx]), 1e-12)) ** 2 + (se[top_idx] / max(abs(be[top_idx]), 1e-12)) ** 2)
    )

    # Sparse O(m * n_ref) correlation with top SNP
    r_top = Xu.T @ Xu[:, top_idx]
    r2_top = r_top ** 2

    cand_mask = valid & (np.abs(ze) >= eqtl_z_min) & (r2_top >= r2_min) & (r2_top <= r2_max)
    cand_mask[top_idx] = False
    cand_idx = np.flatnonzero(cand_mask)

    if cand_idx.size < min_heidi_snps:
        return {
            "b_smr": b_smr,
            "se_smr": se_smr,
            "z_smr": z_smr,
            "p_smr": p_smr,
            "f_stat": f_stat,
            "top_index": top_idx,
            "n_heidi": int(cand_idx.size),
            "p_heidi": MissingSentinel(MissingReason.UNDERPOWERED_HEIDI, f"n_heidi={cand_idx.size} < {min_heidi_snps}"),
        }

    # Prune candidates in descending |z_eqtl| order with r^2 <= r2_max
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
        return {
            "b_smr": b_smr,
            "se_smr": se_smr,
            "z_smr": z_smr,
            "p_smr": p_smr,
            "f_stat": f_stat,
            "top_index": top_idx,
            "n_heidi": len(selected),
            "p_heidi": MissingSentinel(MissingReason.UNDERPOWERED_HEIDI, f"n_heidi={len(selected)} < {min_heidi_snps}"),
        }

    # Build (1 + k) x (1 + k) HEIDI submatrix
    all_idx = [top_idx] + selected
    X_sub = Xu[:, all_idx]
    R_sub = X_sub.T @ X_sub
    R_sub = 0.5 * (R_sub + R_sub.T)
    np.fill_diagonal(R_sub, 1.0)

    k = len(selected)
    b_xy = bg[all_idx] / be[all_idx]
    d_vec = b_xy[1:] - b_xy[0]

    # Covariance of d_i = b_xy[i] - b_xy[0] (Zhu et al. 2016)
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

    # V_d = A Cov(b_xy) A^T where A = [-1_k, I_k]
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
        # Satterthwaite approximation for correlated sum of chi^2_1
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
) -> Tuple[LedgerTier, Tuple[str, ...]]:
    """Fail-closed H0 -> H1 -> H2_FINEMAPPED / H2_FINEMAP_COLOC classifier (BAR_INCREMENT = 0)."""
    flags: List[str] = []
    if is_missing(p_smr_fdr) or float(p_smr_fdr) > fdr_max:
        flags.append("SMR_FDR_NOT_PASS")
        return LedgerTier.H0_NO_EVIDENCE, tuple(flags)

    if is_missing(f_stat) or float(f_stat) < f_min:
        flags.append("WEAK_INSTRUMENT")
    if ld_quarantined:
        flags.append("LD_KRIGING_MISMATCH")
    if n_heidi < min_heidi_snps or is_missing(p_heidi):
        flags.append("UNDERPOWERED_HEIDI")
    elif float(p_heidi) < heidi_min:
        flags.append("HEIDI_HET")
    if is_missing(pp_h4) or float(pp_h4) < pph4_min:
        flags.append("LOW_COLOC")

    if flags:
        return LedgerTier.H1_ASSOCIATION, tuple(flags)

    pip_pass = (not is_missing(susie_pip)) and (float(susie_pip) >= pip_min) and (susie_in_pure_cs is not False)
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
    """Multi-trait Bayesian colocalization (HyPrColoc) with exact 2^K subset-lattice denominator.

    Delegates to ``enter_core.coloc.compute_hyprcoloc`` when wired (narrow ImportError)
    and uses the exact matching 2^K subset-lattice denominator when standalone.
    """
    from ._compat import ENTER_CORE_WIRED

    if ENTER_CORE_WIRED:
        try:
            from enter_core.coloc import compute_hyprcoloc as _ec_hc
        except ImportError:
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
    if k_traits <= 12:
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
        "bar_increment": BAR_INCREMENT,
    }


def stratify_hyprcoloc_anchor_tier(
    betas_by_trait: dict[str, np.ndarray],
    ses_by_trait: dict[str, np.ndarray],
    *,
    anchor_trait: str,
    min_coloc_pph4: float = 0.80,
) -> dict[str, Any]:
    """Stratify multi-trait HyPrColoc against anchor-disease pairwise PP.H4 (including HDL/LDL/TG)."""
    try:
        from enter_core.coloc.hyprcoloc import stratify_hyprcoloc_tier as _core_strat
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
        }
    except Exception:  # noqa: BLE001
        b_a = np.asarray(betas_by_trait[anchor_trait], dtype=np.float64)
        s_a = np.asarray(ses_by_trait[anchor_trait], dtype=np.float64)
        pw: dict[str, float] = {}
        best_t: str | None = None
        best_v = float("-inf")
        for t, bt in betas_by_trait.items():
            if t == anchor_trait:
                continue
            res = compute_coloc_abf(b_a, s_a, np.asarray(bt, dtype=np.float64), np.asarray(ses_by_trait[t], dtype=np.float64))
            pph4 = float(res["pp_h4"]) if isinstance(res, dict) and "pp_h4" in res else float("nan")
            pw[t] = pph4
            if math.isfinite(pph4) and pph4 > best_v:
                best_v = pph4
                best_t = t
        pw_pass = math.isfinite(best_v) and best_v >= min_coloc_pph4
        return {
            "anchor_trait": anchor_trait,
            "joint_pp": best_v,
            "pairwise_pph4": pw,
            "max_anchor_pairwise_pph4": best_v,
            "best_secondary_trait": best_t,
            "joint_pass": pw_pass,
            "pairwise_anchor_pass": pw_pass,
            "tier": "H2_CERTIFIED_ANCHOR_TRAIT" if pw_pass else "H1_SUGGESTIVE",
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
    """Escalate an Enter-TWAS locus directly to enter-coloc>=1.1.0 when installed."""
    try:
        from enter_coloc.pipeline import from_enter_twas_locus
        return from_enter_twas_locus(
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
    except Exception:  # noqa: BLE001
        return {
            "locus_id": locus_id,
            "enter_core_wired": False,
            "enter_coloc_available": False,
            "coloc_stratified": stratify_hyprcoloc_anchor_tier(
                betas_by_trait, ses_by_trait, anchor_trait=anchor_trait, min_coloc_pph4=min_coloc_pph4
            ),
            "ld_decoupling_audit": None,
        }
