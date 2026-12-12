"""Stage 2: Operator-Norm LD Audit, Calibrated ACAT, and Frame-Perturbed Stouffer (v1.1.0).

Upgrades for v1.1.0:
  - S1: Fixes cauchy_acat p=1.0 blow-up by capping p at p_max=0.999 (so a single z=0 SNP
        never masks a 1e-10 signal).
  - D4 & §3: twas_ld_sensitivity returns MissingSentinel(NOT_EVALUATED) when no comparator
             LD panel is provided (never a weight-independent constant proxy or fake n_ref=500).
  - D5: Calibrates estimate_kriging_mismatch against the true chi^2_1 median (0.4549364)
        and never coerces MissingSentinel to 0.0.
  - §4.2: Aligns epsilon_op with Theorem A.1 (||Delta R||_2 / lambda_min(R_ref) when PD),
          adds direct per-SNP sign-flipped row correlation allele-swap detection.
  - S8: Ports cgr_enter v2 frame_perturbed_stouffer (Weyl perturbation bound
        sqrt(1 + eps) - 1; unsigned MissingSentinel z_meta on ACAT fallback).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from .types import DocumentaryRubric, MaybeFloat, MissingReason, MissingSentinel, is_missing

_CHI2_1_MEDIAN: float = 0.4549364231195728


def cauchy_acat(
    pvalues: Sequence[Any],
    weights: Optional[Sequence[float]] = None,
    p_max: float = 0.999,
) -> MaybeFloat:
    """Liu & Xie (2020) Aggregated Cauchy Association Test (ACAT) via enter_core (when wired)
    or exact log-space standalone fallback with S1 upper-cap guard."""
    from ._compat import compute_acat_pvalue

    p_list: List[float] = []
    w_list: List[float] = []
    for i, pv in enumerate(pvalues):
        if is_missing(pv):
            continue
        p_val = float(pv)
        if not np.isfinite(p_val) or p_val < 0.0:
            continue
        p_list.append(min(max(p_val, 1e-300), p_max))
        w_list.append(1.0 if weights is None else float(weights[i]))

    if not p_list:
        return MissingSentinel(MissingReason.NOT_EVALUATED, "no valid p-values for ACAT")

    w_arr = np.asarray(w_list, dtype=float)
    if float(np.sum(w_arr)) <= 0.0 or np.any(w_arr < 0.0):
        return MissingSentinel(MissingReason.INVALID_INPUT, "non-positive ACAT weights")

    return compute_acat_pvalue(p_list, w_arr, p_max=p_max)

def twas_ld_sensitivity(
    w: np.ndarray,
    R_ref: np.ndarray,
    R_alt: Optional[np.ndarray] = None,
    n_ref: Optional[int] = None,
) -> Dict[str, Any]:
    """Gene-specific TWAS LD variance sensitivity eps_g = |w^T (R_alt - R_ref) w| / (w^T R_ref w).

    D4 / §3 fix: When R_alt (comparator LD panel) is not supplied, returns
    MissingSentinel(NOT_EVALUATED) instead of a weight-independent constant proxy.
    """
    w_arr = np.asarray(w, dtype=float)
    R0 = 0.5 * (np.asarray(R_ref, dtype=float) + np.asarray(R_ref, dtype=float).T)
    denom = float(w_arr @ R0 @ w_arr)
    if denom <= 1e-12:
        return {
            "eps_g": MissingSentinel(MissingReason.INVALID_INPUT, "non-positive w^T R_ref w"),
            "z_rel_bias": MissingSentinel(MissingReason.INVALID_INPUT, "non-positive w^T R_ref w"),
            "mode": "INVALID_WEIGHT_VARIANCE",
        }

    if R_alt is None:
        if n_ref is None or int(n_ref) <= 0:
            return {
                "eps_g": MissingSentinel(MissingReason.UNDERPOWERED_REFERENCE, "no comparator LD and missing n_ref"),
                "z_rel_bias": MissingSentinel(MissingReason.NOT_EVALUATED, "no comparator LD"),
                "mode": "NO_COMPARATOR_LD",
            }
        return {
            "eps_g": MissingSentinel(MissingReason.NOT_EVALUATED, "no comparator LD panel supplied"),
            "z_rel_bias": MissingSentinel(MissingReason.NOT_EVALUATED, "no comparator LD panel supplied"),
            "mode": "NO_COMPARATOR_LD",
        }

    R1 = 0.5 * (np.asarray(R_alt, dtype=float) + np.asarray(R_alt, dtype=float).T)
    delta_var = abs(float(w_arr @ (R1 - R0) @ w_arr))
    eps_g = float(delta_var / denom)
    var_alt = max(float(w_arr @ R1 @ w_arr), 1e-12)
    z_rel_bias = float(abs(np.sqrt(var_alt / denom) - 1.0))
    return {
        "eps_g": eps_g,
        "z_rel_bias": z_rel_bias,
        "mode": "EMPIRICAL_COMPARATOR",
    }


def detect_allele_swapped_snps(
    R_ref: np.ndarray,
    R_alt: np.ndarray,
    neg_corr_thresh: float = 0.80,
) -> List[int]:
    """Direct per-SNP allele-swap detector via row correlation cor(R_ref[j,:], -R_alt[j,:])."""
    p = R_ref.shape[0]
    swapped: List[int] = []
    for j in range(p):
        mask = np.ones(p, dtype=bool)
        mask[j] = False
        r1 = R_ref[j, mask]
        r2 = R_alt[j, mask]
        if np.std(r1) < 1e-8 or np.std(r2) < 1e-8:
            continue
        corr = float(np.corrcoef(r1, r2)[0, 1])
        if corr <= -neg_corr_thresh:
            swapped.append(j)
    return swapped


@dataclass
class LDAuditResult:
    ld_shrunk: np.ndarray
    shrinkage_rho: float
    epsilon_op: MaybeFloat
    epsilon_op_lmin: MaybeFloat
    audit_mode: str
    drift_ratio_hs_op: MaybeFloat
    mismatch_type: str
    swapped_snp_indices: List[int]
    kriging_mismatch: MaybeFloat
    spectral_edge_flag: bool
    condition_number_pre_shrink: float
    condition_number_post_shrink: float
    use_variance_inflation: bool
    eigvals_ref: np.ndarray
    kriging_outlier_indices: List[int] = field(default_factory=list)
    rubric: DocumentaryRubric = field(
        default_factory=lambda: DocumentaryRubric(
            claim_scope="Reference LD perturbation & shrinkage audit (Stage 2)",
            assumptions="Symmetric correlation matrix; Theorem A.1 bound requires lambda_min(R) > 0",
            failure_mode="Localized allele swaps or diffuse cross-ancestry LD drift",
            evidence_tier="STAGE_2_LD_AUDIT",
        )
    )


class FramePerturbLDMonitor:
    """Operator-norm LD mismatch monitor, calibrated kriging check, and Weyl-bounded Stouffer."""

    def __init__(self, max_shrinkage_rho: float = 0.25, eps_threshold: float = 0.25) -> None:
        self.max_shrinkage_rho = float(max_shrinkage_rho)
        self.eps_threshold = float(eps_threshold)

    @staticmethod
    def estimate_kriging_mismatch(
        z_gwas: np.ndarray,
        R_ref: np.ndarray,
        eigvals: Optional[np.ndarray] = None,
        eigvecs: Optional[np.ndarray] = None,
        n_ref: Optional[int] = None,
        eig_floor: float = 0.05,
    ) -> MaybeFloat:
        """Calibrated null-tail kriging mismatch ratio against true chi^2_1 median (0.4549364).

        v1.5.0 upgrade: applies an n_ref-aware Marchenko-Pastur eigenvalue floor (default >= 0.05)
        so finite-sample near-zero eigenvalues (1e-3) do not amplify 1000G LD noise by 100x-1000x.
        """
        z = np.asarray(z_gwas, dtype=float)
        R = 0.5 * (np.asarray(R_ref, dtype=float) + np.asarray(R_ref, dtype=float).T)
        p = len(z)
        if p < 3 or not np.all(np.isfinite(z)):
            return MissingSentinel(MissingReason.NOT_EVALUATED, f"p={p} < 3 or non-finite z")

        if eigvals is None or eigvecs is None:
            eigvals, eigvecs = np.linalg.eigh(R)

        # n_ref-aware Marchenko-Pastur floor when n_ref is provided
        floor_val = float(eig_floor)
        if n_ref is not None and int(n_ref) > 0:
            gamma = float(p) / float(n_ref)
            mp_edge = (1.0 - float(np.sqrt(min(gamma, 0.99)))) ** 2 if gamma < 1.0 else float(eig_floor)
            floor_val = max(float(eig_floor), min(0.25, mp_edge))

        pos = eigvals > floor_val
        if int(np.sum(pos)) < 3:
            pos = eigvals > 1e-3
        if int(np.sum(pos)) < 3:
            return MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "fewer than 3 positive LD eigenvalues")

        ev_pos = eigvals[pos]
        U_pos = eigvecs[:, pos]
        k_tail = max(2, int(np.ceil(0.30 * len(ev_pos))))
        proj = (U_pos[:, :k_tail].T @ z) ** 2 / ev_pos[:k_tail]
        med_q = float(np.median(proj))
        return float(max(med_q / _CHI2_1_MEDIAN - 1.0, 0.0))

    @staticmethod
    def detect_kriging_outlier_snps(
        z_gwas: np.ndarray,
        R_ref: np.ndarray,
        reg_lambda: float = 0.10,
        z_thresh: float = 4.0,
        eigvals: Optional[np.ndarray] = None,
        eigvecs: Optional[np.ndarray] = None,
    ) -> List[int]:
        """Leave-one-out conditional kriging (DENTIST / susieR::kriging_rss style) SNP outlier detector.

        Uses regularized precision Omega = ((1 - reg_lambda) * R_ref + reg_lambda * I)^{-1}.
        Conditional mean: z_hat_j = -sum_{k != j} Omega_{jk} z_k / Omega_{jj}, var_j = 1 / Omega_{jj}.
        Catches localized 1-SNP allele flips missed by median-tail kriging.
        """
        z = np.asarray(z_gwas, dtype=float)
        R = 0.5 * (np.asarray(R_ref, dtype=float) + np.asarray(R_ref, dtype=float).T)
        p = len(z)
        if p < 3 or not np.all(np.isfinite(z)):
            return []
        lam = float(np.clip(reg_lambda, 1e-3, 0.50))
        if eigvals is None or eigvecs is None:
            eigvals, eigvecs = np.linalg.eigh(R)
        ev_reg = np.maximum((1.0 - lam) * eigvals + lam, 1e-4)
        # Omega = U diag(1 / ev_reg) U^T
        inv_ev = 1.0 / ev_reg
        omega_z = eigvecs @ (inv_ev * (eigvecs.T @ z))
        omega_diag = np.sum((eigvecs ** 2) * inv_ev[None, :], axis=1)
        omega_diag = np.maximum(omega_diag, 1e-8)
        # Note: (Omega @ z)_j = Omega_jj * z_j + sum_{k!=j} Omega_jk z_k = Omega_jj * (z_j - z_hat_j)
        # Therefore conditional z-residual t_j = (z_j - z_hat_j) / sqrt(1 / Omega_jj) = (Omega @ z)_j / sqrt(Omega_jj)
        t_cond = omega_z / np.sqrt(omega_diag)
        outliers = [int(j) for j in range(p) if abs(float(t_cond[j])) > float(z_thresh)]
        return outliers

    def audit_and_shrink_ld(
        self,
        R_ref: np.ndarray,
        R_alt: Optional[np.ndarray] = None,
        z_gwas: Optional[np.ndarray] = None,
        n_ref: Optional[int] = None,
        eigvals_ref: Optional[np.ndarray] = None,
        eigvecs_ref: Optional[np.ndarray] = None,
    ) -> LDAuditResult:
        """Audit reference LD mismatch and apply bounded Ledoit-Wolf shrinkage (rho <= max_shrinkage_rho)."""
        R0 = 0.5 * (np.asarray(R_ref, dtype=float) + np.asarray(R_ref, dtype=float).T)
        p = R0.shape[0]
        if eigvals_ref is None or eigvecs_ref is None:
            eigvals_ref, eigvecs_ref = np.linalg.eigh(R0)

        lmin = float(eigvals_ref[0])
        lmax = float(eigvals_ref[-1])
        cond_pre = float(lmax / max(lmin, 1e-8))
        spectral_edge_flag = bool(lmin < 1e-4 or cond_pre > 1e4)

        krig: MaybeFloat = (
            self.estimate_kriging_mismatch(
                z_gwas, R0, eigvals=eigvals_ref, eigvecs=eigvecs_ref, n_ref=n_ref
            )
            if z_gwas is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "no z_gwas provided")
        )
        krig_outliers: List[int] = (
            self.detect_kriging_outlier_snps(z_gwas, R0, eigvals=eigvals_ref, eigvecs=eigvecs_ref)
            if z_gwas is not None
            else []
        )

        swapped: List[int] = []
        drift_ratio: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no comparator LD")
        eps_op_lmin: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no comparator LD")
        eps_op: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no comparator LD")

        if R_alt is not None:
            R1 = 0.5 * (np.asarray(R_alt, dtype=float) + np.asarray(R_alt, dtype=float).T)
            D = R1 - R0
            d_op = float(np.linalg.norm(D, ord=2))
            d_frob = float(np.linalg.norm(D, ord="fro"))
            eps_op = float(d_op / max(lmax, 1.0))
            if lmin > 1e-6:
                eps_op_lmin = float(d_op / lmin)
            else:
                eps_op_lmin = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "rank-deficient R_ref (lambda_min <= 1e-6)")

            swapped = detect_allele_swapped_snps(R0, R1)
            if d_op > 1e-10:
                drift_ratio = float(d_frob / d_op)
                if swapped or (drift_ratio < np.sqrt(max(p, 2)) * 0.45):
                    mismatch_type = "LOCALIZED_ALLELE_SWAP"
                else:
                    mismatch_type = "DIFFUSE_ANCESTRY_DRIFT"
            else:
                drift_ratio = 0.0
                mismatch_type = "MATCHED"
            audit_mode = "EMPIRICAL_COMPARATOR"
            rho = float(min(self.max_shrinkage_rho, 0.5 * eps_op)) if eps_op > 0.05 else 0.0
            use_vi = bool(eps_op > self.eps_threshold or len(swapped) > 0)
        else:
            audit_mode = "Z_KRIGING_ONLY"
            if not is_missing(krig):
                k_val = float(krig)
                rho = float(min(self.max_shrinkage_rho, max(0.0, (k_val - 0.5) * 0.10)))
                if krig_outliers:
                    rho = max(rho, min(self.max_shrinkage_rho, 0.10))
                use_vi = bool(k_val > 1.5 or len(krig_outliers) > 0)
                if k_val > 1.5:
                    mismatch_type = "KRIGING_INFLATED"
                elif krig_outliers:
                    mismatch_type = "LOCALIZED_KRIGING_OUTLIER"
                else:
                    mismatch_type = "UNCHECKED_NO_COMPARATOR"
            else:
                rho = 0.0
                use_vi = False
                mismatch_type = "UNCHECKED_NO_COMPARATOR"

        R_sh = (1.0 - rho) * R0 + rho * np.eye(p)
        R_sh = 0.5 * (R_sh + R_sh.T)
        np.fill_diagonal(R_sh, 1.0)
        lmin_post = (1.0 - rho) * lmin + rho
        lmax_post = (1.0 - rho) * lmax + rho
        cond_post = float(lmax_post / max(lmin_post, 1e-8))

        return LDAuditResult(
            ld_shrunk=R_sh,
            shrinkage_rho=rho,
            epsilon_op=eps_op,
            epsilon_op_lmin=eps_op_lmin,
            audit_mode=audit_mode,
            drift_ratio_hs_op=drift_ratio,
            mismatch_type=mismatch_type,
            swapped_snp_indices=swapped,
            kriging_mismatch=krig,
            spectral_edge_flag=spectral_edge_flag,
            condition_number_pre_shrink=cond_pre,
            condition_number_post_shrink=cond_post,
            use_variance_inflation=use_vi,
            eigvals_ref=eigvals_ref,
            kriging_outlier_indices=krig_outliers,
        )

    @staticmethod
    def frame_perturbed_stouffer(
        z_tissues: np.ndarray,
        corr_matrix: np.ndarray,
        weights: Optional[np.ndarray] = None,
        delta_sigma_op: float = 0.0,
        cond_thresh: float = 50.0,
    ) -> Dict[str, Any]:
        """Correlated Stouffer meta-analysis with Weyl spectral perturbation bound (S8, cgr_enter v2).

        When cond(corr_matrix) > cond_thresh, falls back to unsigned ACAT with
        z_meta = MissingSentinel(NOT_EVALUATED) — NEVER fabricates a signed z_meta from ACAT.
        """
        z = np.asarray(z_tissues, dtype=float)
        S = 0.5 * (np.asarray(corr_matrix, dtype=float) + np.asarray(corr_matrix, dtype=float).T)
        k = len(z)
        w = np.ones(k, dtype=float) if weights is None else np.asarray(weights, dtype=float)

        eigs = np.linalg.eigvalsh(S)
        lmin = float(eigs[0])
        lmax = float(eigs[-1])
        cond = float(lmax / max(lmin, 1e-12))

        if lmin <= 1e-6 or cond > cond_thresh:
            p_vec = 2.0 * norm.sf(np.abs(z))
            p_acat = cauchy_acat(p_vec, weights=np.abs(w))
            return {
                "z_meta": MissingSentinel(MissingReason.NOT_EVALUATED, "unsigned ACAT fallback (ill-conditioned Sigma)"),
                "p_meta": p_acat,
                "method": "ACAT_FALLBACK_UNSIGNED",
                "cond": cond,
            }

        # Weyl perturbation inflation: var_upper = w^T S w + delta_sigma_op * ||w||_2^2
        base_var = float(w @ S @ w)
        eps_rel = (float(delta_sigma_op) * float(w @ w)) / max(base_var, 1e-12)
        weyl_factor = float(np.sqrt(1.0 + max(eps_rel, 0.0)))
        denom = float(np.sqrt(max(base_var, 1e-12))) * weyl_factor
        z_meta = float(np.dot(w, z) / denom)
        p_meta = float(2.0 * norm.sf(abs(z_meta)))
        return {
            "z_meta": z_meta,
            "p_meta": p_meta,
            "method": "FRAME_PERTURB_WEYL_STOUFFER",
            "cond": cond,
            "weyl_inflation": weyl_factor - 1.0,
        }

    # Backward-compatible alias
    correlated_stouffer = frame_perturbed_stouffer

    @staticmethod
    def w_plus_minus_leverage_audit(z_values: Sequence[Any], weights: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        """Positive/negative leverage decomposition identifying single-hub dominance."""
        z_arr = np.array([float(v) for v in z_values if not is_missing(v)], dtype=float)
        if z_arr.size == 0:
            return {
                "w_plus": MissingSentinel(MissingReason.NOT_EVALUATED, "no valid z"),
                "w_minus": MissingSentinel(MissingReason.NOT_EVALUATED, "no valid z"),
                "top_leverage_share": MissingSentinel(MissingReason.NOT_EVALUATED, "no valid z"),
                "top_index": None,
            }
        w_arr = np.ones_like(z_arr) if weights is None else np.asarray(weights[: z_arr.size], dtype=float)
        contrib = w_arr * z_arr
        abs_c = np.abs(contrib)
        total = float(np.sum(abs_c))
        if total <= 1e-12:
            return {"w_plus": 0.0, "w_minus": 0.0, "top_leverage_share": 0.0, "top_index": 0}
        w_plus = float(np.sum(contrib[contrib > 0]) / total)
        w_minus = float(np.sum(np.abs(contrib[contrib < 0])) / total)
        top_idx = int(np.argmax(abs_c))
        return {
            "w_plus": w_plus,
            "w_minus": w_minus,
            "top_leverage_share": float(abs_c[top_idx] / total),
            "top_index": top_idx,
        }


def liji_effective_tests(R: np.ndarray, eigvals: Optional[np.ndarray] = None) -> float:
    """Li & Ji (2005) effective number of independent tests M_eff from LD eigenvalues."""
    if eigvals is None:
        R_sym = 0.5 * (np.asarray(R, dtype=float) + np.asarray(R, dtype=float).T)
        ev = np.linalg.eigvalsh(R_sym)
    else:
        ev = np.asarray(eigvals, dtype=float)
    pos = np.abs(ev)
    m_eff = float(np.sum((pos >= 1.0).astype(float) + (pos - np.floor(pos))))
    return max(1.0, min(m_eff, float(len(ev))))
