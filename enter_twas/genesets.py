"""Cone-Typed Gene-Set / Pathway Engine with LD-Aware Competitive GLS, Correlation-Aware LOGO & Validation Taxonomy (v2.0.0).

Upgrades for v2.0.0:
  - TWAS-010: Replaces numeric float("nan") in evaluate_sets_logo_oos with typed MissingSentinel.
  - TWAS-011: Distinguishes held-out-gene stability (GENE_HELD_OUT) from independent cohort
    replication (COHORT_HELD_OUT / EXTERNAL_REPLICATION); separates direction concordance from
    statistical significance.
  - §21.2: Supports correlation-aware Stouffer & LOGO aggregation Z = (w^T Z) / sqrt(w^T Omega w)
    when gene correlation matrix Omega is provided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from .ld_audit import FramePerturbLDMonitor, cauchy_acat
from .types import (
    BiologicalCone,
    DocumentaryRubric,
    MaybeFloat,
    MissingReason,
    MissingSentinel,
    ValidationLevel,
    is_missing,
)


def _magma_probit_score(z_arr: np.ndarray) -> np.ndarray:
    """One-sided MAGMA-style gene score y_g = Phi^{-1}(1 - p_g / 2) from two-sided gene Z."""
    p_two = np.clip(2.0 * norm.sf(np.abs(z_arr)), 1e-300, 0.999999)
    return np.asarray(norm.isf(0.5 * p_two), dtype=float)


def _gls_competitive_z(
    y_set: np.ndarray,
    y_bg: np.ndarray,
    omega_set: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """LD-aware competitive GLS test comparing set mean against non-set background mean."""
    k = y_set.size
    n_bg = y_bg.size
    bg_mean = float(np.mean(y_bg)) if n_bg > 0 else 0.0
    bg_var = float(np.var(y_bg, ddof=1)) if n_bg > 1 else 1.0
    bg_var = max(bg_var, 1e-6)

    if omega_set is not None and omega_set.shape == (k, k):
        Sigma = np.clip(omega_set ** 2, 0.0, 1.0)
        Sigma = 0.5 * (Sigma + Sigma.T)
        np.fill_diagonal(Sigma, 1.0)
        ev_min = float(np.min(np.linalg.eigvalsh(Sigma)))
        ridge = max(1e-3, abs(ev_min) + 1e-3) if ev_min < 1e-3 else 1e-3
        Sigma_reg = Sigma + ridge * np.eye(k)
        ones = np.ones(k, dtype=float)
        inv_ones = np.linalg.solve(Sigma_reg, ones)
        denom_gls = max(float(ones @ inv_ones), 1e-12)
        mu_set = float((inv_ones @ y_set) / denom_gls)
        var_mu_set = bg_var / denom_gls
    else:
        mu_set = float(np.mean(y_set))
        var_mu_set = bg_var / float(k)

    var_bg_mean = bg_var / float(max(n_bg, 1))
    se_diff = float(np.sqrt(max(var_mu_set + var_bg_mean, 1e-12)))
    z_comp = float((mu_set - bg_mean) / se_diff)
    p_one_sided = float(norm.sf(z_comp))
    return z_comp, max(min(p_one_sided, 1.0), 1e-300)


def _correlated_stouffer_z(vals: np.ndarray, omega: Optional[np.ndarray] = None) -> MaybeFloat:
    """Correlation-aware Stouffer Z = (1^T Z) / sqrt(1^T Omega 1); returns MissingSentinel on invalid variance."""
    k = vals.size
    if k == 0:
        return MissingSentinel(MissingReason.INSUFFICIENT_INSTRUMENTS, "empty Z vector for Stouffer")
    if omega is None:
        return float(np.sum(vals) / math.sqrt(float(k)))
    if omega.shape != (k, k) or not np.all(np.isfinite(omega)):
        return MissingSentinel(MissingReason.INVALID_GENE_COVARIANCE, "invalid Omega shape or non-finite entries")
    ones = np.ones(k, dtype=float)
    var = float(ones @ omega @ ones)
    if var <= 1e-12:
        return MissingSentinel(MissingReason.INVALID_GENE_COVARIANCE, f"non-positive Stouffer variance ({var:.3e})")
    return float(np.sum(vals) / math.sqrt(var))


@dataclass
class GeneSetRecord:
    """Typed pathway-level summary under the Enter-TWAS cone + missingness-aware contract."""

    set_id: str
    cone: BiologicalCone
    z_competitive: MaybeFloat
    p_competitive: MaybeFloat
    p_acat: MaybeFloat
    n_genes_observed: int
    n_genes_total: int
    coverage: float
    hub_dominated: bool
    top_hub_gene: Optional[str]
    top_hub_share: MaybeFloat
    w_plus: MaybeFloat
    w_minus: MaybeFloat
    z_leave_top_hub_out: MaybeFloat
    ld_aware_gls: bool
    rubric: DocumentaryRubric
    q_competitive: MaybeFloat = field(default_factory=lambda: MissingSentinel(MissingReason.NOT_EVALUATED, "BH not yet applied"))


class GeneSetEngine:
    """LD-aware competitive pathway TWAS engine with W+/- single-hub decoupling audit."""

    def __init__(self, hub_share_thresh: float = 0.50, min_genes: int = 3) -> None:
        self.hub_share_thresh = hub_share_thresh
        self.min_genes = min_genes

    def evaluate_sets(
        self,
        gene_z_map: Dict[str, MaybeFloat],
        gene_sets: Dict[str, Sequence[str]],
        cone: BiologicalCone,
        gene_corr: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[GeneSetRecord]:
        """Evaluate all gene sets via LD-aware MAGMA-style competitive GLS excluding set from background."""
        valid_universe: Dict[str, float] = {
            g: float(v) for g, v in gene_z_map.items() if not is_missing(v)
        }

        records: List[GeneSetRecord] = []
        for set_id, members in gene_sets.items():
            uniq_members = list(dict.fromkeys(members))
            n_tot = len(uniq_members)
            obs_names: List[str] = []
            obs_z: List[float] = []
            for g in uniq_members:
                if g in valid_universe:
                    obs_names.append(g)
                    obs_z.append(valid_universe[g])
            n_obs = len(obs_z)
            cov = n_obs / max(n_tot, 1)

            if n_obs < self.min_genes:
                na = MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{set_id}: {n_obs} < {self.min_genes} genes")
                records.append(
                    GeneSetRecord(
                        set_id=set_id,
                        cone=cone,
                        z_competitive=na,
                        p_competitive=na,
                        p_acat=na,
                        n_genes_observed=n_obs,
                        n_genes_total=n_tot,
                        coverage=cov,
                        hub_dominated=False,
                        top_hub_gene=None,
                        top_hub_share=na,
                        w_plus=na,
                        w_minus=na,
                        z_leave_top_hub_out=na,
                        ld_aware_gls=False,
                        rubric=DocumentaryRubric(
                            claim_scope=f"Competitive pathway-set test ({set_id})",
                            assumptions=f"Requires >= {self.min_genes} observed genes.",
                            failure_mode="MISSING_INSTRUMENT: insufficient observed genes.",
                            evidence_tier="PATHWAY_ASSOCIATION_ONLY",
                        ),
                    )
                )
                continue

            obs_set = set(obs_names)
            bg_z = np.array([zv for g, zv in valid_universe.items() if g not in obs_set], dtype=float)
            z_arr = np.asarray(obs_z, dtype=float)
            y_set = _magma_probit_score(z_arr)
            omega = None
            if bg_z.size < 2:
                z_comp: MaybeFloat = MissingSentinel(
                    MissingReason.NOT_EVALUATED,
                    f"insufficient non-set background genes ({bg_z.size} < 2)",
                )
                p_comp: MaybeFloat = MissingSentinel(
                    MissingReason.NOT_EVALUATED,
                    f"insufficient non-set background genes ({bg_z.size} < 2)",
                )
                y_bg = np.array([], dtype=float)
            else:
                y_bg = _magma_probit_score(bg_z)
                if gene_corr and set_id in gene_corr and gene_corr[set_id].shape == (n_obs, n_obs):
                    omega = np.asarray(gene_corr[set_id], dtype=float)
                z_comp, p_comp = _gls_competitive_z(y_set, y_bg, omega_set=omega)
            p_genes = np.maximum(2.0 * norm.sf(np.abs(z_arr)), 1e-300)
            p_ac = cauchy_acat(p_genes)

            hub = FramePerturbLDMonitor.w_plus_minus_leverage_audit(z_arr)
            top_idx = hub["top_index"]
            top_hub_gene = obs_names[top_idx] if top_idx is not None else None
            top_share: MaybeFloat = hub["top_leverage_share"]
            w_plus: MaybeFloat = hub["w_plus"]
            w_minus: MaybeFloat = hub["w_minus"]
            hub_dom = (not is_missing(top_share)) and (float(top_share) >= self.hub_share_thresh)  # type: ignore[arg-type]

            if n_obs > self.min_genes and top_idx is not None and bg_z.size >= 2:
                y_loo = np.delete(y_set, top_idx)
                omega_loo = np.delete(np.delete(omega, top_idx, axis=0), top_idx, axis=1) if omega is not None else None
                z_loo_val, _ = _gls_competitive_z(y_loo, y_bg, omega_set=omega_loo)
                z_loo: MaybeFloat = z_loo_val
            else:
                z_loo = MissingSentinel(MissingReason.NOT_EVALUATED, "too few genes or background for leave-hub-out")

            rubric = DocumentaryRubric(
                claim_scope=f"LD-aware competitive pathway-set test ({set_id})",
                assumptions="MAGMA-style one-sided score; set excluded from background; gene-gene LD from block W_norm^T R W_norm when supplied.",
                failure_mode="Pathway-set evidence unit only; single-hub dominance flagged by W+/- audit.",
                evidence_tier="PATHWAY_ASSOCIATION_ONLY",
            )
            records.append(
                GeneSetRecord(
                    set_id=set_id,
                    cone=cone,
                    z_competitive=z_comp,
                    p_competitive=p_comp,
                    p_acat=p_ac,
                    n_genes_observed=n_obs,
                    n_genes_total=n_tot,
                    coverage=cov,
                    hub_dominated=hub_dom,
                    top_hub_gene=top_hub_gene,
                    top_hub_share=top_share,
                    w_plus=w_plus,
                    w_minus=w_minus,
                    z_leave_top_hub_out=z_loo,
                    ld_aware_gls=(omega is not None),
                    rubric=rubric,
                )
            )
        # Benjamini-Hochberg FDR across evaluated competitive p-values
        eval_idx = [i for i, r in enumerate(records) if not is_missing(r.p_competitive)]
        m_eval = len(eval_idx)
        if m_eval > 0:
            p_vec = np.array([float(records[i].p_competitive) for i in eval_idx], dtype=float)
            order = np.argsort(p_vec)
            q_sorted = np.empty(m_eval, dtype=float)
            running = 1.0
            for rank_rev in range(m_eval - 1, -1, -1):
                val = float(p_vec[order[rank_rev]]) * m_eval / (rank_rev + 1)
                running = min(running, val)
                q_sorted[rank_rev] = min(max(running, 0.0), 1.0)
            q_vec = np.empty(m_eval, dtype=float)
            q_vec[order] = q_sorted
            for pos, rec_i in enumerate(eval_idx):
                records[rec_i].q_competitive = float(q_vec[pos])
        return records


@dataclass(frozen=True)
class LOGOOutOfSampleResult:
    """Held-out-gene / non-anchor leave-one-gene-out (LOGO) polygenic stability record (v2.0.0)."""

    set_name: str
    n_discovery: int
    n_oos: int
    discovery_min_logo_z: MaybeFloat
    oos_stouffer_z: MaybeFloat
    gw_min_logo_z: MaybeFloat
    tier: str
    validation_level: ValidationLevel = ValidationLevel.GENE_HELD_OUT
    correlation_aware: bool = False
    non_anchor_direction: str = "not_evaluated"
    non_anchor_significance: str = "not_evaluated"
    replication_status: str = "not_established"


def evaluate_sets_logo_oos(
    *,
    gene_z: dict[str, MaybeFloat],
    gene_sets: dict[str, list[str]],
    discovery_anchors: set[str],
    min_logo_z: float = 1.96,
    min_oos_z: float = 0.0,
    min_replication_z: float = 1.96,
    gene_corr: Optional[Dict[str, np.ndarray]] = None,
    validation_level: ValidationLevel = ValidationLevel.GENE_HELD_OUT,
) -> list[LOGOOutOfSampleResult]:
    """Evaluate discovery-anchor vs. non-anchor held-out-gene LOGO stability.

    v2.0.0 upgrades (TWAS-010, TWAS-011, §21):
      - Emits MissingSentinel (never float("nan")) for unavailable LOGO / Stouffer quantities.
      - Supports correlation-aware Stouffer & LOGO denominators when gene_corr is supplied.
      - Separates non-anchor direction concordance from statistical significance and cohort-level
        replication via explicit ValidationLevel taxonomy.
    """
    results: list[LOGOOutOfSampleResult] = []
    for name, genes in gene_sets.items():
        uniq_genes = list(dict.fromkeys(genes))
        present_idx: list[int] = []
        present: list[str] = []
        for idx_g, g in enumerate(uniq_genes):
            if g in gene_z and not is_missing(gene_z[g]):
                present_idx.append(idx_g)
                present.append(g)

        omega_full: Optional[np.ndarray] = None
        if gene_corr and name in gene_corr:
            cand = np.asarray(gene_corr[name], dtype=float)
            if cand.shape == (len(present), len(present)):
                omega_full = cand
            elif cand.shape == (len(uniq_genes), len(uniq_genes)):
                omega_full = cand[np.ix_(present_idx, present_idx)]

        pos_map = {g: i for i, g in enumerate(present)}
        disc = [g for g in present if g in discovery_anchors]
        oos = [g for g in present if g not in discovery_anchors]

        def _min_logo(glist: list[str], reason: MissingReason) -> MaybeFloat:
            if len(glist) < 2:
                return MissingSentinel(reason, f"{name}: {len(glist)} < 2 genes for LOGO")
            vals = np.array([float(gene_z[g]) for g in glist], dtype=np.float64)  # type: ignore[arg-type]
            sub_omega = None
            if omega_full is not None:
                idxs = [pos_map[g] for g in glist]
                sub_omega = omega_full[np.ix_(idxs, idxs)]
            loo_vals: list[float] = []
            for k in range(len(glist)):
                v_loo = np.delete(vals, k)
                om_loo = np.delete(np.delete(sub_omega, k, axis=0), k, axis=1) if sub_omega is not None else None
                z_k = _correlated_stouffer_z(v_loo, omega=om_loo)
                if isinstance(z_k, MissingSentinel):
                    return z_k
                loo_vals.append(float(z_k))
            return float(min(loo_vals))

        disc_min = _min_logo(disc, MissingReason.INSUFFICIENT_DISCOVERY_GENES)
        gw_min = _min_logo(present, MissingReason.INSUFFICIENT_INSTRUMENTS)
        if oos:
            oos_vals = np.array([float(gene_z[g]) for g in oos], dtype=np.float64)  # type: ignore[arg-type]
            oos_omega = None
            if omega_full is not None:
                oos_idxs = [pos_map[g] for g in oos]
                oos_omega = omega_full[np.ix_(oos_idxs, oos_idxs)]
            oos_z = _correlated_stouffer_z(oos_vals, omega=oos_omega)
        else:
            oos_z = MissingSentinel(MissingReason.INSUFFICIENT_NONANCHOR_GENES, f"{name}: 0 non-anchor genes")

        disc_ok = (not is_missing(disc_min)) and (float(disc_min) >= min_logo_z)  # type: ignore[arg-type]
        gw_ok = (not is_missing(gw_min)) and (float(gw_min) >= min_logo_z)  # type: ignore[arg-type]
        oos_ok = (not is_missing(oos_z)) and (float(oos_z) > min_oos_z)  # type: ignore[arg-type]

        if is_missing(oos_z):
            na_dir = "not_evaluated"
            na_sig = "not_evaluated"
            rep_status = "not_established"
        else:
            oz = float(oos_z)  # type: ignore[arg-type]
            na_dir = "concordant" if oz > 0.0 else "discordant"
            na_sig = "independently_significant" if oz >= min_replication_z else "not_significant"
            if (
                oz >= min_replication_z
                and validation_level in (ValidationLevel.COHORT_HELD_OUT, ValidationLevel.EXTERNAL_REPLICATION)
            ):
                rep_status = "independently_replicated"
            else:
                rep_status = "not_established"

        if disc_ok and gw_ok and oos_ok:
            tier = "TIER_A_POLYGENIC_AXIS"
        elif gw_ok or disc_ok:
            tier = "TIER_B_DISCOVERY_ONLY"
        else:
            tier = "FAIL_NOT_PROMOTED"

        results.append(
            LOGOOutOfSampleResult(
                set_name=name,
                n_discovery=len(disc),
                n_oos=len(oos),
                discovery_min_logo_z=disc_min,
                oos_stouffer_z=oos_z,
                gw_min_logo_z=gw_min,
                tier=tier,
                validation_level=validation_level,
                correlation_aware=(omega_full is not None),
                non_anchor_direction=na_dir,
                non_anchor_significance=na_sig,
                replication_status=rep_status,
            )
        )
    return results
