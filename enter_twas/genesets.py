"""Cone-Typed Gene-Set / Pathway Engine with LD-Aware Competitive GLS & W+/- Hub-Decoupling (v1.1.0).

Upgrades for v1.1.0 (S6):
  - Replaces signed mean-Z averaging (which canceled opposing effects and ignored gene-gene LD)
    with a MAGMA-style one-sided competitive GLS test on y_g = Phi^{-1}(1 - p_g / 2) using the
    within-block gene-gene LD matrix Omega = W_norm^T R W_norm (with Sigma_S = Omega_S^2 + eps I).
  - Excludes set members from the background distribution (B = G \\ S).
  - Preserves MissingSentinel on top_hub_share / w_plus / w_minus without zero coercion.
  - Removes unverified Oai300-Paving-Audit-A rubric references.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from .ld_audit import FramePerturbLDMonitor, cauchy_acat
from .types import BiologicalCone, DocumentaryRubric, MaybeFloat, MissingReason, MissingSentinel, is_missing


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


@dataclass
class GeneSetRecord:
    """Typed pathway-level summary under the Enter-TWAS cone + zero-imputation contract."""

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
            if bg_z.size < 2:
                z_comp: MaybeFloat = MissingSentinel(
                    MissingReason.NOT_EVALUATED,
                    f"insufficient non-set background genes ({bg_z.size} < 2)",
                )
                p_comp: MaybeFloat = MissingSentinel(
                    MissingReason.NOT_EVALUATED,
                    f"insufficient non-set background genes ({bg_z.size} < 2)",
                )
            else:
                y_bg = _magma_probit_score(bg_z)
                omega = None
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

            if n_obs > self.min_genes and top_idx is not None:
                y_loo = np.delete(y_set, top_idx)
                omega_loo = np.delete(np.delete(omega, top_idx, axis=0), top_idx, axis=1) if omega is not None else None
                z_loo_val, _ = _gls_competitive_z(y_loo, y_bg, omega_set=omega_loo)
                z_loo: MaybeFloat = z_loo_val
            else:
                z_loo = MissingSentinel(MissingReason.NOT_EVALUATED, "too few genes for leave-hub-out")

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
    """Out-of-sample leave-one-gene-out (LOGO) polygenic stability record."""

    set_name: str
    n_discovery: int
    n_oos: int
    discovery_min_logo_z: float
    oos_stouffer_z: float
    gw_min_logo_z: float
    tier: str


def evaluate_sets_logo_oos(
    *,
    gene_z: dict[str, float],
    gene_sets: dict[str, list[str]],
    discovery_anchors: set[str],
    min_logo_z: float = 1.96,
    min_oos_z: float = 0.0,
) -> list[LOGOOutOfSampleResult]:
    """Evaluate discovery-anchor vs. unbiased genome-wide out-of-sample LOGO stability.

    Classifies each gene set into:
      - ``TIER_A_POLYGENIC_AXIS``: discovery LOGO stable AND OOS Stouffer Z > min_oos_z AND GW min LOGO >= min_logo_z
      - ``TIER_B_DISCOVERY_ONLY``: GW min LOGO >= min_logo_z OR discovery LOGO stable, but OOS not certified
      - ``FAIL_NOT_PROMOTED``: collapses under out-of-sample or leave-one-gene-out validation
    """
    results: list[LOGOOutOfSampleResult] = []
    for name, genes in gene_sets.items():
        present = [g for g in genes if g in gene_z and math.isfinite(float(gene_z[g]))]
        disc = [g for g in present if g in discovery_anchors]
        oos = [g for g in present if g not in discovery_anchors]

        def _min_logo(glist: list[str]) -> float:
            if len(glist) < 2:
                return float("nan")
            vals = np.array([float(gene_z[g]) for g in glist], dtype=np.float64)
            s_all = float(np.sum(vals))
            denom = math.sqrt(float(len(glist) - 1))
            return float(min((s_all - float(v)) / denom for v in vals))

        disc_min = _min_logo(disc)
        gw_min = _min_logo(present)
        oos_z = float(np.sum([float(gene_z[g]) for g in oos]) / math.sqrt(float(len(oos)))) if oos else float("nan")

        disc_ok = math.isfinite(disc_min) and disc_min >= min_logo_z
        gw_ok = math.isfinite(gw_min) and gw_min >= min_logo_z
        oos_ok = math.isfinite(oos_z) and oos_z > min_oos_z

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
            )
        )
    return results
