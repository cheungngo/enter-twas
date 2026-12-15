"""Stage 4: BH Level-1 Screen, Unshrunk TWAS Z, Group-Prior EB SuSiE-RSS & Advisory TAP Check (v1.1.0).

Upgrades for v1.1.0:
  - S3: Level-1 block screening uses Benjamini-Hochberg FDR across all L blocks at alpha_level1
        (eliminating unadjusted raw p <= alpha_level1 screening across many blocks).
  - §4.4: Genome-wide Empirical-Bayes group-prior EM (estimate_group_priors_em) estimating
          (pi_gene, pi_snp) across blocks + per-effect V_l >= 0 allowing V_l -> 0 pruning.
  - Explicit naming: `ser_loglik_sum` trace + `ld_inflation_factor` (renamed from sigma_inf_sq).
  - Exact TAP Onsager stability matrix: tap_max_eig = lambda_max((R_off^2) * outer(v, v)), advisory only.
  - Caches eigendecomposition once per block and exports within-block gene-gene LD Omega = W_norm^T R W_norm.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from .ld_audit import FramePerturbLDMonitor, cauchy_acat, liji_effective_tests, twas_ld_sensitivity
from .types import BAR_INCREMENT, DocumentaryRubric, LDBlockInput, MaybeFloat, MissingReason, MissingSentinel, ResourcePlan


def _bh_adjust(pvals: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    """Standard Benjamini-Hochberg FDR adjustment returning (qvals, rejected_mask)."""
    m = len(pvals)
    if m == 0:
        return np.array([], dtype=float), np.array([], dtype=bool)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q_ranked = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    qvals = np.empty(m, dtype=float)
    qvals[order] = q_ranked
    return qvals, (qvals <= alpha)


@dataclass
class CredibleSet:
    """Purity-filtered credible set from joint gene-SNP SuSiE-RSS."""

    cs_id: int
    feature_names: List[str]
    gene_members: List[str]
    posterior_mass: float
    purity_min_abs_r: float


@dataclass(frozen=True)
class RejectedCredibleSet:
    """Retained diagnostic record for a credible set rejected by purity or coverage (§12.3)."""

    effect_id: int
    feature_names: List[str]
    posterior_mass: float
    purity_min_abs_r: float
    reason: str
    eligible_for_evidence: bool = False


@dataclass(frozen=True)
class JointDesignAudit:
    """Structural rank-deficiency & regularization audit for R_joint = A^T R A (TWAS-017, §9)."""

    n_snps: int
    n_genes: int
    joint_dimension: int
    numerical_rank: int
    structural_rank_upper_bound: int
    minimum_eigenvalue_before: float
    minimum_eigenvalue_after: float
    ridge_applied: float
    relative_matrix_change: float
    identifiability_status: str  # "NUMERICALLY_STABILIZED" or "STATISTICALLY_IDENTIFIABLE"


@dataclass(frozen=True)
class GeneSNPAmbiguityReport:
    """Gene-versus-SNP posterior allocation and ambiguity diagnostics (§9.4)."""

    gene_posterior_mass: float
    snp_posterior_mass: float
    max_gene_pip: MaybeFloat
    max_snp_pip: MaybeFloat
    max_gene_snp_abs_corr: MaybeFloat
    interpretation: str


@dataclass(frozen=True)
class GroupPriorFit:
    """Empirical-Bayes group-prior convergence & estimation scope record (TWAS-016, §10)."""

    pi_gene: float
    pi_snp: float
    n_training_blocks: int
    n_screened_blocks: int
    iterations: int
    converged: bool
    objective_trace: Tuple[float, ...]
    initialization: str
    estimation_scope: str


def joint_matvec(W_norm: np.ndarray, R: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Matrix-free product R_joint @ v = A^T (R (A v)) where A = [W_norm, I] (§29.4)."""
    n_genes = W_norm.shape[1]
    Av = (W_norm @ v[:n_genes]) + v[n_genes:] if n_genes > 0 else v
    RAv = R @ Av
    if n_genes == 0:
        return RAv
    return np.concatenate([W_norm.T @ RAv, RAv])


def plan_resources(
    blocks: Sequence[LDBlockInput],
    memory_budget_bytes: int = 4 * 1024 ** 3,
    worker_count: int = 1,
) -> ResourcePlan:
    """Estimate peak dense FP64 memory (8 * (p+g)^2 bytes per block) and select execution mode (§29.3)."""
    n_blocks = len(blocks)
    n_features = sum(len(b.z_gwas) + len(b.gene_ids) for b in blocks)
    dims = [len(b.z_gwas) + len(b.gene_ids) for b in blocks]
    max_dim = max(dims) if dims else 0
    # 4x factor for eigendecomposition and intermediate copies
    peak_per_block = 4 * 8 * (max_dim ** 2)
    est_peak = peak_per_block * max(1, min(worker_count, max(n_blocks, 1)))
    mode = "in_memory_batch" if est_peak <= memory_budget_bytes else "bounded_streaming_blocks"
    return ResourcePlan(
        n_blocks=n_blocks,
        n_features=n_features,
        estimated_peak_memory_bytes=int(est_peak),
        worker_count=max(1, int(worker_count)),
        memory_budget_bytes=int(memory_budget_bytes),
        execution_mode=mode,
        checkpoint_interval=max(1, min(50, max(n_blocks // 4, 1))),
        approximate_computation=False,
    )


@dataclass
class BlockFineMapResult:
    """Stage 4 output for a single LD block."""

    block_id: str
    status: str  # "FITTED" or "SCREENED_OUT"
    survived_tower_cut: bool
    m_eff: float
    block_screen_p: float
    block_screen_q: float
    kl_chernoff_tail: float
    selective_fdr_alpha: float
    gene_pips: Dict[str, MaybeFloat]
    gene_zscores: Dict[str, MaybeFloat]
    gene_pvals: Dict[str, MaybeFloat]
    gene_eps_g: Dict[str, MaybeFloat]
    gene_selective_bh_pass: Dict[str, Optional[bool]]
    gene_gw_bh_pass: Dict[str, Optional[bool]]
    max_snp_pip: MaybeFloat
    credible_set_genes: List[str]
    credible_sets: List[CredibleSet]
    ld_variance_inflation_applied: bool
    ld_epsilon_op: MaybeFloat
    ld_audit_mode: str
    ld_mismatch_type: str
    ld_inflation_factor: float
    tap_max_eig: MaybeFloat
    glassy_ld_jamming: Optional[bool]
    converged: Optional[bool]
    n_iter: int
    ser_loglik_sum_trace: List[float]
    pi_gene_used: Optional[float] = None
    pi_snp_used: Optional[float] = None
    gene_ld_omega: Optional[np.ndarray] = None
    gene_order: List[str] = field(default_factory=list)
    rubric: Optional[DocumentaryRubric] = None
    ld_kriging_mismatch: MaybeFloat = field(
        default_factory=lambda: MissingSentinel(MissingReason.NOT_EVALUATED, "not evaluated")
    )
    ld_kriging_outliers: List[int] = field(default_factory=list)
    joint_design_audit: Optional[JointDesignAudit] = None
    ambiguity_report: Optional[GeneSNPAmbiguityReport] = None
    group_prior_fit: Optional[GroupPriorFit] = None
    rejected_credible_sets: List[RejectedCredibleSet] = field(default_factory=list)

    @property
    def sigma_inf_sq(self) -> float:
        """Backward-compatible alias for ld_inflation_factor."""
        return self.ld_inflation_factor

    @property
    def elbo_trace(self) -> List[float]:
        """Backward-compatible alias for ser_loglik_sum_trace."""
        return self.ser_loglik_sum_trace


class TowerCutJointSuSiE:
    """Two-stage BH Level-1 block screening + Group-Prior Empirical-Bayes joint gene-SNP SuSiE-RSS."""

    def __init__(
        self,
        alpha_level1: float = 0.05,
        alpha_level2: float = 0.05,
        n_effects_L: int = 5,
        prior_var_gene: float = 1.0,
        prior_var_snp: float = 1.0,
        estimate_prior_variance: bool = True,
        use_group_prior_em: bool = True,
        cs_coverage: float = 0.95,
        cs_min_purity: float = 0.50,
        max_iter: int = 60,
        tol: float = 1e-4,
        ld_monitor: Optional[FramePerturbLDMonitor] = None,
    ) -> None:
        self.alpha_level1 = alpha_level1
        self.alpha_level2 = alpha_level2
        self.n_effects_L = n_effects_L
        self.prior_var_gene = prior_var_gene
        self.prior_var_snp = prior_var_snp
        self.estimate_prior_variance = estimate_prior_variance
        self.use_group_prior_em = use_group_prior_em
        self.cs_coverage = cs_coverage
        self.cs_min_purity = cs_min_purity
        self.max_iter = max_iter
        self.tol = tol
        self.ld_monitor = ld_monitor or FramePerturbLDMonitor()

    @staticmethod
    def _validate_block(block: LDBlockInput) -> None:
        z = np.asarray(block.z_gwas, dtype=float)
        R = block.get_ld_ref()
        W = np.asarray(block.grex_weights, dtype=float)
        if z.ndim != 1 or z.size == 0 or not np.all(np.isfinite(z)):
            raise ValueError(f"Block {block.block_id}: z_gwas must be a non-empty finite 1D array.")
        p = z.size
        if R.shape != (p, p) or not np.all(np.isfinite(R)):
            raise ValueError(f"Block {block.block_id}: ld_ref must be finite with shape ({p}, {p}).")
        if W.ndim != 2 or W.shape[0] != p or not np.all(np.isfinite(W)):
            raise ValueError(f"Block {block.block_id}: grex_weights must be finite with {p} rows.")
        if len(block.gene_ids) != W.shape[1]:
            raise ValueError(f"Block {block.block_id}: len(gene_ids) != W.shape[1].")
        if len(set(block.gene_ids)) != len(block.gene_ids):
            raise ValueError(f"Block {block.block_id}: duplicate gene_ids detected.")
        comp = block.get_comparator_ld()
        if comp is not None:
            Re = np.asarray(comp, dtype=float)
            if Re.shape != (p, p) or not np.all(np.isfinite(Re)):
                raise ValueError(f"Block {block.block_id}: comparator LD must be finite with shape ({p}, {p}).")

    def screen_block_level1(self, block: LDBlockInput) -> Tuple[float, float, float, np.ndarray]:
        """Compute valid Level-1 block screen p-value via Cauchy ACAT(p_liji, p_acat) & cache eigvals."""
        self._validate_block(block)
        R_raw = block.get_ld_ref()
        R_sym = 0.5 * (R_raw + R_raw.T)
        eigvals = np.linalg.eigvalsh(R_sym)
        m_eff = liji_effective_tests(R_sym, eigvals=eigvals)
        z_abs = np.abs(np.asarray(block.z_gwas, dtype=float))
        p_snps = np.maximum(2.0 * norm.sf(z_abs), 1e-300)
        p_liji = min(1.0, float(np.min(p_snps)) * m_eff)
        p_acat_raw = cauchy_acat(p_snps)
        p_acat = 1.0 if isinstance(p_acat_raw, MissingSentinel) else float(p_acat_raw)
        screen_p_raw = cauchy_acat(np.array([p_liji, p_acat], dtype=float))
        screen_p = 1.0 if isinstance(screen_p_raw, MissingSentinel) else float(screen_p_raw)

        # KL-Chernoff upper tail certificate for max chi^2_1
        max_z2 = float(np.max(z_abs ** 2))
        kl_rate = max(0.0, 0.5 * (max_z2 - 1.0 - np.log(max(max_z2, 1.0))))
        kl_tail = float(min(1.0, m_eff * np.exp(-kl_rate)))
        return m_eff, screen_p, kl_tail, eigvals

    def _compute_unshrunk_twas_z(
        self, block: LDBlockInput, eigvals_ref: np.ndarray
    ) -> Tuple[Dict[str, MaybeFloat], Dict[str, MaybeFloat], Dict[str, MaybeFloat], np.ndarray]:
        """Compute TWAS Z, p-value, per-gene eps_g, and within-block gene-gene LD Omega using UNSHRUNK LD."""
        R_raw = block.get_ld_ref()
        R_ref = 0.5 * (R_raw + R_raw.T)
        e_min = float(eigvals_ref[0])
        R_z = R_ref if e_min > 1e-4 else (R_ref + (abs(e_min) + 1e-4) * np.eye(R_ref.shape[0]))
        z_gwas = np.asarray(block.z_gwas, dtype=float)
        W = np.asarray(block.grex_weights, dtype=float)
        n_genes = W.shape[1]
        comp_ld = block.get_comparator_ld()

        g_z: Dict[str, MaybeFloat] = {}
        g_p: Dict[str, MaybeFloat] = {}
        g_eps: Dict[str, MaybeFloat] = {}
        W_norm = np.zeros_like(W)
        for j, g in enumerate(block.gene_ids):
            wj = W[:, j]
            quad = float(wj @ R_z @ wj)
            if quad <= 1e-12:
                na = MissingSentinel(MissingReason.INVALID_INPUT, f"{g} zero-norm GReX weight")
                g_z[g] = na
                g_p[g] = na
                g_eps[g] = na
            else:
                inv_sd = 1.0 / float(np.sqrt(quad))
                W_norm[:, j] = wj * inv_sd
                zj = float((wj @ z_gwas) * inv_sd)
                g_z[g] = zj
                g_p[g] = float(2.0 * norm.sf(abs(zj)))
                sens = twas_ld_sensitivity(wj, R_z, R_alt=comp_ld, n_ref=block.n_ref)
                g_eps[g] = sens["eps_g"]

        omega = W_norm.T @ R_z @ W_norm if n_genes > 0 else np.zeros((0, 0), dtype=float)
        if n_genes > 0:
            omega = 0.5 * (omega + omega.T)
        return g_z, g_p, g_eps, omega

    def _fit_joint_susie_rss(
        self,
        z_joint: np.ndarray,
        R_joint: np.ndarray,
        prior_vars_init: np.ndarray,
        log_prior_weights: np.ndarray,
        ld_inflation_factor: float,
    ) -> Tuple[np.ndarray, np.ndarray, bool, int, List[float]]:
        """Empirical-Bayes SuSiE-RSS with per-effect V_l >= 0 pruning and explicit ser_loglik_sum trace."""
        m = len(z_joint)
        L = min(self.n_effects_L, m)
        alpha = np.zeros((L, m), dtype=float)
        mu = np.zeros((L, m), dtype=float)

        var_scale = 1.0 + max(ld_inflation_factor, 0.0)
        effect_scales = np.ones(L, dtype=float)
        # Properly normalized single-effect prior: sum(pi_feat) + pi_null = 1
        null_weight = 0.5
        feat_w = np.exp(log_prior_weights - float(np.max(log_prior_weights)))
        feat_w = feat_w / max(float(np.sum(feat_w)), 1e-300)
        log_prior_weights = np.log(np.maximum((1.0 - null_weight) * feat_w, 1e-300))
        log_pi_null = math.log(null_weight)

        converged = False
        n_iter = 0
        ser_trace: List[float] = []
        prev_obj = -float("inf")

        for it in range(1, self.max_iter + 1):
            n_iter = it
            alpha_prev = alpha.copy()
            sum_lse = 0.0
            for l in range(L):
                b_other = np.sum(alpha * mu, axis=0) - alpha[l] * mu[l]
                z_res = z_joint - R_joint @ b_other

                if effect_scales[l] <= 0.0:
                    alpha[l] = 0.0
                    mu[l] = 0.0
                    continue

                v_j = np.maximum(prior_vars_init * effect_scales[l], 1e-4)
                post_var = 1.0 / (1.0 / var_scale + 1.0 / v_j)
                post_mean = (post_var / var_scale) * z_res
                lbf = 0.5 * (
                    np.log(post_var / v_j)
                    + (post_mean ** 2) / np.maximum(post_var, 1e-12)
                )
                log_num = lbf + log_prior_weights
                lmax = max(float(np.max(log_num)), log_pi_null)
                w_feat = np.exp(log_num - lmax)
                w_null = float(np.exp(log_pi_null - lmax))
                denom = float(np.sum(w_feat)) + w_null
                ser_lse = lmax + float(np.log(max(denom, 1e-300)))

                # Per-effect V_l -> 0 pruning: if marginal evidence does not beat null (V_l = 0 -> lse = 0)
                if self.estimate_prior_variance and it >= 2 and ser_lse <= 1e-3:
                    effect_scales[l] = 0.0
                    alpha[l] = 0.0
                    mu[l] = 0.0
                    continue

                alpha[l] = w_feat / max(denom, 1e-300)
                mu[l] = post_mean
                sum_lse += ser_lse

                if self.estimate_prior_variance:
                    em_ratio = float(
                        np.sum(alpha[l] * (post_mean ** 2 + post_var) / np.maximum(prior_vars_init, 1e-4))
                    )
                    mass = float(np.sum(alpha[l]))
                    if mass > 0.05:
                        effect_scales[l] = float(np.clip(em_ratio / mass, 0.05, 25.0))

            ser_trace.append(round(sum_lse, 6))
            max_da = float(np.max(np.abs(alpha - alpha_prev)))
            if it > 1 and (abs(sum_lse - prev_obj) < self.tol and max_da < self.tol):
                converged = True
                break
            prev_obj = sum_lse

        pips = 1.0 - np.prod(1.0 - alpha, axis=0)
        return np.clip(pips, 0.0, 1.0), alpha, converged, n_iter, ser_trace

    def _extract_credible_sets(
        self,
        alpha: np.ndarray,
        R_joint: np.ndarray,
        gene_ids: Sequence[str],
        n_snps: int,
        snp_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[CredibleSet], List[RejectedCredibleSet]]:
        """Extract purity-filtered credible sets preserving canonical variant IDs and retaining rejected CS (§12)."""
        n_genes = len(gene_ids)
        snp_labels = list(snp_ids) if (snp_ids is not None and len(snp_ids) == n_snps) else [f"SNP_{i}" for i in range(n_snps)]
        names = list(gene_ids) + snp_labels
        cs_list: List[CredibleSet] = []
        rejected_list: List[RejectedCredibleSet] = []
        seen_sets = set()
        for l in range(alpha.shape[0]):
            row = alpha[l]
            if float(np.sum(row)) < self.cs_coverage:
                continue
            order = np.argsort(row)[::-1]
            cumsum = np.cumsum(row[order])
            k_cut = min(int(np.searchsorted(cumsum, self.cs_coverage) + 1), len(order))
            members = order[:k_cut]
            post_mass = float(np.sum(row[members]))
            sub_R = np.abs(R_joint[np.ix_(members, members)])
            purity = float(np.min(sub_R)) if sub_R.size > 0 else 0.0
            feat_names = [names[i] for i in members]
            if purity < self.cs_min_purity:
                rejected_list.append(
                    RejectedCredibleSet(
                        effect_id=l + 1,
                        feature_names=feat_names,
                        posterior_mass=post_mass,
                        purity_min_abs_r=purity,
                        reason="LOW_PURITY",
                        eligible_for_evidence=False,
                    )
                )
                continue
            key = tuple(sorted(int(i) for i in members))
            if key in seen_sets:
                continue
            seen_sets.add(key)
            g_members = [names[i] for i in members if i < n_genes]
            cs_list.append(CredibleSet(len(cs_list) + 1, feat_names, g_members, post_mass, purity))
        return cs_list, rejected_list

    def _prepare_block_joint(
        self, blk: LDBlockInput, eigvals_ref: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, object, JointDesignAudit]:
        """Run LD audit, exclude failed/missing genes at matrix level (TWAS-006), and audit rank deficiency (TWAS-017)."""
        comp_ld = blk.get_comparator_ld()
        ld_audit = self.ld_monitor.audit_and_shrink_ld(
            blk.get_ld_ref(),
            R_alt=comp_ld,
            z_gwas=(None if comp_ld is not None else blk.z_gwas),
            n_ref=blk.n_ref,
            eigvals_ref=eigvals_ref,
        )
        R_s = ld_audit.ld_shrunk
        z_gwas = np.asarray(blk.z_gwas, dtype=float).copy()
        W = np.asarray(blk.grex_weights, dtype=float)
        n_snps, n_genes_all = W.shape
        valid_mask = np.ones(n_genes_all, dtype=bool)
        if blk.fitted_gene_mask is not None and len(blk.fitted_gene_mask) == n_genes_all:
            valid_mask &= np.asarray(blk.fitted_gene_mask, dtype=bool)

        W_valid_cols: List[np.ndarray] = []
        for j in range(n_genes_all):
            if not valid_mask[j]:
                continue
            quad = float(W[:, j] @ R_s @ W[:, j])
            if quad <= 1e-12:
                valid_mask[j] = False
            else:
                W_valid_cols.append(W[:, j] / float(np.sqrt(quad)))

        n_genes = len(W_valid_cols)
        if n_genes > 0:
            W_norm = np.column_stack(W_valid_cols)
            z_genes_fm = W_norm.T @ z_gwas
            R_gg = W_norm.T @ R_s @ W_norm
            R_gs = W_norm.T @ R_s
            R_joint_raw = np.block([[R_gg, R_gs], [R_gs.T, R_s]])
        else:
            z_genes_fm = np.zeros(0, dtype=float)
            R_joint_raw = R_s.copy()

        R_joint_raw = 0.5 * (R_joint_raw + R_joint_raw.T)
        eigs_before = np.linalg.eigvalsh(R_joint_raw)
        e_min_before = float(eigs_before[0]) if eigs_before.size else 0.0
        num_rank = int(np.sum(eigs_before > 1e-8))
        ridge_applied = 0.0
        R_joint = R_joint_raw.copy()
        if e_min_before < 1e-3:
            ridge_applied = float(abs(e_min_before) + 1e-3)
            R_joint = R_joint + ridge_applied * np.eye(R_joint.shape[0])
            d_inv = 1.0 / np.sqrt(np.maximum(np.diag(R_joint), 1e-12))
            R_joint = (R_joint * d_inv[:, None]) * d_inv[None, :]
            np.fill_diagonal(R_joint, 1.0)
        e_min_after = float(np.min(np.linalg.eigvalsh(R_joint))) if R_joint.size else 0.0
        norm_raw = float(np.linalg.norm(R_joint_raw, ord="fro"))
        rel_change = float(np.linalg.norm(R_joint - R_joint_raw, ord="fro") / max(norm_raw, 1e-12))
        ident_status = "NUMERICALLY_STABILIZED" if n_genes > 0 else "STATISTICALLY_IDENTIFIABLE"
        design_audit = JointDesignAudit(
            n_snps=n_snps,
            n_genes=n_genes,
            joint_dimension=int(n_snps + n_genes),
            numerical_rank=num_rank,
            structural_rank_upper_bound=int(n_snps),
            minimum_eigenvalue_before=e_min_before,
            minimum_eigenvalue_after=e_min_after,
            ridge_applied=ridge_applied,
            relative_matrix_change=rel_change,
            identifiability_status=ident_status,
        )

        z_joint = np.concatenate([z_genes_fm, z_gwas])
        prior_vars = np.concatenate([
            np.full(n_genes, self.prior_var_gene, dtype=float),
            np.full(n_snps, self.prior_var_snp, dtype=float),
        ])
        ld_infl = 0.0
        if ld_audit.use_variance_inflation:
            if not isinstance(ld_audit.epsilon_op, MissingSentinel):
                ld_infl = float(min(5.0, 0.50 + float(ld_audit.epsilon_op)))
            elif not isinstance(ld_audit.kriging_mismatch, MissingSentinel):
                ld_infl = float(min(5.0, max(0.50, 0.25 * float(ld_audit.kriging_mismatch))))
            else:
                ld_infl = 0.50
        return z_joint, R_joint, prior_vars, valid_mask, ld_infl, ld_audit, design_audit

    def run_genome_wide(self, blocks: Sequence[LDBlockInput]) -> List[BlockFineMapResult]:
        """Execute BH Level-1 screen, unshrunk TWAS Z, optional genome-wide group-prior EM, and EB SuSiE-RSS."""
        if not blocks:
            return []
        block_ids = [b.block_id for b in blocks]
        if len(set(block_ids)) != len(block_ids):
            raise ValueError("Duplicate block_id entries detected in blocks.")

        L_total = len(blocks)
        screen_meta: List[Tuple[LDBlockInput, float, float, float, np.ndarray]] = []
        all_gene_p_entries: List[Tuple[int, str, float]] = []
        block_twas: List[Tuple[Dict[str, MaybeFloat], Dict[str, MaybeFloat], Dict[str, MaybeFloat], np.ndarray]] = []

        for idx_b, blk in enumerate(blocks):
            m_eff, screen_p, kl_tail, eigvals = self.screen_block_level1(blk)
            g_z, g_p, g_eps, omega = self._compute_unshrunk_twas_z(blk, eigvals)
            block_twas.append((g_z, g_p, g_eps, omega))
            for g, pv in g_p.items():
                if not isinstance(pv, MissingSentinel):
                    all_gene_p_entries.append((idx_b, g, float(pv)))
            screen_meta.append((blk, m_eff, screen_p, kl_tail, eigvals))

        # S3 fix: Benjamini-Hochberg Level-1 screen across all L blocks
        p_blocks = np.array([m[2] for m in screen_meta], dtype=float)
        q_blocks, surv_mask = _bh_adjust(p_blocks, self.alpha_level1)
        n_survived = int(np.sum(surv_mask))

        # Genome-wide BH FDR across all valid genes
        gw_bh_map: Dict[Tuple[int, str], bool] = {}
        if all_gene_p_entries:
            p_arr = np.array([x[2] for x in all_gene_p_entries], dtype=float)
            _, rej = _bh_adjust(p_arr, self.alpha_level2)
            for (ib, g, _), r in zip(all_gene_p_entries, rej):
                gw_bh_map[(ib, g)] = bool(r)

        alpha2_sel = self.alpha_level2 * (max(n_survived, 1) / L_total)

        # Prepare surviving blocks for optional Empirical-Bayes group-prior heuristic
        prepared: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, object, JointDesignAudit]] = {}
        for idx_b, (blk, _, _, _, eigvals) in enumerate(screen_meta):
            if surv_mask[idx_b]:
                prepared[idx_b] = self._prepare_block_joint(blk, eigvals)

        # TWAS-016: Convergence-checked group-prior estimation over valid (non-missing) features only
        pi_gene_est: Optional[float] = None
        pi_snp_est: Optional[float] = None
        group_prior_fit: Optional[GroupPriorFit] = None
        if self.use_group_prior_em and len(prepared) >= 2:
            tot_genes = sum(int(np.sum(prepared[ib][3])) for ib in prepared)
            tot_snps = sum(len(screen_meta[ib][0].z_gwas) for ib in prepared)
            m_avg = max(float(tot_genes + tot_snps) / len(prepared), 1.0)
            pi_g = 1.0 / m_avg
            pi_s = 1.0 / m_avg
            obj_trace: List[float] = []
            em_conv = False
            em_iters = 0
            for em_it in range(1, 16):
                em_iters = em_it
                prev_pg, prev_ps = pi_g, pi_s
                sum_pip_g = 0.0
                sum_pip_s = 0.0
                tot_lse = 0.0
                for ib, (zj, Rj, pv, vmask, ldi, _, _) in prepared.items():
                    ng = int(np.sum(vmask))
                    ns = len(screen_meta[ib][0].z_gwas)
                    log_w = np.concatenate([
                        np.full(ng, np.log(max(pi_g, 1e-6)), dtype=float),
                        np.full(ns, np.log(max(pi_s, 1e-6)), dtype=float),
                    ])
                    pips_em, _, _, _, tr_em = self._fit_joint_susie_rss(zj, Rj, pv, log_w, ldi)
                    sum_pip_g += float(np.sum(pips_em[:ng]))
                    sum_pip_s += float(np.sum(pips_em[ng:]))
                    if tr_em:
                        tot_lse += float(tr_em[-1])
                obj_trace.append(round(tot_lse, 6))
                pi_g = float(np.clip((sum_pip_g + 0.5) / (max(tot_genes, 1) + 1.0), 1e-4, 0.25))
                pi_s = float(np.clip((sum_pip_s + 0.5) / (max(tot_snps, 1) + 1.0), 1e-4, 0.25))
                if max(abs(pi_g - prev_pg), abs(pi_s - prev_ps)) < 1e-4:
                    em_conv = True
                    break
            pi_gene_est = pi_g
            pi_snp_est = pi_s
            group_prior_fit = GroupPriorFit(
                pi_gene=pi_g,
                pi_snp=pi_s,
                n_training_blocks=len(prepared),
                n_screened_blocks=len(prepared),
                iterations=em_iters,
                converged=em_conv,
                objective_trace=tuple(obj_trace),
                initialization="symmetric_uniform_1_over_m_avg",
                estimation_scope="screened_blocks_empirical_prior_heuristic",
            )

        results: List[BlockFineMapResult] = []
        for idx_b, (blk, m_eff, screen_p, kl_tail, eigvals) in enumerate(screen_meta):
            g_z, g_p, g_eps, omega = block_twas[idx_b]
            gw_pass = {g: gw_bh_map.get((idx_b, g), None) for g in blk.gene_ids}
            survived = bool(surv_mask[idx_b])
            screen_q = float(q_blocks[idx_b])

            if not survived:
                na_pip = MissingSentinel(MissingReason.NOT_EVALUATED, f"Block {blk.block_id} screened out at Level 1")
                na_eps = MissingSentinel(MissingReason.NOT_EVALUATED, f"Block {blk.block_id} LD audit not run")
                na_tap = MissingSentinel(MissingReason.NOT_EVALUATED, "screened out")
                results.append(
                    BlockFineMapResult(
                        block_id=blk.block_id,
                        status="SCREENED_OUT",
                        survived_tower_cut=False,
                        m_eff=m_eff,
                        block_screen_p=screen_p,
                        block_screen_q=screen_q,
                        kl_chernoff_tail=kl_tail,
                        selective_fdr_alpha=alpha2_sel,
                        gene_pips={g: na_pip for g in blk.gene_ids},
                        gene_zscores=g_z,
                        gene_pvals=g_p,
                        gene_eps_g=g_eps,
                        gene_selective_bh_pass={g: False for g in blk.gene_ids},
                        gene_gw_bh_pass=gw_pass,
                        max_snp_pip=na_pip,
                        credible_set_genes=[],
                        credible_sets=[],
                        ld_variance_inflation_applied=False,
                        ld_epsilon_op=na_eps,
                        ld_audit_mode="NOT_EVALUATED",
                        ld_mismatch_type="NOT_EVALUATED",
                        ld_inflation_factor=0.0,
                        tap_max_eig=na_tap,
                        glassy_ld_jamming=None,
                        converged=None,
                        n_iter=0,
                        ser_loglik_sum_trace=[],
                        pi_gene_used=None,
                        pi_snp_used=None,
                        gene_ld_omega=omega,
                        gene_order=list(blk.gene_ids),
                        rubric=DocumentaryRubric(
                            claim_scope=f"Level-1 BH block screen ({blk.block_id})",
                            assumptions="Cauchy-combined (Li-Ji, ACAT) block screen adjusted by BH across L blocks.",
                            failure_mode="Screened-out block is not fine-mapped; PIPs emit NOT_EVALUATED.",
                            evidence_tier="SCREENED_OUT",
                        ),
                    )
                )
                continue

            # Diagnostic within-block Benjamini-Bogomolov BH at alpha2_sel = q * |S| / L
            valid_g = [g for g in blk.gene_ids if not isinstance(g_p[g], MissingSentinel)]
            sel_bh_pass: Dict[str, Optional[bool]] = {g: None for g in blk.gene_ids}
            if valid_g:
                pv_blk = np.array([float(g_p[g]) for g in valid_g], dtype=float)  # type: ignore[arg-type]
                _, rej_blk = _bh_adjust(pv_blk, alpha2_sel)
                for g, r in zip(valid_g, rej_blk):
                    sel_bh_pass[g] = bool(r)

            z_joint, R_joint, prior_vars, valid_mask, ld_infl, ld_audit, design_audit = prepared[idx_b]
            valid_gene_ids = [g for j, g in enumerate(blk.gene_ids) if valid_mask[j]]
            n_genes = len(valid_gene_ids)
            n_snps = len(blk.z_gwas)
            m_tot = n_genes + n_snps

            if pi_gene_est is not None and pi_snp_est is not None:
                log_prior_w = np.concatenate([
                    np.full(n_genes, np.log(pi_gene_est), dtype=float),
                    np.full(n_snps, np.log(pi_snp_est), dtype=float),
                ])
                pg_used, ps_used = pi_gene_est, pi_snp_est
            else:
                uni = 1.0 / max(float(m_tot), 1.0)
                log_prior_w = np.full(m_tot, np.log(uni), dtype=float)
                pg_used, ps_used = uni, uni

            pips, alpha_mat, converged, n_iter, ser_trace = self._fit_joint_susie_rss(
                z_joint, R_joint, prior_vars, log_prior_w, ld_infl
            )

            # Advisory TAP Onsager stability spectral radius: lambda_max((R_off^2) * outer(v, v))
            pip_var = np.maximum(pips * (1.0 - pips), 0.0)
            R_off = R_joint - np.diag(np.diag(R_joint))
            tap_mat = (R_off ** 2) * np.outer(pip_var, pip_var)
            tap_max_eig = float(np.max(np.abs(np.linalg.eigvalsh(0.5 * (tap_mat + tap_mat.T)))))
            glassy_jam = bool(tap_max_eig >= 1.0)

            gene_pips: Dict[str, MaybeFloat] = {}
            valid_cursor = 0
            for j, g in enumerate(blk.gene_ids):
                if not valid_mask[j]:
                    gene_pips[g] = MissingSentinel(MissingReason.WEIGHT_FIT_FAILED, f"{g} excluded from joint model (unfitted or zero-norm weight)")
                else:
                    gene_pips[g] = float(pips[valid_cursor])
                    valid_cursor += 1

            max_snp_pip: MaybeFloat = (
                float(np.max(pips[n_genes:]))
                if n_snps > 0
                else MissingSentinel(MissingReason.NOT_EVALUATED, "n_snps == 0")
            )
            max_gene_pip: MaybeFloat = (
                float(np.max(pips[:n_genes]))
                if n_genes > 0
                else MissingSentinel(MissingReason.NOT_EVALUATED, "n_valid_genes == 0")
            )
            gene_mass = float(np.sum(pips[:n_genes])) if n_genes > 0 else 0.0
            snp_mass = float(np.sum(pips[n_genes:])) if n_snps > 0 else 0.0
            max_gs_corr: MaybeFloat = (
                float(np.max(np.abs(R_joint[:n_genes, n_genes:])))
                if (n_genes > 0 and n_snps > 0)
                else MissingSentinel(MissingReason.NOT_EVALUATED, "no gene-SNP pairs")
            )
            if n_genes == 0:
                amb_interp = "VARIANT_SUPPORTED" if (isinstance(max_snp_pip, float) and max_snp_pip >= 0.5) else "INSUFFICIENT_INFORMATION"
            elif isinstance(max_gene_pip, float) and isinstance(max_snp_pip, float):
                if max_gene_pip >= 0.5 and max_snp_pip >= 0.5:
                    amb_interp = "GENE_VARIANT_AMBIGUOUS"
                elif max_gene_pip >= 0.5:
                    amb_interp = "GENE_SUPPORTED"
                elif max_snp_pip >= 0.5:
                    amb_interp = "VARIANT_SUPPORTED"
                else:
                    amb_interp = "INSUFFICIENT_INFORMATION"
            else:
                amb_interp = "INSUFFICIENT_INFORMATION"
            amb_report = GeneSNPAmbiguityReport(
                gene_posterior_mass=gene_mass,
                snp_posterior_mass=snp_mass,
                max_gene_pip=max_gene_pip,
                max_snp_pip=max_snp_pip,
                max_gene_snp_abs_corr=max_gs_corr,
                interpretation=amb_interp,
            )

            cs_list, rej_cs_list = self._extract_credible_sets(
                alpha_mat, R_joint, valid_gene_ids, n_snps, snp_ids=blk.snp_ids
            )
            cs_genes = sorted({g for cs in cs_list for g in cs.gene_members})

            rubric = DocumentaryRubric(
                claim_scope=f"Joint gene-SNP Empirical-Bayes SuSiE-RSS ({blk.block_id})",
                assumptions="BH Level-1 screen; group-prior EM; per-effect V_l >= 0 pruning; advisory TAP check.",
                failure_mode="Bayesian PIPs are not frequentist FDR guarantees; LD mismatch triggers variance inflation.",
                evidence_tier="FINEMAPPED_BLOCK",
            )

            results.append(
                BlockFineMapResult(
                    block_id=blk.block_id,
                    status="FITTED",
                    survived_tower_cut=True,
                    m_eff=m_eff,
                    block_screen_p=screen_p,
                    block_screen_q=screen_q,
                    kl_chernoff_tail=kl_tail,
                    selective_fdr_alpha=alpha2_sel,
                    gene_pips=gene_pips,
                    gene_zscores=g_z,
                    gene_pvals=g_p,
                    gene_eps_g=g_eps,
                    gene_selective_bh_pass=sel_bh_pass,
                    gene_gw_bh_pass=gw_pass,
                    max_snp_pip=max_snp_pip,
                    credible_set_genes=cs_genes,
                    credible_sets=cs_list,
                    ld_variance_inflation_applied=bool(ld_audit.use_variance_inflation),
                    ld_epsilon_op=ld_audit.epsilon_op,
                    ld_audit_mode=str(ld_audit.audit_mode),
                    ld_mismatch_type=str(ld_audit.mismatch_type),
                    ld_inflation_factor=ld_infl,
                    tap_max_eig=tap_max_eig,
                    glassy_ld_jamming=glassy_jam,
                    converged=converged,
                    n_iter=n_iter,
                    ser_loglik_sum_trace=ser_trace,
                    pi_gene_used=pg_used,
                    pi_snp_used=ps_used,
                    gene_ld_omega=omega,
                    gene_order=list(blk.gene_ids),
                    rubric=rubric,
                    ld_kriging_mismatch=ld_audit.kriging_mismatch,
                    ld_kriging_outliers=list(ld_audit.kriging_outlier_indices),
                    joint_design_audit=design_audit,
                    ambiguity_report=amb_report,
                    group_prior_fit=group_prior_fit,
                    rejected_credible_sets=rej_cs_list,
                )
            )
        return results


def fit_low_rank_susie_rss(
    z_gwas: np.ndarray,
    X_units: np.ndarray,
    L: int = 5,
    prior_var: float = 1.0,
    ld_inflation_factor: float = 0.0,
    estimate_prior_variance: bool = True,
    cs_coverage: float = 0.95,
    cs_min_purity: float = 0.50,
    max_iter: int = 60,
    tol: float = 1e-4,
) -> Dict[str, object]:
    """O(m * n_ref) low-rank factorized SuSiE-RSS avoiding dense O(m^2)/O(m^3) LD matrices.

    `X_units` has shape (n_ref, m) with unit-norm columns so R = X_units^T X_units.
    Computes R @ b = X_units^T (X_units @ b) in O(m * n_ref) and evaluates CS purity
    only on credible-set members (`X_cs^T X_cs`).
    """
    z = np.asarray(z_gwas, dtype=float)
    Xu = np.asarray(X_units, dtype=float)
    if z.ndim != 1 or Xu.ndim != 2 or Xu.shape[1] != z.size:
        raise ValueError("fit_low_rank_susie_rss requires 1D z_gwas and (n_ref, m) X_units.")
    m = z.size
    if m == 0 or not np.all(np.isfinite(z)):
        raise ValueError("z_gwas must be non-empty and finite.")
    L_eff = min(int(L), m)
    alpha = np.zeros((L_eff, m), dtype=float)
    mu = np.zeros((L_eff, m), dtype=float)
    var_scale = 1.0 + max(float(ld_inflation_factor), 0.0)
    effect_scales = np.ones(L_eff, dtype=float)

    null_weight = 0.5
    log_prior_w = np.full(m, math.log(max((1.0 - null_weight) / float(m), 1e-300)), dtype=float)
    log_pi_null = math.log(null_weight)

    converged = False
    n_iter = 0
    prev_obj = -float("inf")
    b_total = np.zeros(m, dtype=float)
    Xb_total = np.zeros(Xu.shape[0], dtype=float)

    for it in range(1, int(max_iter) + 1):
        n_iter = it
        alpha_prev = alpha.copy()
        sum_lse = 0.0
        for l in range(L_eff):
            b_l_old = alpha[l] * mu[l]
            b_total = b_total - b_l_old
            Xb_total = Xb_total - (Xu @ b_l_old)
            z_res = z - (Xu.T @ Xb_total)

            if effect_scales[l] <= 0.0:
                alpha[l] = 0.0
                mu[l] = 0.0
                continue

            v_j = max(float(prior_var) * effect_scales[l], 1e-4)
            post_var = 1.0 / (1.0 / var_scale + 1.0 / v_j)
            post_mean = (post_var / var_scale) * z_res
            lbf = 0.5 * (math.log(post_var / v_j) + (post_mean ** 2) / max(post_var, 1e-12))
            log_num = lbf + log_prior_w
            lmax = max(float(np.max(log_num)), log_pi_null)
            w_feat = np.exp(log_num - lmax)
            w_null = math.exp(log_pi_null - lmax)
            denom = float(np.sum(w_feat)) + w_null
            ser_lse = lmax + math.log(max(denom, 1e-300))

            if estimate_prior_variance and it >= 2 and ser_lse <= 1e-3:
                effect_scales[l] = 0.0
                alpha[l] = 0.0
                mu[l] = 0.0
                continue

            alpha[l] = w_feat / max(denom, 1e-300)
            mu[l] = post_mean
            b_l_new = alpha[l] * mu[l]
            b_total = b_total + b_l_new
            Xb_total = Xb_total + (Xu @ b_l_new)
            sum_lse += ser_lse

            if estimate_prior_variance:
                em_ratio = float(np.sum(alpha[l] * (post_mean ** 2 + post_var) / max(float(prior_var), 1e-4)))
                mass = float(np.sum(alpha[l]))
                if mass > 0.05:
                    effect_scales[l] = float(np.clip(em_ratio / mass, 0.05, 25.0))

        max_da = float(np.max(np.abs(alpha - alpha_prev)))
        if it > 1 and (abs(sum_lse - prev_obj) < tol and max_da < tol):
            converged = True
            break
        prev_obj = sum_lse

    pips = np.clip(1.0 - np.prod(1.0 - alpha, axis=0), 0.0, 1.0)
    # Extract purity-filtered CS using CS-only Xu submatrix
    credible_sets: List[Dict[str, object]] = []
    seen = set()
    for l in range(L_eff):
        row = alpha[l]
        if float(np.sum(row)) < cs_coverage:
            continue
        order = np.argsort(row)[::-1]
        cumsum = np.cumsum(row[order])
        k_cut = min(int(np.searchsorted(cumsum, cs_coverage) + 1), m)
        members = order[:k_cut]
        X_sub = Xu[:, members]
        sub_R = np.abs(X_sub.T @ X_sub)
        purity = float(np.min(sub_R)) if sub_R.size > 0 else 0.0
        if purity < cs_min_purity:
            continue
        key = tuple(sorted(int(i) for i in members))
        if key in seen:
            continue
        seen.add(key)
        credible_sets.append({
            "cs_id": len(credible_sets) + 1,
            "indices": [int(i) for i in members],
            "size": int(len(members)),
            "posterior_mass": float(np.sum(row[members])),
            "purity_min_abs_r": purity,
        })

    return {
        "pips": pips,
        "alpha": alpha,
        "credible_sets": credible_sets,
        "converged": converged,
        "n_iter": n_iter,
    }


def susie_rss_eb_multi_ancestry(
    z_by_pop: Dict[str, np.ndarray],
    R_by_pop: Dict[str, np.ndarray],
    snps: Sequence[str],
    *,
    L: int = 3,
    prior_grid: Sequence[float] = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0),
    elbo_tol: float = 1e-4,
    min_logbf: float = 2.0,
    max_iter: int = 50,
) -> Dict[str, Any]:
    """Multi-ancestry Empirical-Bayes SuSiE-RSS with ELBO convergence, null-CS guard & Cochran Q het (Study 086SvE v4.0)."""
    from scipy import stats as _st
    pops = [p for p in z_by_pop if p in R_by_pop]
    p = len(snps)
    if not pops or p < 2:
        return {"pips": np.zeros(p), "n_cs": 0, "n_pruned_null": L, "converged": False, "n_iters": 0, "max_logbf": 0.0, "het_p": [], "bar_increment": BAR_INCREMENT}
    Zs = {pop: np.asarray(z_by_pop[pop], dtype=np.float64) for pop in pops}
    Rs = {pop: np.asarray(R_by_pop[pop], dtype=np.float64) for pop in pops}
    alpha = np.full((L, p), 1.0 / p, dtype=np.float64)
    mu = {pop: np.zeros((L, p), dtype=np.float64) for pop in pops}
    log_bfs = np.zeros(L, dtype=np.float64)
    prev_elbo = -math.inf
    converged = False
    n_iters = 0

    for it in range(1, max_iter + 1):
        n_iters = it
        elbo_it = 0.0
        for l_i in range(L):
            best_lml = -math.inf
            best_alpha = np.full(p, 1.0 / p)
            best_mu: Dict[str, np.ndarray] = {}
            for s0 in prior_grid:
                lbf_sum = np.zeros(p, dtype=np.float64)
                mu_cand: Dict[str, np.ndarray] = {}
                for pop in pops:
                    pred_other = np.zeros(p, dtype=np.float64)
                    for k_i in range(L):
                        if k_i != l_i:
                            pred_other += Rs[pop] @ (alpha[k_i] * mu[pop][k_i])
                    r_l = Zs[pop] - pred_other
                    lbf_p = 0.5 * (-math.log(1.0 + s0) + (s0 / (1.0 + s0)) * np.square(r_l))
                    lbf_sum += lbf_p
                    mu_cand[pop] = (s0 / (1.0 + s0)) * r_l
                m_bf = float(np.max(lbf_sum))
                lml = m_bf + math.log(float(np.mean(np.exp(lbf_sum - m_bf))))
                if lml > best_lml:
                    best_lml = lml
                    w = np.exp(lbf_sum - m_bf)
                    best_alpha = w / float(np.sum(w))
                    best_mu = mu_cand
            alpha[l_i] = best_alpha
            for pop in pops:
                mu[pop][l_i] = best_mu[pop]
            log_bfs[l_i] = best_lml
            elbo_it += best_lml
        if abs(elbo_it - prev_elbo) < elbo_tol:
            converged = True
            break
        prev_elbo = elbo_it

    kept = [l_i for l_i in range(L) if float(log_bfs[l_i]) >= min_logbf]
    pips = 1.0 - np.prod(1.0 - alpha[kept], axis=0) if kept else np.zeros(p, dtype=np.float64)
    cs_list = []
    for l_i in kept:
        order = np.argsort(alpha[l_i])[::-1]
        cs_idx, cum = [], 0.0
        for idx in order:
            cs_idx.append(int(idx))
            cum += float(alpha[l_i, idx])
            if cum >= 0.95:
                break
        cs_list.append([str(snps[i]) for i in cs_idx])

    # Cross-ancestry Cochran Q heterogeneity per SNP when >= 2 populations
    het_p: List[float] = []
    if len(pops) >= 2:
        mat = np.vstack([Zs[pop] for pop in pops])
        mean_z = np.mean(mat, axis=0)
        q_stat = np.sum(np.square(mat - mean_z[None, :]), axis=0)
        het_p = [float(_st.chi2.sf(float(q), df=len(pops) - 1)) for q in q_stat]

    return {
        "pips": np.round(pips, 6),
        "credible_sets": cs_list,
        "n_cs": len(cs_list),
        "n_pruned_null": int(L - len(kept)),
        "max_logbf": round(float(np.max(log_bfs)), 4) if log_bfs.size else 0.0,
        "converged": converged,
        "n_iters": n_iters,
        "het_p": het_p,
        "bar_increment": BAR_INCREMENT,
    }


def conditional_pathway_drop_block(
    gene_z: Dict[str, float],
    pathway_genes: Sequence[str],
    block_genes: Sequence[str],
    *,
    min_logo_abs_z: float = 2.0,
) -> Dict[str, Any]:
    """Conditional pathway unmasking after dropping a dense-LD block + LOGO jackknife (Study 086SvE v4.0)."""
    from scipy import stats as _st
    blk_set = {str(g).upper() for g in block_genes}
    all_pw = [str(g).upper() for g in pathway_genes if str(g).upper() in gene_z and math.isfinite(float(gene_z[str(g).upper()]))]
    rem_pw = [g for g in all_pw if g not in blk_set]
    if len(all_pw) < 3 or len(rem_pw) < 3:
        miss = MissingSentinel(MissingReason.LOW_COVERAGE, "insufficient_pathway_genes")
        return {"n_full": len(all_pw), "n_no_block": len(rem_pw), "z_full": miss, "z_no_block": miss, "p_no_block": miss, "logo_worst_z": miss, "logo_top_driver": None, "logo_polygenic_pass": False, "unmasking_class": "INSUFFICIENT_GENES", "bar_increment": BAR_INCREMENT}
    v_full = np.array([float(gene_z[g]) for g in all_pw], dtype=np.float64)
    v_rem = np.array([float(gene_z[g]) for g in rem_pw], dtype=np.float64)
    z_full = float(np.sum(v_full) / math.sqrt(v_full.size))
    z_rem = float(np.sum(v_rem) / math.sqrt(v_rem.size))
    p_rem = float(2.0 * _st.norm.sf(abs(z_rem)))
    logo_zs = [(rem_pw[k], float(np.sum(np.delete(v_rem, k)) / math.sqrt(v_rem.size - 1))) for k in range(v_rem.size)]
    top_drv, worst_z = min(logo_zs, key=lambda kv: abs(kv[1]))
    logo_pass = bool(abs(worst_z) >= min_logo_abs_z and (z_rem * worst_z > 0.0))
    if abs(z_full) < 2.0 and abs(z_rem) >= 2.0 and logo_pass:
        u_cls = "UNMASKED_EXTRA_BLOCK"
    elif abs(z_full) >= 2.0 and abs(z_rem) >= 2.0 and logo_pass:
        u_cls = "POLYGENIC_SURVIVED"
    elif abs(z_full) >= 2.0 and abs(z_rem) < 2.0:
        u_cls = "BLOCK_DRIVEN"
    else:
        u_cls = "NULL_OR_SINGLE_GENE"
    return {
        "n_full": len(all_pw),
        "n_no_block": len(rem_pw),
        "z_full": round(z_full, 4),
        "z_no_block": round(z_rem, 4),
        "p_no_block": p_rem,
        "logo_worst_z": round(worst_z, 4),
        "logo_top_driver": top_drv,
        "logo_polygenic_pass": logo_pass,
        "unmasking_class": u_cls,
        "bar_increment": BAR_INCREMENT,
    }
