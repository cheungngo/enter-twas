"""Enter-TWAS v1.5.0: Auditable, Zero-Imputation Multi-Omic TWAS Framework.

Runs cleanly standalone (zero unhosted PyPI dependencies) and automatically wires onto
`enter-core>=0.2.0` when installed. Experimental diagnostics (BHV CAT(0) curvature,
TAP spin-glass jamming) are quarantined in `enter_twas.experimental` (ADR-005).
"""

from __future__ import annotations

from ._compat import (
    ENTER_CORE_VERSION,
    ENTER_CORE_WIRED,
    block_diagonal_r_paving,
    chebyshev_spectral_screen,
    cutoff_stability_certificate,
    finite_sample_op_bound,
    kl_chernoff_sequential_pvalue,
    moment_quotient_outlier_screen,
    relative_sign_cancellation_audit,
    seesaw_coloc_power_budget,
)
from .ast_guard import audit_package_ast, scan_file_for_silent_coercions
from .cascade import BackwardIntertwinerCascade, CascadeResult, PooledConeResult
from .cat0 import CrossAncestryResult, deattenuated_corr
from .finemap import BlockFineMapResult, CredibleSet, TowerCutJointSuSiE, fit_low_rank_susie_rss
from .smr_coloc import SMRColocResult, classify_smr_coloc_tier, compute_coloc_abf, compute_smr_heidi_sparse
from .genesets import GeneSetEngine, GeneSetRecord
from .io import (
    check_deletion_trace_overlap,
    check_sample_complexity,
    harmonise_alleles,
    harmonize_alleles,
    harmonize_weights,
    load_fusion_weights,
    load_gwas_sumstats,
    load_ld_matrix,
    load_predictdb_weights,
    load_s2o_priors,
)
from .ld_audit import (
    FramePerturbLDMonitor,
    LDAuditResult,
    cauchy_acat,
    detect_allele_swapped_snps,
    liji_effective_tests,
    twas_ld_sensitivity,
)
from .ledger import DualLedgerExporter, LedgerRecord, atomic_write_text
from .pipeline import EnterTWASPipeline, PipelineOutput
from .types import (
    BAR_INCREMENT,
    EPISTEMIC_LOCK_STATEMENT,
    BiologicalCone,
    DocumentaryRubric,
    H3ClinicalEvidence,
    LDBlockInput,
    LedgerTier,
    MaybeFloat,
    MissingReason,
    MissingSentinel,
    RunConfig,
    SentinelArray,
    TypedEffect,
    is_missing,
    lift,
)
from .weights import (
    CutoffCertificate,
    HuberVoronoiWeightFitter,
    WeightFitResult,
    clipped_voronoi_weights,
    cutoff_residual_sweep_refit,
    robust_mad_scale,
    score_l1000_reversal,
)

__version__ = "1.5.0"

ENTER_CORE_COMPAT = {
    "version": __version__,
    "enter_core_version": ENTER_CORE_VERSION,
    "enter_core_wired": ENTER_CORE_WIRED,
    "l1000_sign_conventions": ("legacy_positive", "adr003_negative"),
    "acat_exact_logp": True,
    "experimental_quarantined": True,
    "bar_increment": BAR_INCREMENT,
}

__all__ = [
    "__version__",
    "ENTER_CORE_VERSION",
    "ENTER_CORE_WIRED",
    "ENTER_CORE_COMPAT",
    "BAR_INCREMENT",
    "EPISTEMIC_LOCK_STATEMENT",
    "BiologicalCone",
    "DocumentaryRubric",
    "H3ClinicalEvidence",
    "LDBlockInput",
    "LedgerTier",
    "MaybeFloat",
    "MissingReason",
    "MissingSentinel",
    "RunConfig",
    "SentinelArray",
    "TypedEffect",
    "is_missing",
    "lift",
    "audit_package_ast",
    "scan_file_for_silent_coercions",
    "CutoffCertificate",
    "HuberVoronoiWeightFitter",
    "WeightFitResult",
    "clipped_voronoi_weights",
    "cutoff_residual_sweep_refit",
    "robust_mad_scale",
    "score_l1000_reversal",
    "FramePerturbLDMonitor",
    "LDAuditResult",
    "cauchy_acat",
    "detect_allele_swapped_snps",
    "liji_effective_tests",
    "twas_ld_sensitivity",
    "BackwardIntertwinerCascade",
    "CascadeResult",
    "PooledConeResult",
    "BlockFineMapResult",
    "CredibleSet",
    "TowerCutJointSuSiE",
    "fit_low_rank_susie_rss",
    "SMRColocResult",
    "compute_coloc_abf",
    "compute_smr_heidi_sparse",
    "classify_smr_coloc_tier",
    "CrossAncestryResult",
    "deattenuated_corr",
    "GeneSetEngine",
    "GeneSetRecord",
    "DualLedgerExporter",
    "LedgerRecord",
    "atomic_write_text",
    "EnterTWASPipeline",
    "PipelineOutput",
    "check_deletion_trace_overlap",
    "check_sample_complexity",
    "harmonise_alleles",
    "harmonize_alleles",
    "harmonize_weights",
    "load_fusion_weights",
    "load_gwas_sumstats",
    "load_ld_matrix",
    "load_predictdb_weights",
    "load_s2o_priors",
    "block_diagonal_r_paving",
    "chebyshev_spectral_screen",
    "cutoff_stability_certificate",
    "finite_sample_op_bound",
    "kl_chernoff_sequential_pvalue",
    "moment_quotient_outlier_screen",
    "relative_sign_cancellation_audit",
    "seesaw_coloc_power_budget",
]
