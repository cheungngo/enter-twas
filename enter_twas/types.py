"""Core runtime invariants, strict MissingSentinel, ontology cones, typed artifacts, and RunConfig for Enter-TWAS v2.0.0."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Final, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Standing Runtime Invariant: Association != Fine-Mapped Colocalization != Clinical Efficacy
BAR_INCREMENT: Final[int] = 0
EPISTEMIC_LOCK_STATEMENT: Final[str] = (
    "BAR_INCREMENT = 0: Statistical calibration, Huber-Voronoi outlier resistance, "
    "Tower-Cut fine-mapping, and monotone Pos-Split cone auditability never promote "
    "observational H1 associations into H2 fine-mapped colocalization or H3 clinical "
    "efficacy without passing strict prespecified runtime gates."
)


class MissingReason(str, Enum):
    MISSING_INSTRUMENT = "MISSING_INSTRUMENT"
    PALINDROMIC_DROPPED = "PALINDROMIC_DROPPED"
    WEIGHT_FIT_FAILED = "WEIGHT_FIT_FAILED"
    NOT_EVALUATED = "NOT_EVALUATED"
    UNMEASURED_LAYER = "UNMEASURED_LAYER"
    LD_MISMATCH_QUARANTINED = "LD_MISMATCH_QUARANTINED"
    CONE_DISCORDANCE = "CONE_DISCORDANCE"
    UNDERPOWERED_REFERENCE = "UNDERPOWERED_REFERENCE"
    DELETION_TRACE_FAILURE = "DELETION_TRACE_FAILURE"
    GLASSY_LD_JAMMING = "GLASSY_LD_JAMMING"
    CAPACITY_REFUSAL = "CAPACITY_REFUSAL"
    DEGENERATE_GEOMETRY = "DEGENERATE_GEOMETRY"
    INVALID_INPUT = "INVALID_INPUT"
    LOW_COVERAGE = "LOW_COVERAGE"
    CONE_DISCORDANT = "CONE_DISCORDANCE"
    # Harmonized cross-repo members (cgr-enter / enter-core parity)
    INSUFFICIENT_INSTRUMENTS = "INSUFFICIENT_INSTRUMENTS"
    UNDERPOWERED_HEIDI = "UNDERPOWERED_HEIDI"
    NOT_PROFILED = "NOT_PROFILED"
    UNINSTRUMENTED = "UNINSTRUMENTED"
    PENDING_EXTERNAL = "PENDING_EXTERNAL"
    LD_UNRESOLVED = "LD_UNRESOLVED"
    QC_FAIL = "QC_FAIL"
    NOT_COMPUTED = "NOT_COMPUTED"
    PSEUDOREPLICATION = "PSEUDOREPLICATION"
    DIVISION_BY_ZERO = "DIVISION_BY_ZERO"
    # v2.0.0 scientific missingness reasons
    JOINT_BACKEND_UNAVAILABLE = "JOINT_BACKEND_UNAVAILABLE"
    INSUFFICIENT_DISCOVERY_GENES = "INSUFFICIENT_DISCOVERY_GENES"
    INSUFFICIENT_NONANCHOR_GENES = "INSUFFICIENT_NONANCHOR_GENES"
    INVALID_GENE_COVARIANCE = "INVALID_GENE_COVARIANCE"
    UNVERIFIED_SAMPLE_INDEPENDENCE = "UNVERIFIED_SAMPLE_INDEPENDENCE"
    MONOMORPHIC_VARIANT = "MONOMORPHIC_VARIANT"
    EXTERNAL_PREDICTIVITY_REQUIRED = "EXTERNAL_PREDICTIVITY_REQUIRED"
    # v3.0.0 ENTER-SIS 2.0 scientific missingness reasons
    NO_INSTRUMENT_MEETS_SELECTION_POLICY = "NO_INSTRUMENT_MEETS_SELECTION_POLICY"
    PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT = "PREDICTION_WEIGHT_IS_NOT_EQTL_EFFECT"
    SYNTHETIC_UNCERTAINTY_REJECTED = "SYNTHETIC_UNCERTAINTY_REJECTED"
    NOT_APPLICABLE_SINGLE_IV = "NOT_APPLICABLE_SINGLE_IV"
    UNIDENTIFIABLE_MODEL = "UNIDENTIFIABLE_MODEL"
    MISSING_GENOTYPE_VARIANCE_SCALING = "MISSING_GENOTYPE_VARIANCE_SCALING"


class FitStatus(str, Enum):
    """Explicit fine-mapping fit status separating convergence from screening/failures."""

    SCREENED_OUT = "screened_out"
    FITTED_CONVERGED = "fitted_converged"
    FITTED_NONCONVERGED = "fitted_nonconverged"
    INVALID_INPUT = "invalid_input"
    NUMERICAL_FAILURE = "numerical_failure"
    INSUFFICIENT_DATA = "insufficient_data"
    NOT_EVALUATED = "not_evaluated"


class WeightMethod(str, Enum):
    """Distinct statistical weight-estimation method identities."""

    HUBER_VORONOI_INDIVIDUAL = "huber_voronoi_individual"
    ELASTIC_NET_INDIVIDUAL = "elastic_net_individual"
    SUMMARY_FISTA = "summary_fista"
    EXTERNAL_PRETRAINED = "external_pretrained"
    EXPERIMENTAL = "experimental"


class StrengthMetric(str, Enum):
    """Named instrument-strength / predictivity metric identity (never conflated)."""

    SINGLE_VARIANT_Z2 = "single_variant_z2"
    CLASSICAL_F = "classical_f"
    CV_PEARSON_R2 = "cv_pearson_r2"
    CV_SIGNED_SPEARMAN_R2 = "cv_signed_spearman_r2"
    CV_F_PROXY = "cv_f_proxy"
    EXTERNAL_R2 = "external_r2"
    UNAVAILABLE = "unavailable"


class BackendStatus(str, Enum):
    """Explicit status for optional backend execution (never conflated with missing deps)."""

    AVAILABLE = "available"
    NOT_INSTALLED = "not_installed"
    INCOMPATIBLE = "incompatible"
    INPUT_INVALID = "input_invalid"
    COMPUTATION_FAILED = "computation_failed"
    SUCCESS = "success"


class MultiBlockGenePolicy(str, Enum):
    """Prespecified policy for resolving genes appearing in multiple LD blocks."""

    PRIMARY_MODEL = "primary_model"
    PREDECLARED_BLOCK = "predeclared_block"
    CORRELATION_AWARE_COMBINATION = "correlation_aware_combination"
    MULTIPLE_TEST_ADJUSTED = "multiple_test_adjusted"
    EXPLORATORY_MAX_ABS = "exploratory_max_abs"


class ValidationLevel(str, Enum):
    """Explicit independence taxonomy for held-out / LOGO / replication validation."""

    GENE_HELD_OUT = "GENE_HELD_OUT"
    BLOCK_HELD_OUT = "BLOCK_HELD_OUT"
    TISSUE_HELD_OUT = "TISSUE_HELD_OUT"
    COHORT_HELD_OUT = "COHORT_HELD_OUT"
    EXTERNAL_REPLICATION = "EXTERNAL_REPLICATION"
    DEPENDENCE_UNKNOWN = "DEPENDENCE_UNKNOWN"


class MissingSentinel:
    """Strict typed sentinel enforcing bot_MISS != 0.0.

    Raises TypeError on all arithmetic, numeric conversions, boolean truthiness,
    and numeric format specifiers so missing values can never silently coerce to 0.0.
    """

    __slots__ = ("reason", "detail")

    def __init__(self, reason: MissingReason = MissingReason.NOT_EVALUATED, detail: str = "") -> None:
        self.reason = reason if isinstance(reason, MissingReason) else MissingReason(str(reason))
        self.detail = str(detail)

    def _raise(self, op: str) -> Any:
        raise TypeError(
            f"Operation '{op}' forbidden on MissingSentinel({self.reason.value}: {self.detail!r}); "
            "bot_MISS != 0.0 invariant prevents silent zero coercion."
        )

    def __bool__(self) -> bool:
        raise TypeError(
            f"Truthiness test forbidden on MissingSentinel({self.reason.value}); use is_missing(x)."
        )

    def __float__(self) -> float:
        return self._raise("float()")

    def __int__(self) -> int:
        return self._raise("int()")

    def __format__(self, format_spec: str) -> str:
        if format_spec == "" or format_spec.endswith("s"):
            return format(str(self), format_spec)
        raise TypeError(
            f"Numeric format '{format_spec}' forbidden on MissingSentinel({self.reason.value}); "
            "check is_missing(x) before formatting."
        )

    def __add__(self, other: Any) -> Any: return self._raise("+")
    def __radd__(self, other: Any) -> Any: return self._raise("+")
    def __sub__(self, other: Any) -> Any: return self._raise("-")
    def __rsub__(self, other: Any) -> Any: return self._raise("-")
    def __mul__(self, other: Any) -> Any: return self._raise("*")
    def __rmul__(self, other: Any) -> Any: return self._raise("*")
    def __truediv__(self, other: Any) -> Any: return self._raise("/")
    def __rtruediv__(self, other: Any) -> Any: return self._raise("/")
    def __floordiv__(self, other: Any) -> Any: return self._raise("//")
    def __rfloordiv__(self, other: Any) -> Any: return self._raise("//")
    def __pow__(self, other: Any) -> Any: return self._raise("**")
    def __rpow__(self, other: Any) -> Any: return self._raise("**")
    def __neg__(self) -> Any: return self._raise("neg")
    def __pos__(self) -> Any: return self._raise("pos")
    def __abs__(self) -> Any: return self._raise("abs")
    def __lt__(self, other: Any) -> Any: return self._raise("<")
    def __le__(self, other: Any) -> Any: return self._raise("<=")
    def __gt__(self, other: Any) -> Any: return self._raise(">")
    def __ge__(self, other: Any) -> Any: return self._raise(">=")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, MissingSentinel):
            return self.reason == other.reason and self.detail == other.detail
        return False

    def __hash__(self) -> int:
        return hash(("MissingSentinel", self.reason.value, self.detail))

    def to_dict(self) -> Dict[str, Any]:
        return {"__missing__": True, "reason": self.reason.value, "detail": self.detail}

    def __repr__(self) -> str:
        return f"MissingSentinel({self.reason.value}, detail={self.detail!r})"

    def __str__(self) -> str:
        return f"BOT_MISS[{self.reason.value}]"


MaybeFloat = Union[float, MissingSentinel]


def is_missing(value: Any) -> bool:
    """Return True if value is MissingSentinel, None, or non-finite float."""
    if isinstance(value, MissingSentinel) or value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return not bool(np.isfinite(value))
    return False


def lift(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Deliberate sentinel-propagating helper (aligns with cgr_enter LiftedValue)."""
    for a in args:
        if isinstance(a, MissingSentinel):
            return a
    for v in kwargs.values():
        if isinstance(v, MissingSentinel):
            return v
    return fn(*args, **kwargs)


class SentinelArray:
    """1D sequence preserving MissingSentinel entries without silent NaN -> 0 casts."""

    def __init__(self, values: Sequence[Any], default_reason: MissingReason = MissingReason.NOT_EVALUATED) -> None:
        items: List[Any] = []
        for v in values:
            if isinstance(v, MissingSentinel):
                items.append(v)
            elif v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
                items.append(MissingSentinel(default_reason, "non-finite or None input"))
            else:
                items.append(float(v))
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> Any:
        return self._items[idx]

    def __iter__(self):
        return iter(self._items)

    @property
    def valid_mask(self) -> np.ndarray:
        return np.array([not isinstance(x, MissingSentinel) for x in self._items], dtype=bool)

    @property
    def coverage(self) -> float:
        return float(np.mean(self.valid_mask)) if self._items else 0.0

    def valid_values(self) -> np.ndarray:
        return np.array([float(x) for x in self._items if not isinstance(x, MissingSentinel)], dtype=float)

    def to_numpy_strict(self) -> np.ndarray:
        if not np.all(self.valid_mask):
            first = next(x for x in self._items if isinstance(x, MissingSentinel))
            raise TypeError(f"SentinelArray contains MissingSentinel ({first}); cannot cast strictly to float array.")
        return np.array([float(x) for x in self._items], dtype=float)

    def to_list(self) -> List[Any]:
        return [x.to_dict() if isinstance(x, MissingSentinel) else float(x) for x in self._items]


class LedgerTier(str, Enum):
    H0_NO_EVIDENCE = "H0"
    H1_ASSOCIATION = "H1"
    H2_FINEMAPPED = "H2_FINEMAPPED"
    H2_COLOC_ONLY = "H2_COLOC_ONLY"
    H2_FINEMAP_COLOC = "H2_FINEMAP_COLOC"
    NOT_EVALUABLE = "NOT_EVALUABLE"


def to_enter_core_genetic_tier(tier: LedgerTier) -> str:
    """Map Enter-TWAS LedgerTier onto enter-core GeneticTier names without collapsing H2 flavours."""
    mapping = {
        LedgerTier.H0_NO_EVIDENCE: "H0",
        LedgerTier.H1_ASSOCIATION: "H1",
        LedgerTier.H2_FINEMAPPED: "H2_FINEMAPPED",
        LedgerTier.H2_COLOC_ONLY: "H2_COLOC_CRITERIA_MET",
        LedgerTier.H2_FINEMAP_COLOC: "H2_COLOC_CRITERIA_MET",
        LedgerTier.NOT_EVALUABLE: "H0",
    }
    return mapping[tier]


@dataclass(frozen=True)
class DocumentaryRubric:
    """ISP-Lean 4-field structured audit metadata."""

    claim_scope: str
    assumptions: str
    failure_mode: str
    evidence_tier: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class VariantKey:
    """Canonical genome-build-qualified variant identity (rsID tracked as alias only)."""

    genome_build: str
    chromosome: str
    position: int
    reference: str
    alternate: str
    rsid: Optional[str] = None

    @property
    def canonical_id(self) -> str:
        chrom = str(self.chromosome).strip().lstrip("chr").lstrip("CHR")
        return f"{self.genome_build.strip()}:{chrom}:{int(self.position)}:{self.reference.strip().upper()}:{self.alternate.strip().upper()}"


@dataclass(frozen=True)
class WeightModel:
    """Complete provenance-bearing expression-weight model artifact."""

    model_id: str
    gene_id: str
    tissue_id: str
    variant_ids: Tuple[str, ...]
    method: WeightMethod
    coefficients: np.ndarray
    observed_mask: np.ndarray
    genome_build: str
    effect_alleles: Tuple[str, ...]
    training_sample_size: Optional[int]
    convergence_status: str
    kkt_residual: MaybeFloat
    validation_status: str
    strength_metric: StrengthMetric = StrengthMetric.UNAVAILABLE
    provenance_hash: str = ""

    def compute_hash(self) -> str:
        payload = {
            "model_id": self.model_id,
            "gene_id": self.gene_id,
            "tissue_id": self.tissue_id,
            "variant_ids": list(self.variant_ids),
            "method": self.method.value,
            "coefficients": [round(float(x), 8) for x in np.asarray(self.coefficients, dtype=float)],
            "observed_mask": [bool(x) for x in np.asarray(self.observed_mask, dtype=bool)],
            "genome_build": self.genome_build,
            "effect_alleles": list(self.effect_alleles),
            "training_sample_size": self.training_sample_size,
            "convergence_status": self.convergence_status,
            "validation_status": self.validation_status,
            "strength_metric": self.strength_metric.value,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class WeightMatrix:
    """Matrix-level missingness container separating failed weight fits from observed zeros."""

    values: np.ndarray
    gene_ids: Tuple[str, ...]
    variant_ids: Tuple[str, ...]
    fitted_gene_mask: np.ndarray
    observed_variant_mask: np.ndarray
    model_status: Mapping[str, str]
    missing_reasons: Mapping[str, MissingSentinel]

    def eligible_gene_indices(self) -> np.ndarray:
        return np.flatnonzero(np.asarray(self.fitted_gene_mask, dtype=bool))


@dataclass(frozen=True)
class LDEvidence:
    """Structured LD evidence passed to ledger gates (replaces isolated scalar forwarding)."""

    comparator_available: bool
    epsilon_operator: MaybeFloat
    epsilon_gene: MaybeFloat
    kriging_mismatch: MaybeFloat
    reference_verified: bool
    regularization_applied: bool
    eligibility: str
    diagnostic_flags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ColocEvidence:
    """Shared Enter-Coloc <-> Enter-TWAS evidence transfer contract."""

    schema_version: str
    locus_id: str
    method_id: str
    method_version: str
    backend: str
    trait_ids: Tuple[str, ...]
    variant_universe_hash: str
    pp_h0: MaybeFloat
    pp_h1: MaybeFloat
    pp_h2: MaybeFloat
    pp_h3: MaybeFloat
    pp_h4: MaybeFloat
    joint_pp: MaybeFloat
    exact_inference: bool
    likelihood_assumptions: Tuple[str, ...]
    ld_status: str
    sensitivity_status: str
    promotion_eligible: bool
    result_hash: str


@dataclass(frozen=True)
class GeneStatistic:
    """Selected gene-level statistic bound directly to its block and covariance index."""

    gene_id: str
    block_id: str
    tissue_id: str
    model_id: str
    z_score: MaybeFloat
    covariance_index: Optional[int]
    selection_policy: str


@dataclass(frozen=True)
class ResourcePlan:
    """Bounded-memory execution planner output for genome-wide runs."""

    n_blocks: int
    n_features: int
    estimated_peak_memory_bytes: int
    worker_count: int
    memory_budget_bytes: int
    execution_mode: str
    checkpoint_interval: int
    approximate_computation: bool


_TISSUE_UBERON_MAP: Dict[str, str] = {
    "cns-cortex": "UBERON:0000956",
    "brain-cortex": "UBERON:0000956",
    "cortex": "UBERON:0000956",
    "dlpfc": "UBERON:0000956",
    "brain": "UBERON:0000955",
    "brain-naive": "UBERON:0000956",
    "frontal-cortex": "UBERON:0001870",
    "brain-frontal-cortex": "UBERON:0001870",
    "anterior-cingulate-cortex": "UBERON:0009835",
    "brain-anterior-cingulate-cortex": "UBERON:0009835",
    "acc": "UBERON:0009835",
    "hippocampus": "UBERON:0001954",
    "brain-hippocampus": "UBERON:0001954",
    "amygdala": "UBERON:0001876",
    "brain-amygdala": "UBERON:0001876",
    "basal-ganglia": "UBERON:0002420",
    "striatum": "UBERON:0002420",
    "caudate": "UBERON:0001873",
    "brain-caudate": "UBERON:0001873",
    "putamen": "UBERON:0001874",
    "brain-putamen": "UBERON:0001874",
    "nucleus-accumbens": "UBERON:0001882",
    "brain-nucleus-accumbens": "UBERON:0001882",
    "nacc": "UBERON:0001882",
    "whole-blood": "UBERON:0000178",
    "peripheral-blood": "UBERON:0000178",
    "blood": "UBERON:0000178",
    "liver": "UBERON:0002107",
    "artery-aorta": "UBERON:0000947",
}


def _normalize_tissue_token(tissue: str, uberon_id: Optional[str] = None) -> str:
    if uberon_id:
        return uberon_id.strip().upper()
    low = tissue.strip().lower().replace("_", "-").replace(" ", "-")
    return _TISSUE_UBERON_MAP.get(low, low)


@dataclass(frozen=True)
class BiologicalCone:
    """Ontology-normalized biological context cone."""

    tissue: str
    modality: str
    stage: str = "adult"
    trait_axis: str = "disease-liability"
    uberon_id: Optional[str] = None
    cl_id: Optional[str] = None
    hsapdv_id: Optional[str] = None
    spatial_section: Optional[str] = None
    pseudotime_bin: Optional[str] = None

    @property
    def normalized_tissue(self) -> str:
        return _normalize_tissue_token(self.tissue, self.uberon_id)

    @property
    def canonical_key(self) -> str:
        parts = [
            self.normalized_tissue,
            self.modality.strip().lower(),
            (self.hsapdv_id or self.stage).strip().lower(),
            self.trait_axis.strip().lower(),
        ]
        if self.cl_id:
            parts.append(self.cl_id.strip().upper())
        if self.spatial_section:
            parts.append(f"sec={self.spatial_section.strip()}")
        if self.pseudotime_bin:
            parts.append(f"pt={self.pseudotime_bin.strip()}")
        return "|".join(parts)

    def compatible_with(self, other: "BiologicalCone", allow_modality_bridge: bool = False) -> bool:
        """Symmetric biological-cone compatibility check."""
        if self.normalized_tissue != other.normalized_tissue:
            return False
        s_stage = (self.hsapdv_id or self.stage).strip().lower()
        o_stage = (other.hsapdv_id or other.stage).strip().lower()
        if s_stage != o_stage:
            return False
        if self.trait_axis.strip().lower() != other.trait_axis.strip().lower():
            return False
        if not allow_modality_bridge and self.modality.strip().lower() != other.modality.strip().lower():
            return False
        return True


@dataclass(frozen=True)
class TypedEffect:
    """Cone-typed effect size with optional variant/allele coding for cross-layer harmonization."""

    gene_id: str
    beta: MaybeFloat
    se: MaybeFloat
    pvalue: MaybeFloat
    cone: BiologicalCone
    variant_id: Optional[str] = None
    effect_allele: Optional[str] = None
    other_allele: Optional[str] = None
    layer: Optional[str] = None
    effect_scale: str = "unspecified"
    orientation_verified: bool = False

    @property
    def zscore(self) -> MaybeFloat:
        if is_missing(self.beta) or is_missing(self.se):
            return MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{self.gene_id}: missing beta/se")
        se_val = float(self.se)
        if se_val <= 0.0:
            return MissingSentinel(MissingReason.INVALID_INPUT, f"{self.gene_id}: non-positive se")
        return float(self.beta) / se_val


@dataclass(frozen=True)
class H3ClinicalEvidence:
    """Orthogonal clinical / pharmacovigilance evidence attached as metadata (never promotes H1->H2)."""

    gene_id: str
    source: str
    drug_or_intervention: str
    evidence_summary: str
    reference_url: Optional[str] = None


@dataclass
class LDBlockInput:
    """Single LD-block input for Stage 4 joint gene + SNP fine-mapping."""

    block_id: str
    z_gwas: np.ndarray
    ld_ref: Optional[np.ndarray]
    grex_weights: np.ndarray
    gene_ids: List[str]
    snp_ids: Optional[List[str]] = None
    ld_alt_panel: Optional[np.ndarray] = None
    ld_null_emp: Optional[np.ndarray] = None  # deprecated alias for ld_alt_panel
    n_ref: Optional[int] = None
    gene_cones: Optional[Dict[str, BiologicalCone]] = None
    geno_ref: Optional[np.ndarray] = None  # optional (n_ref, p) standardized reference genotypes
    fitted_gene_mask: Optional[np.ndarray] = None  # matrix-level missingness mask (True = valid fit)
    monomorphic_indices: List[int] = field(default_factory=list)

    def get_comparator_ld(self) -> Optional[np.ndarray]:
        return self.ld_alt_panel if self.ld_alt_panel is not None else self.ld_null_emp

    def get_ld_ref(self, *, allow_monomorphic: bool = True) -> np.ndarray:
        if self.ld_ref is not None:
            return np.asarray(self.ld_ref, dtype=float)
        if self.geno_ref is not None:
            X = np.asarray(self.geno_ref, dtype=float)
            Xc = X - np.mean(X, axis=0, keepdims=True)
            norms = np.linalg.norm(Xc, axis=0, keepdims=True)
            mono_mask = (norms.ravel() <= 1e-12) | (~np.isfinite(norms.ravel()))
            self.monomorphic_indices = [int(i) for i in np.flatnonzero(mono_mask)]
            if self.monomorphic_indices and not allow_monomorphic:
                raise ValueError(
                    f"Block {self.block_id}: monomorphic/zero-variance reference variants at indices {self.monomorphic_indices}."
                )
            safe_norms = np.where(~mono_mask[None, :], norms, 1.0)
            Xu = np.where(~mono_mask[None, :], Xc / safe_norms, 0.0)
            R = Xu.T @ Xu
            R = 0.5 * (R + R.T)
            diag_vals = np.where(~mono_mask, 1.0, 0.0)
            np.fill_diagonal(R, diag_vals)
            return R
        raise ValueError(f"Block {self.block_id}: either ld_ref or geno_ref must be provided.")


@dataclass(frozen=True)
class RunConfig:
    """Unified frozen configuration covering all 6 stages and GeneSetEngine (hashed into ledger.json)."""

    package_version: str = "3.1.0"
    bar_increment: int = BAR_INCREMENT
    # Stage 1: weights
    huber_k: float = 1.345
    lambda1: float = 0.02
    lambda2: float = 0.05
    cv_folds: int = 5
    cv_r2_min: float = 0.01
    cv_p_max: float = 0.05
    # Stage 2: LD audit
    max_shrinkage_rho: float = 0.25
    ld_eps_threshold: float = 0.25
    # Stage 4: fine-mapping & screening
    alpha_level1: float = 0.05
    gw_fdr_q: float = 0.05
    selective_fdr_q: float = 0.05
    susie_L: int = 5
    prior_gene_weight: float = 1.0
    prior_snp_weight: float = 1.0
    use_group_prior_em: bool = True
    cs_coverage: float = 0.95
    cs_purity_threshold: float = 0.50
    # Stage 6: ledger gates
    pip_threshold: float = 0.80
    f_stat_threshold: float = 10.0
    pph4_threshold: float = 0.80
    require_coloc_for_h2: bool = False
    require_cs_purity_for_h2: bool = True
    require_convergence_for_h2: bool = True
    # Pathway engine
    hub_share_threshold: float = 0.50
    multi_block_gene_policy: str = MultiBlockGenePolicy.PREDECLARED_BLOCK.value
    evidence_policy: str = "TWAS_FINEMAP_V1"
    enable_experimental: bool = False
    require_comparator_ld_for_h2: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        cfg = self.to_dict()
        cfg.pop("package_version", None)
        payload = json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
