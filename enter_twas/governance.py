"""Unified Evidence-Policy Engine, Exhaustive Lattice Verification & Release Readiness (v2.0.0).

Implements:
  - Separate evidence dimensions (AssociationStatus, FineMappingStatus, ColocStatus,
    MolecularInterpretation, HeterogeneityStatus).
  - Named versioned evidence policies (TWAS_ASSOCIATION_V1, TWAS_FINEMAP_V1, SMR_COLOC_V1,
    JOINT_FINEMAP_COLOC_V1, CROSS_ANCESTRY_V1, PATHWAY_STABILITY_V1, EXPERIMENTAL_V1)
    and summary-mode evidence ceilings.
  - Exhaustive 2^12 = 4,096 truth-table verification of the evidence partial-order lattice.
  - Uncertainty-aware one-sided exact upper confidence bounds and resolution/abstention rates.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from .types import BAR_INCREMENT, LedgerTier


class AssociationStatus(str, Enum):
    NOT_EVALUATED = "not_evaluated"
    INSUFFICIENT_DATA = "insufficient_data"
    NOT_SIGNIFICANT = "not_significant"
    ASSOCIATED = "associated"


class FineMappingStatus(str, Enum):
    NOT_RUN = "not_run"
    SCREENED_OUT = "screened_out"
    NONCONVERGED = "nonconverged"
    AMBIGUOUS = "ambiguous"
    SUPPORTED = "supported"


class ColocStatus(str, Enum):
    NOT_RUN = "not_run"
    UNDERPOWERED = "underpowered"
    DISTINCT_SIGNALS = "distinct_signals"
    SHARED_SIGNAL_SUPPORTED = "shared_signal_supported"
    UNRESOLVED = "unresolved"


class MolecularInterpretation(str, Enum):
    NOT_EVALUATED = "not_evaluated"
    DIRECTIONALLY_CONSISTENT = "directionally_consistent"
    DIRECTIONALLY_DISCORDANT = "directionally_discordant"
    CONFOUNDED = "confounded"
    UNRESOLVED = "unresolved"


class HeterogeneityStatus(str, Enum):
    NOT_EVALUATED = "not_evaluated"
    INSUFFICIENT_INSTRUMENTS = "insufficient_instruments"
    WEAK_INSTRUMENT = "weak_instrument"
    INVALID_COVARIANCE = "invalid_covariance"
    LD_MISMATCH = "ld_mismatch"
    HETEROGENEITY_DETECTED = "heterogeneity_detected"
    NO_HETEROGENEITY_DETECTED = "no_heterogeneity_detected"
    UNDERPOWERED = "underpowered"
    NOT_APPLICABLE_SINGLE_IV = "not_applicable_single_iv"


@dataclass(frozen=True)
class EvidencePolicy:
    """Versioned, hashable evidence-classification policy specification."""

    policy_id: str
    version: str
    description: str
    min_f_stat: float
    min_pip: float
    min_pph4: float
    max_ld_eps_g: float
    require_coloc_for_h2: bool
    require_cs_purity_for_h2: bool
    require_convergence_for_h2: bool
    require_comparator_ld_for_h2: bool
    max_eligible_tier: LedgerTier
    allow_experimental_promotion: bool = False
    bar_increment: int = BAR_INCREMENT

    def policy_sha256(self) -> str:
        payload = asdict(self)
        payload["max_eligible_tier"] = self.max_eligible_tier.value
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


EVIDENCE_POLICIES: Dict[str, EvidencePolicy] = {
    "TWAS_ASSOCIATION_V1": EvidencePolicy(
        policy_id="TWAS_ASSOCIATION_V1",
        version="1.0",
        description="Association-only policy (summary-only ceiling: max H1_ASSOCIATION).",
        min_f_stat=10.0,
        min_pip=0.80,
        min_pph4=0.80,
        max_ld_eps_g=0.25,
        require_coloc_for_h2=False,
        require_cs_purity_for_h2=True,
        require_convergence_for_h2=True,
        require_comparator_ld_for_h2=False,
        max_eligible_tier=LedgerTier.H1_ASSOCIATION,
    ),
    "TWAS_FINEMAP_V1": EvidencePolicy(
        policy_id="TWAS_FINEMAP_V1",
        version="1.0",
        description="Primary Enter-TWAS joint fine-mapping + optional coloc policy.",
        min_f_stat=10.0,
        min_pip=0.80,
        min_pph4=0.80,
        max_ld_eps_g=0.25,
        require_coloc_for_h2=False,
        require_cs_purity_for_h2=True,
        require_convergence_for_h2=True,
        require_comparator_ld_for_h2=False,
        max_eligible_tier=LedgerTier.H2_FINEMAP_COLOC,
    ),
    "SMR_COLOC_V1": EvidencePolicy(
        policy_id="SMR_COLOC_V1",
        version="1.0",
        description="SMR + HEIDI + coloc.abf locus policy (distinct H2_COLOC_ONLY branch).",
        min_f_stat=10.0,
        min_pip=0.50,
        min_pph4=0.80,
        max_ld_eps_g=0.25,
        require_coloc_for_h2=True,
        require_cs_purity_for_h2=True,
        require_convergence_for_h2=True,
        require_comparator_ld_for_h2=False,
        max_eligible_tier=LedgerTier.H2_FINEMAP_COLOC,
    ),
    "JOINT_FINEMAP_COLOC_V1": EvidencePolicy(
        policy_id="JOINT_FINEMAP_COLOC_V1",
        version="1.0",
        description="Strict joint fine-mapping AND colocalization + comparator LD policy.",
        min_f_stat=10.0,
        min_pip=0.80,
        min_pph4=0.80,
        max_ld_eps_g=0.25,
        require_coloc_for_h2=True,
        require_cs_purity_for_h2=True,
        require_convergence_for_h2=True,
        require_comparator_ld_for_h2=True,
        max_eligible_tier=LedgerTier.H2_FINEMAP_COLOC,
    ),
    "CROSS_ANCESTRY_V1": EvidencePolicy(
        policy_id="CROSS_ANCESTRY_V1",
        version="1.0",
        description="Multi-ancestry stratified evidence policy (geometric curvature quarantined).",
        min_f_stat=10.0,
        min_pip=0.80,
        min_pph4=0.80,
        max_ld_eps_g=0.25,
        require_coloc_for_h2=True,
        require_cs_purity_for_h2=True,
        require_convergence_for_h2=True,
        require_comparator_ld_for_h2=True,
        max_eligible_tier=LedgerTier.H2_FINEMAP_COLOC,
    ),
    "PATHWAY_STABILITY_V1": EvidencePolicy(
        policy_id="PATHWAY_STABILITY_V1",
        version="1.0",
        description="Competitive LD-aware pathway + LOGO stability policy (max H1).",
        min_f_stat=10.0,
        min_pip=0.80,
        min_pph4=0.80,
        max_ld_eps_g=0.25,
        require_coloc_for_h2=False,
        require_cs_purity_for_h2=False,
        require_convergence_for_h2=False,
        require_comparator_ld_for_h2=False,
        max_eligible_tier=LedgerTier.H1_ASSOCIATION,
    ),
    "EXPERIMENTAL_V1": EvidencePolicy(
        policy_id="EXPERIMENTAL_V1",
        version="1.0",
        description="Quarantined experimental diagnostics (cannot promote primary tiers).",
        min_f_stat=10.0,
        min_pip=0.80,
        min_pph4=0.80,
        max_ld_eps_g=0.25,
        require_coloc_for_h2=True,
        require_cs_purity_for_h2=True,
        require_convergence_for_h2=True,
        require_comparator_ld_for_h2=True,
        max_eligible_tier=LedgerTier.H0_NO_EVIDENCE,
        allow_experimental_promotion=False,
    ),
}


def get_evidence_policy(policy_id: str) -> EvidencePolicy:
    if policy_id not in EVIDENCE_POLICIES:
        raise ValueError(f"Unknown evidence policy {policy_id!r}; valid: {sorted(EVIDENCE_POLICIES)}")
    return EVIDENCE_POLICIES[policy_id]


def summary_mode_evidence_ceiling(has_external_predictivity: bool = False) -> Dict[str, Any]:
    """Return explicit evidence ceiling metadata for summary-only weight runs."""
    if has_external_predictivity:
        return {
            "policy_mode": "SUMMARY_WITH_EXTERNAL_VALIDATION",
            "weight_method": "summary_fista",
            "predictivity_status": "externally_supplied",
            "strength_evidence": "external_validated",
            "maximum_eligible_tier": LedgerTier.H2_FINEMAP_COLOC.value,
            "reason": "EXTERNAL_PREDICTIVITY_SUPPLIED",
        }
    return {
        "policy_mode": "SUMMARY_ONLY_ASSOCIATION",
        "weight_method": "summary_fista",
        "predictivity_status": "not_evaluated",
        "strength_evidence": "unavailable",
        "maximum_eligible_tier": LedgerTier.H1_ASSOCIATION.value,
        "reason": "EXTERNAL_PREDICTIVITY_REQUIRED",
    }


def evaluate_lattice_decision(
    *,
    association_ok: bool,
    predictivity_ok: bool,
    instrument_ok: bool,
    finemap_run: bool,
    finemap_converged: bool,
    pip_ok: bool,
    cs_purity_ok: bool,
    ld_ok: bool,
    coloc_ok: bool,
    heterogeneity_ok: bool,
    cone_consistent: bool,
    provenance_complete: bool,
    experimental_only: bool = False,
) -> LedgerTier:
    """Canonical 12-predicate partial-order evidence lattice evaluator."""
    if not provenance_complete or experimental_only:
        return LedgerTier.H0_NO_EVIDENCE
    if not (association_ok and predictivity_ok):
        return LedgerTier.H0_NO_EVIDENCE

    finemap_branch = (
        instrument_ok
        and finemap_run
        and finemap_converged
        and pip_ok
        and cs_purity_ok
        and ld_ok
        and cone_consistent
    )
    coloc_branch = instrument_ok and coloc_ok and heterogeneity_ok and ld_ok and cone_consistent

    if finemap_branch and coloc_branch:
        return LedgerTier.H2_FINEMAP_COLOC
    if finemap_branch:
        return LedgerTier.H2_FINEMAPPED
    if coloc_branch:
        return LedgerTier.H2_COLOC_ONLY
    return LedgerTier.H1_ASSOCIATION


def verify_evidence_lattice_exhaustive() -> Dict[str, Any]:
    """Exhaustively verify all 2^12 = 4,096 binary predicate states of the evidence lattice."""
    tier_counts: Dict[str, int] = {t.value: 0 for t in LedgerTier}
    violations: List[str] = []
    n_checked = 0

    for bits in itertools.product((False, True), repeat=12):
        (
            assoc, pred, inst, fm_run, fm_conv, pip_ok,
            cs_ok, ld_ok, coloc_ok, het_ok, cone_ok, prov_ok,
        ) = bits
        tier = evaluate_lattice_decision(
            association_ok=assoc,
            predictivity_ok=pred,
            instrument_ok=inst,
            finemap_run=fm_run,
            finemap_converged=fm_conv,
            pip_ok=pip_ok,
            cs_purity_ok=cs_ok,
            ld_ok=ld_ok,
            coloc_ok=coloc_ok,
            heterogeneity_ok=het_ok,
            cone_consistent=cone_ok,
            provenance_complete=prov_ok,
        )
        n_checked += 1
        tier_counts[tier.value] += 1

        # Invariant 1: FINEMAPPED => converged fit & cs purity & pip & ld & inst & cone
        if tier in (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_FINEMAP_COLOC):
            if not (fm_run and fm_conv and pip_ok and cs_ok and ld_ok and inst and cone_ok and prov_ok):
                violations.append(f"Nonconverged or incomplete fine-map promoted: {bits} -> {tier}")
        # Invariant 2: COLOC => coloc_ok & heterogeneity_ok & ld & inst & cone
        if tier in (LedgerTier.H2_COLOC_ONLY, LedgerTier.H2_FINEMAP_COLOC):
            if not (coloc_ok and het_ok and ld_ok and inst and cone_ok and prov_ok):
                violations.append(f"Incomplete coloc promoted: {bits} -> {tier}")
        # Invariant 3: Incomplete provenance or failed association => H0
        if (not prov_ok or not assoc or not pred) and tier != LedgerTier.H0_NO_EVIDENCE:
            violations.append(f"Missing prerequisite promoted: {bits} -> {tier}")

    # Invariant 4: Experimental-only flag can never promote
    exp_tier = evaluate_lattice_decision(
        association_ok=True, predictivity_ok=True, instrument_ok=True,
        finemap_run=True, finemap_converged=True, pip_ok=True,
        cs_purity_ok=True, ld_ok=True, coloc_ok=True,
        heterogeneity_ok=True, cone_consistent=True, provenance_complete=True,
        experimental_only=True,
    )
    if exp_tier != LedgerTier.H0_NO_EVIDENCE:
        violations.append(f"Experimental-only configuration promoted to {exp_tier}")
    if BAR_INCREMENT != 0:
        violations.append(f"BAR_INCREMENT != 0 ({BAR_INCREMENT})")

    return {
        "n_states_verified": n_checked,
        "tier_counts": tier_counts,
        "violations": violations,
        "passed": len(violations) == 0 and n_checked == 4096,
        "bar_increment": BAR_INCREMENT,
    }


def one_sided_upper_bound(n_replicates: int, n_false_promotions: int = 0, alpha: float = 0.05) -> float:
    """Exact Clopper-Pearson one-sided upper confidence bound for Bernoulli false-promotion rate."""
    if n_replicates <= 0:
        raise ValueError("n_replicates must be positive.")
    if n_false_promotions < 0 or n_false_promotions > n_replicates:
        raise ValueError("n_false_promotions must be in [0, n_replicates].")
    if n_false_promotions == 0:
        return float(1.0 - (alpha ** (1.0 / float(n_replicates))))
    if n_false_promotions == n_replicates:
        return 1.0
    from scipy.stats import beta as beta_dist

    return float(beta_dist.ppf(1.0 - alpha, n_false_promotions + 1, n_replicates - n_false_promotions))


def compute_resolution_rates(n_resolved: int, n_eligible: int) -> Dict[str, Any]:
    """Compute resolution and abstention rates without dividing by zero."""
    if n_eligible <= 0:
        return {
            "n_resolved": n_resolved,
            "n_eligible": n_eligible,
            "resolution_rate": None,
            "abstention_rate": None,
            "status": "NO_ELIGIBLE_CASES",
        }
    res_rate = float(n_resolved) / float(n_eligible)
    return {
        "n_resolved": n_resolved,
        "n_eligible": n_eligible,
        "resolution_rate": round(res_rate, 6),
        "abstention_rate": round(1.0 - res_rate, 6),
        "status": "COMPUTED",
    }


def generate_release_readiness(
    *,
    release_version: str = "2.0.0",
    lattice_report: Optional[Dict[str, Any]] = None,
    ast_violations: int = 0,
    unit_tests_passed: Optional[bool] = None,
    config_propagation_passed: Optional[bool] = None,
    ledger_replay_passed: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute a machine-generated release readiness artifact from actual verification outcomes."""
    lat = lattice_report if lattice_report is not None else verify_evidence_lattice_exhaustive()
    inv_pass = bool(lat.get("passed", False)) and ast_violations == 0 and BAR_INCREMENT == 0

    def _status(flag: Optional[bool]) -> str:
        if flag is None:
            return "pending"
        return "passed" if flag else "failed"

    eng_ok = all(x is True for x in (unit_tests_passed, config_propagation_passed, ledger_replay_passed))
    decision = "GO_CANDIDATE" if (inv_pass and eng_ok) else "NO_GO"

    return {
        "release": release_version,
        "governance": {
            "missingness_invariants": "passed" if ast_violations == 0 else "failed",
            "lattice_truth_table_4096": "passed" if lat.get("passed") else "failed",
            "experimental_quarantine": "passed" if lat.get("passed") else "failed",
            "bar_increment": BAR_INCREMENT,
            "clinical_efficacy_inferred": False,
        },
        "engineering_readiness": {
            "unit_tests": _status(unit_tests_passed),
            "configuration_propagation": _status(config_propagation_passed),
            "ledger_replay": _status(ledger_replay_passed),
            "ast_violations": ast_violations,
        },
        "release_decision": decision,
    }


class GateCheckState(str, Enum):
    """Explicit fail-closed scientific gate check states (ENTER-SIS 2.0, §3.4 / E103-23)."""

    PASS = "PASS"
    FAIL = "FAIL"
    MISSING = "MISSING"
    NOT_RUN = "NOT_RUN"
    UNDERPOWERED = "UNDERPOWERED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INVALID = "INVALID"


@dataclass(frozen=True)
class PromotionGateResult:
    """Result of evaluating fail-closed promotion gates with explicit witness accounting."""

    can_promote: bool
    blocking_checks: Tuple[str, ...]
    check_states: Dict[str, str]
    clinical_annotation_ignored: bool = True
    bar_increment: int = BAR_INCREMENT


def evaluate_promotion_gate(
    checks: Dict[str, GateCheckState],
    required_checks: Optional[Tuple[str, ...]] = None,
    *,
    clinical_annotations: Optional[List[Any]] = None,
) -> PromotionGateResult:
    """Fail-closed scientific promotion gate (E103-23 & E103-24).

    - Required checks in MISSING, NOT_RUN, UNDERPOWERED, INVALID, or FAIL block promotion.
    - Clinical annotations never alter statistical eligibility (BAR_INCREMENT = 0).
    """
    req = tuple(required_checks) if required_checks is not None else tuple(checks.keys())
    blocking: List[str] = []
    normalized: Dict[str, str] = {}
    for k, st in checks.items():
        st_enum = st if isinstance(st, GateCheckState) else GateCheckState(str(st))
        normalized[k] = st_enum.value
    for req_name in req:
        if req_name not in checks:
            normalized[req_name] = GateCheckState.MISSING.value
            blocking.append(f"{req_name}:MISSING")
            continue
        st = checks[req_name]
        st_enum = st if isinstance(st, GateCheckState) else GateCheckState(str(st))
        if st_enum != GateCheckState.PASS:
            blocking.append(f"{req_name}:{st_enum.value}")
    return PromotionGateResult(
        can_promote=(len(blocking) == 0 and BAR_INCREMENT == 0),
        blocking_checks=tuple(blocking),
        check_states=normalized,
        clinical_annotation_ignored=True,
        bar_increment=BAR_INCREMENT,
    )
