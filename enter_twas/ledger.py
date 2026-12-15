"""Stage 6: Deterministic Dual-Ledger Exporter, Transactional Publish, Replay Comparison & HTML Report (v2.0.0).

Upgrades for v2.0.0:
  - TWAS-002: Fail-closed credible-set purity gate (`in_pure_cs is not True` blocks when required).
  - TWAS-003: Fine-mapping convergence gate (`converged is False` or `FITTED_NONCONVERGED` blocks H2).
  - §32: Input content hashing (eQTLs, weights, external evidence), separate `scientific_result_hash`
    from `execution_environment_hash`, transactional staging directory before atomic publish.
  - §33: `compare_ledgers()` with structured comparison categories (BYTE_IDENTICAL, SCIENTIFICALLY_IDENTICAL, ...).
  - §41: `render_html_report()` generating a self-contained static HTML scientific evidence report (Panels A-H).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import html
import io
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .types import (
    BAR_INCREMENT,
    DocumentaryRubric,
    FitStatus,
    H3ClinicalEvidence,
    LedgerTier,
    MaybeFloat,
    MissingReason,
    MissingSentinel,
    RunConfig,
    is_missing,
)


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """G5: Write text atomically using a temporary file in the same directory + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _normalize_json_val(v: Any) -> Any:
    """Normalize MissingSentinel, numpy scalars, and finite primitives for strict allow_nan=False JSON."""
    if isinstance(v, MissingSentinel):
        return v.to_dict()
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        fv = float(v)
        if not math.isfinite(fv):
            return {"__missing__": True, "reason": MissingReason.INVALID_INPUT.value, "detail": "non-finite float"}
        return fv
    if isinstance(v, dict):
        return {str(k): _normalize_json_val(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_normalize_json_val(x) for x in v]
    return v


def canonical_content_sha256(obj: Any) -> str:
    """Compute a deterministic SHA-256 digest for in-memory scientific objects (eQTLs, weights, records)."""
    payload = json.dumps(_normalize_json_val(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class LedgerRecord:
    """Auditable dual-ledger gene record separating observed signature from mechanistic claim."""

    gene_id: str
    block_id: str
    cone_key: str
    fit_status: str  # "FITTED", "SCREENED_OUT", "fitted_converged", "fitted_nonconverged"
    tier: LedgerTier  # H0, H1, H2_FINEMAPPED, H2_COLOC_ONLY, H2_FINEMAP_COLOC, NOT_EVALUABLE
    pip: MaybeFloat
    f_stat: MaybeFloat
    pp_h4: MaybeFloat
    ld_eps_g: MaybeFloat
    twas_z: MaybeFloat
    twas_p: MaybeFloat
    gw_bh_pass: Optional[bool]
    selective_bh_pass: Optional[bool]
    cv_r2_pass: Optional[bool]
    in_pure_cs: Optional[bool]
    primary_cone_discordance: bool
    glassy_ld_jamming: Optional[bool]
    h2_route: Optional[str]
    gate_statuses: Dict[str, str]
    has_h3_evidence: bool
    h3_clinical: List[H3ClinicalEvidence] = field(default_factory=list)
    observed_signature: Dict[str, Any] = field(default_factory=dict)
    mechanistic_claim: Dict[str, Any] = field(default_factory=dict)
    record_digest: str = ""
    rubric: Optional[DocumentaryRubric] = None
    notes: List[str] = field(default_factory=list)
    converged: Optional[bool] = None
    ld_kriging_mismatch: MaybeFloat = field(
        default_factory=lambda: MissingSentinel(MissingReason.NOT_EVALUATED, "no kriging mismatch")
    )

    @property
    def sector_certificate(self) -> str:
        """Backward-compatible alias for record_digest."""
        return self.record_digest


class DualLedgerExporter:
    """Enforces fail-closed H0/H1/H2 rules, BAR_INCREMENT=0, and transactional SHA256 exports."""

    def __init__(
        self,
        min_f_stat: float = 10.0,
        min_pip: float = 0.80,
        min_pph4: float = 0.80,
        max_ld_eps_g: float = 0.25,
        require_coloc_for_h2: bool = False,
        require_cs_purity_for_h2: bool = True,
        require_comparator_ld_for_h2: bool = False,
        require_convergence_for_h2: bool = True,
        min_cv_r2: float = 0.01,
        max_cv_p: float = 0.05,
        run_config: Optional[RunConfig] = None,
    ) -> None:
        self.min_f_stat = min_f_stat
        self.min_pip = min_pip
        self.min_pph4 = min_pph4
        self.max_ld_eps_g = max_ld_eps_g
        self.require_coloc_for_h2 = require_coloc_for_h2
        self.require_cs_purity_for_h2 = require_cs_purity_for_h2
        self.require_comparator_ld_for_h2 = require_comparator_ld_for_h2
        self.require_convergence_for_h2 = require_convergence_for_h2
        self.min_cv_r2 = min_cv_r2
        self.max_cv_p = max_cv_p
        self.run_config = run_config

    def config_dict(self) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "bar_increment": BAR_INCREMENT,
            "min_f_stat": self.min_f_stat,
            "min_pip": self.min_pip,
            "min_pph4": self.min_pph4,
            "max_ld_eps_g": self.max_ld_eps_g,
            "require_coloc_for_h2": self.require_coloc_for_h2,
            "require_cs_purity_for_h2": self.require_cs_purity_for_h2,
            "require_comparator_ld_for_h2": self.require_comparator_ld_for_h2,
            "require_convergence_for_h2": self.require_convergence_for_h2,
            "min_cv_r2": self.min_cv_r2,
            "max_cv_p": self.max_cv_p,
        }
        if self.run_config is not None:
            base["run_config"] = self.run_config.to_dict()
        return base

    def config_sha256(self) -> str:
        raw = json.dumps(self.config_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _compute_record_digest(fields: Dict[str, Any]) -> str:
        """G4: Full SHA-256 digest over all canonical inputs of a LedgerRecord."""
        payload = json.dumps(_normalize_json_val(fields), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def classify_record(
        self,
        gene_id: str,
        block_id: str,
        fit_status: str,
        pip: MaybeFloat,
        f_stat: MaybeFloat,
        pp_h4: MaybeFloat,
        ld_eps_g: MaybeFloat,
        twas_z: MaybeFloat,
        twas_p: MaybeFloat,
        gw_bh_pass: Optional[bool],
        selective_bh_pass: Optional[bool],
        primary_cone_discordance: bool,
        cone_evaluated: bool = True,
        glassy_ld_jamming: Optional[bool] = None,
        in_pure_cs: Optional[bool] = None,
        cv_r2: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no CV R2"),
        cv_p: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no CV p"),
        cone_key: str = "default",
        h3_clinical: Optional[Sequence[H3ClinicalEvidence]] = None,
        ld_kriging_mismatch: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no kriging mismatch"),
        converged: Optional[bool] = None,
    ) -> LedgerRecord:
        """Apply strict fail-closed H0 -> H1 -> H2_FINEMAPPED / H2_FINEMAP_COLOC rules with BAR_INCREMENT=0."""
        notes: List[str] = []
        h3_list = list(h3_clinical or [])
        has_h3 = len(h3_list) > 0

        # Predictivity gate (when individual-level CV R^2 provided)
        if not is_missing(cv_r2) and not is_missing(cv_p):
            cv_ok: Optional[bool] = bool(float(cv_r2) >= self.min_cv_r2 and float(cv_p) < self.max_cv_p)  # type: ignore[arg-type]
        else:
            cv_ok = None

        # Single prespecified H1 FDR procedure (genome-wide BH only)
        sig_ok = bool(gw_bh_pass is True)
        h1_ok = sig_ok and (cv_ok is not False)

        f_ok = (not is_missing(f_stat)) and (float(f_stat) >= self.min_f_stat)  # type: ignore[arg-type]
        pph4_ok = (not is_missing(pp_h4)) and (float(pp_h4) >= self.min_pph4)  # type: ignore[arg-type]

        # LD eps_g gate: distinguish NOT_EVALUATED (no comparator LD) from FAIL
        if isinstance(ld_eps_g, MissingSentinel) and ld_eps_g.reason == MissingReason.NOT_EVALUATED:
            eps_gate = "NOT_EVALUATED"
            eps_blocks_h2 = bool(self.require_comparator_ld_for_h2)
        elif is_missing(ld_eps_g):
            eps_gate = "FAIL"
            eps_blocks_h2 = True
        else:
            eps_pass = float(ld_eps_g) < self.max_ld_eps_g  # type: ignore[arg-type]
            eps_gate = "PASS" if eps_pass else "FAIL"
            eps_blocks_h2 = not eps_pass

        is_fitted = (
            fit_status in ("FITTED", FitStatus.FITTED_CONVERGED.value, FitStatus.FITTED_NONCONVERGED.value)
            and (not is_missing(pip))
        )
        tap_gate = (
            "NOT_EVALUATED"
            if (not is_fitted or glassy_ld_jamming is None)
            else ("ADVISORY_FLAG" if glassy_ld_jamming else "PASS")
        )
        cs_gate = (
            "NOT_EVALUATED"
            if (not is_fitted or in_pure_cs is None or is_missing(in_pure_cs))
            else ("PASS" if in_pure_cs is True else "FAIL")
        )

        # TWAS-003: Fine-mapping convergence gate
        nonconverged = (converged is False) or (fit_status == FitStatus.FITTED_NONCONVERGED.value)
        if not is_fitted:
            conv_gate = "NOT_EVALUATED"
        elif nonconverged:
            conv_gate = "FAIL"
        elif converged is True or fit_status == FitStatus.FITTED_CONVERGED.value:
            conv_gate = "PASS"
        else:
            conv_gate = "NOT_EVALUATED"

        gates: Dict[str, str] = {
            "twas_gw_bh": "PASS" if sig_ok else "FAIL",
            "twas_selective_bh_diag": (
                "NOT_EVALUATED" if selective_bh_pass is None else ("PASS" if selective_bh_pass else "FAIL")
            ),
            "weight_cv_r2": "NOT_EVALUATED" if cv_ok is None else ("PASS" if cv_ok else "FAIL"),
            "f_stat": "NOT_EVALUATED" if is_missing(f_stat) else ("PASS" if f_ok else "FAIL"),
            "coloc_pph4": "NOT_EVALUATED" if is_missing(pp_h4) else ("PASS" if pph4_ok else "FAIL"),
            "cone_audit": "NOT_EVALUATED" if not cone_evaluated else ("FAIL" if primary_cone_discordance else "PASS"),
            "ld_eps_g": eps_gate,
            "cs_purity": cs_gate,
            "finemap_convergence": conv_gate,
            "tap_jamming": tap_gate,
            "ld_kriging": (
                "NOT_EVALUATED"
                if is_missing(ld_kriging_mismatch)
                else ("PASS" if float(ld_kriging_mismatch) <= 1.5 else "FLAG_INFLATED")
            ),
        }

        if not is_fitted:
            gates["pip"] = "NOT_EVALUATED"
            tier = LedgerTier.H1_ASSOCIATION if h1_ok else LedgerTier.H0_NO_EVIDENCE
            h2_route = "EXTERNAL_COLOC_ONLY_UNFITTED" if (f_ok and pph4_ok) else None
            if h2_route:
                notes.append("Blocked from H2: block was SCREENED_OUT; external PP.H4 cannot bypass fine-mapping.")
            digest = self._compute_record_digest({
                "gene_id": gene_id, "block_id": block_id, "cone_key": cone_key,
                "fit_status": fit_status, "tier": tier.value, "pip": pip,
                "f_stat": f_stat, "pp_h4": pp_h4, "ld_eps_g": ld_eps_g,
                "ld_kriging_mismatch": ld_kriging_mismatch, "converged": converged,
                "twas_z": twas_z, "twas_p": twas_p, "gw_bh_pass": gw_bh_pass,
                "selective_bh_pass": selective_bh_pass, "cv_r2_pass": cv_ok,
                "primary_cone_discordance": primary_cone_discordance,
                "glassy_ld_jamming": glassy_ld_jamming, "in_pure_cs": in_pure_cs,
            })
            return LedgerRecord(
                gene_id=gene_id,
                block_id=block_id,
                cone_key=cone_key,
                fit_status=fit_status,
                tier=tier,
                pip=pip,
                f_stat=f_stat,
                pp_h4=pp_h4,
                ld_eps_g=ld_eps_g,
                twas_z=twas_z,
                twas_p=twas_p,
                gw_bh_pass=gw_bh_pass,
                selective_bh_pass=selective_bh_pass,
                cv_r2_pass=cv_ok,
                in_pure_cs=None,
                primary_cone_discordance=primary_cone_discordance,
                glassy_ld_jamming=None,
                h2_route=h2_route,
                gate_statuses=gates,
                has_h3_evidence=has_h3,
                h3_clinical=h3_list,
                observed_signature={"twas_z": twas_z, "twas_p": twas_p, "fit_status": fit_status},
                mechanistic_claim={"tier": tier.value, "h2_route": h2_route, "bar_increment": BAR_INCREMENT},
                record_digest=digest,
                rubric=DocumentaryRubric(
                    claim_scope="Dual-ledger gene classification (unfitted block)",
                    assumptions="Single prespecified GW-BH gate for H1; BAR_INCREMENT = 0.",
                    failure_mode="Unfitted block refuses H2 promotion regardless of external PP.H4.",
                    evidence_tier=tier.value,
                ),
                notes=notes,
                converged=converged,
                ld_kriging_mismatch=ld_kriging_mismatch,
            )

        pip_f = float(pip)  # type: ignore[arg-type]
        pip_ok = pip_f >= self.min_pip
        gates["pip"] = "PASS" if pip_ok else "FAIL"

        # TWAS-002: Fail-closed CS purity gate (missing None blocks when purity is required)
        cs_blocks = bool(self.require_cs_purity_for_h2 and (in_pure_cs is not True))
        # TWAS-003: Nonconverged fine-mapping blocks H2 when convergence is required
        conv_blocks = bool(self.require_convergence_for_h2 and nonconverged)

        can_h2 = (
            h1_ok
            and f_ok
            and pip_ok
            and (not eps_blocks_h2)
            and (not primary_cone_discordance)
            and (not cs_blocks)
            and (not conv_blocks)
        )
        if self.require_coloc_for_h2 and not pph4_ok:
            can_h2 = False
            notes.append(f"Coloc PP.H4 required and failed/missing (< {self.min_pph4}).")
        if not h1_ok:
            notes.append("Did not pass H1 GW-BH FDR / weight-predictivity gate.")
        if not f_ok:
            notes.append(f"F-stat failed or missing (< {self.min_f_stat}).")
        if not pip_ok:
            notes.append(f"PIP={pip_f:.3f} < {self.min_pip}.")
        if eps_blocks_h2:
            notes.append(f"Gene LD sensitivity eps_g failed (>= {self.max_ld_eps_g} or missing required comparator LD).")
        if primary_cone_discordance:
            notes.append("Blocked by primary-cone polarity discordance.")
        if cs_blocks:
            if in_pure_cs is None:
                notes.append("Blocked by mandatory credible-set purity (NOT_EVALUATED).")
            else:
                notes.append("Blocked by credible-set purity threshold.")
        if conv_blocks:
            notes.append("Blocked by nonconverged SuSiE-RSS fine-mapping fit.")
        if glassy_ld_jamming:
            notes.append("Advisory: elevated TAP spectral radius (tap_max_eig >= 1.0).")

        if can_h2:
            if pph4_ok:
                tier = LedgerTier.H2_FINEMAP_COLOC
                h2_route = "JOINT_FINEMAP_AND_COLOC"
            else:
                tier = LedgerTier.H2_FINEMAPPED
                h2_route = "JOINT_FINEMAP_ONLY"
            notes.append(f"Met prespecified {tier.value} criteria (H3 clinical remains orthogonal; BAR_INCREMENT=0).")
        elif h1_ok:
            tier = LedgerTier.H1_ASSOCIATION
            h2_route = None
        else:
            tier = LedgerTier.H0_NO_EVIDENCE
            h2_route = None

        digest = self._compute_record_digest({
            "gene_id": gene_id, "block_id": block_id, "cone_key": cone_key,
            "fit_status": fit_status, "tier": tier.value, "pip": pip_f,
            "f_stat": f_stat, "pp_h4": pp_h4, "ld_eps_g": ld_eps_g,
            "ld_kriging_mismatch": ld_kriging_mismatch, "converged": converged,
            "twas_z": twas_z, "twas_p": twas_p, "gw_bh_pass": gw_bh_pass,
            "selective_bh_pass": selective_bh_pass, "cv_r2_pass": cv_ok,
            "primary_cone_discordance": primary_cone_discordance,
            "glassy_ld_jamming": glassy_ld_jamming, "in_pure_cs": in_pure_cs,
        })
        return LedgerRecord(
            gene_id=gene_id,
            block_id=block_id,
            cone_key=cone_key,
            fit_status=fit_status,
            tier=tier,
            pip=pip_f,
            f_stat=f_stat,
            pp_h4=pp_h4,
            ld_eps_g=ld_eps_g,
            twas_z=twas_z,
            twas_p=twas_p,
            gw_bh_pass=gw_bh_pass,
            selective_bh_pass=selective_bh_pass,
            cv_r2_pass=cv_ok,
            in_pure_cs=in_pure_cs,
            primary_cone_discordance=primary_cone_discordance,
            glassy_ld_jamming=glassy_ld_jamming,
            h2_route=h2_route,
            gate_statuses=gates,
            has_h3_evidence=has_h3,
            h3_clinical=h3_list,
            observed_signature={"twas_z": twas_z, "twas_p": twas_p, "pip": pip_f, "ld_eps_g": ld_eps_g},
            mechanistic_claim={"tier": tier.value, "h2_route": h2_route, "bar_increment": BAR_INCREMENT},
            record_digest=digest,
            rubric=DocumentaryRubric(
                claim_scope="Dual-ledger gene classification (fitted block)",
                assumptions="Single prespecified GW-BH gate for H1; fail-closed CS purity & convergence; BAR_INCREMENT = 0.",
                failure_mode="Statistical fine-mapping tier is not a closed causal or clinical proof.",
                evidence_tier=tier.value,
            ),
            notes=notes,
            converged=converged,
            ld_kriging_mismatch=ld_kriging_mismatch,
        )

    @staticmethod
    def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def export_all(
        self,
        records: Sequence[LedgerRecord],
        output_dir: str | Path,
        study_name: str = "Enter-TWAS",
        package_version: str = "2.1.0",
        deviations: Sequence[str] = (),
        run_log: Sequence[str] = (),
        stage_manifest: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
        cache_paths: Sequence[str | Path] = (),
        input_files: Sequence[str | Path] = (),
        input_content_hashes: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """Transactionally export byte-identical ledger.json + CSV + DEVIATIONS.md + SHA256 manifest."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        seen_keys = set()
        for r in records:
            k = (r.gene_id, r.cone_key, r.block_id)
            if k in seen_keys:
                raise ValueError(f"Duplicate ledger record key detected: {k}")
            seen_keys.add(k)

        tier_counts = {
            "H0": sum(1 for r in records if r.tier == LedgerTier.H0_NO_EVIDENCE),
            "H1": sum(1 for r in records if r.tier == LedgerTier.H1_ASSOCIATION),
            "H2_FINEMAPPED": sum(1 for r in records if r.tier == LedgerTier.H2_FINEMAPPED),
            "H2_COLOC_ONLY": sum(1 for r in records if r.tier == LedgerTier.H2_COLOC_ONLY),
            "H2_FINEMAP_COLOC": sum(1 for r in records if r.tier == LedgerTier.H2_FINEMAP_COLOC),
            "H2_TOTAL": sum(
                1
                for r in records
                if r.tier in (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_COLOC_ONLY, LedgerTier.H2_FINEMAP_COLOC)
            ),
            "H3_FLAGGED": sum(1 for r in records if r.has_h3_evidence),
        }

        serialized_records = [
            _normalize_json_val({
                "gene_id": r.gene_id,
                "block_id": r.block_id,
                "cone_key": r.cone_key,
                "fit_status": r.fit_status,
                "tier": r.tier.value,
                "pip": r.pip,
                "f_stat": r.f_stat,
                "pp_h4": r.pp_h4,
                "ld_eps_g": r.ld_eps_g,
                "ld_kriging_mismatch": r.ld_kriging_mismatch,
                "converged": r.converged,
                "twas_z": r.twas_z,
                "twas_p": r.twas_p,
                "gw_bh_pass": r.gw_bh_pass,
                "selective_bh_pass": r.selective_bh_pass,
                "cv_r2_pass": r.cv_r2_pass,
                "in_pure_cs": r.in_pure_cs,
                "primary_cone_discordance": r.primary_cone_discordance,
                "glassy_ld_jamming": r.glassy_ld_jamming,
                "h2_route": r.h2_route,
                "gate_statuses": r.gate_statuses,
                "has_h3_evidence": r.has_h3_evidence,
                "h3_clinical": [
                    {
                        "gene_id": h.gene_id,
                        "source": h.source,
                        "drug_or_intervention": h.drug_or_intervention,
                        "evidence_summary": h.evidence_summary,
                        "reference_url": h.reference_url,
                    }
                    for h in r.h3_clinical
                ],
                "observed_signature": r.observed_signature,
                "mechanistic_claim": r.mechanistic_claim,
                "record_digest": r.record_digest,
                "rubric": r.rubric.to_dict() if r.rubric else None,
                "notes": r.notes,
            })
            for r in records
        ]

        # Separate scientific content hash from execution/timestamp metadata
        scientific_result_hash = canonical_content_sha256({
            "tier_counts": tier_counts,
            "records": serialized_records,
        })

        ledger_payload = {
            "schema_version": "2.0",
            "study_name": study_name,
            "package_version": package_version,
            "bar_increment": BAR_INCREMENT,
            "config": self.config_dict(),
            "config_sha256": self.config_sha256(),
            "scientific_result_hash": scientific_result_hash,
            "input_content_hashes": dict(sorted((input_content_hashes or {}).items())),
            "tier_counts": tier_counts,
            "stage_manifest": _normalize_json_val(stage_manifest or {}),
            "extra_metadata": _normalize_json_val(extra_metadata or {}),
            "records": serialized_records,
        }

        # Transactional staging inside output_dir before atomic publish
        stage_dir = Path(tempfile.mkdtemp(prefix=".stage_", dir=str(out)))
        try:
            st_ledger = stage_dir / "ledger.json"
            atomic_write_text(
                st_ledger,
                json.dumps(ledger_payload, indent=2, sort_keys=True, allow_nan=False),
            )

            st_csv = stage_dir / "ledger_genes.csv"
            fieldnames = [
                "gene_id", "block_id", "cone_key", "fit_status", "tier", "h2_route",
                "twas_z", "twas_p", "gw_bh_pass", "selective_bh_pass", "pip", "f_stat",
                "pp_h4", "ld_eps_g", "in_pure_cs", "converged", "primary_cone_discordance",
                "glassy_ld_jamming", "has_h3_evidence", "record_digest",
            ]
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=fieldnames)
            w.writeheader()
            for r in records:
                def _fmt(val: Any) -> str:
                    if isinstance(val, MissingSentinel):
                        return val.reason.value
                    return "" if val is None else str(val)
                w.writerow({
                    "gene_id": r.gene_id,
                    "block_id": r.block_id,
                    "cone_key": r.cone_key,
                    "fit_status": r.fit_status,
                    "tier": r.tier.value,
                    "h2_route": r.h2_route or "",
                    "twas_z": _fmt(r.twas_z),
                    "twas_p": _fmt(r.twas_p),
                    "gw_bh_pass": _fmt(r.gw_bh_pass),
                    "selective_bh_pass": _fmt(r.selective_bh_pass),
                    "pip": _fmt(r.pip),
                    "f_stat": _fmt(r.f_stat),
                    "pp_h4": _fmt(r.pp_h4),
                    "ld_eps_g": _fmt(r.ld_eps_g),
                    "in_pure_cs": _fmt(r.in_pure_cs),
                    "converged": _fmt(r.converged),
                    "primary_cone_discordance": str(r.primary_cone_discordance),
                    "glassy_ld_jamming": _fmt(r.glassy_ld_jamming),
                    "has_h3_evidence": str(r.has_h3_evidence),
                    "record_digest": r.record_digest,
                })
            atomic_write_text(st_csv, buf.getvalue())

            st_dev = stage_dir / "DEVIATIONS.md"
            dev_lines = [
                f"# {study_name} — Deviations & Run Log (v{package_version})",
                "",
                "## Deviations",
            ]
            if deviations:
                dev_lines.extend(f"- {d}" for d in deviations)
            else:
                dev_lines.append("- None recorded.")
            dev_lines.extend(["", "## Informational Run Log"])
            if run_log:
                dev_lines.extend(f"- {l}" for l in run_log)
            else:
                dev_lines.append("- Standard pipeline execution.")
            atomic_write_text(st_dev, "\n".join(dev_lines) + "\n")

            st_summary = stage_dir / "MASTER_summary.txt"
            h2_genes = [
                f"{r.gene_id} ({r.tier.value})"
                for r in records
                if r.tier in (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_COLOC_ONLY, LedgerTier.H2_FINEMAP_COLOC)
            ]
            sum_lines = [
                f"=== {study_name} MASTER SUMMARY (enter_twas v{package_version}) ===",
                f"Standing Runtime Invariant: BAR_INCREMENT = {BAR_INCREMENT} | bot_MISS != 0.0",
                f"Config SHA256: {self.config_sha256()}",
                f"Scientific Result SHA256: {scientific_result_hash}",
                (
                    f"Counts: H0={tier_counts['H0']} | H1={tier_counts['H1']} | "
                    f"H2_FINEMAPPED={tier_counts['H2_FINEMAPPED']} | "
                    f"H2_COLOC_ONLY={tier_counts['H2_COLOC_ONLY']} | "
                    f"H2_FINEMAP_COLOC={tier_counts['H2_FINEMAP_COLOC']} | "
                    f"H3_Flagged={tier_counts['H3_FLAGGED']}"
                ),
                f"Genes Meeting Prespecified H2 Criteria: {', '.join(h2_genes) if h2_genes else 'None'}",
            ]
            atomic_write_text(st_summary, "\n".join(sum_lines) + "\n")

            st_meta = stage_dir / "run_meta.json"
            atomic_write_text(
                st_meta,
                json.dumps(
                    {
                        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "package_version": package_version,
                        "config_sha256": self.config_sha256(),
                        "scientific_result_hash": scientific_result_hash,
                    },
                    indent=2,
                    allow_nan=False,
                ),
            )

            manifest_files: Dict[str, Dict[str, Any]] = {}
            for p in sorted([st_ledger, st_csv, st_dev, st_summary]):
                manifest_files[p.name] = {
                    "sha256": self.sha256_file(p),
                    "bytes": p.stat().st_size,
                    "role": "OUTPUT",
                    "status": "PINNED_MATCH",
                }

            def _rel_key(cpath: Path) -> str:
                try:
                    return str(cpath.resolve().relative_to(out.resolve()))
                except ValueError:
                    return f"external/{cpath.name}"

            for role_label, paths_seq in (("INPUT", input_files), ("CACHE", cache_paths)):
                for cp in paths_seq:
                    cpath = Path(cp)
                    key = _rel_key(cpath)
                    if cpath.exists():
                        manifest_files[key] = {
                            "sha256": self.sha256_file(cpath),
                            "bytes": cpath.stat().st_size,
                            "role": role_label,
                            "status": "PINNED_MATCH",
                        }
                    else:
                        manifest_files[key] = {
                            "sha256": None,
                            "bytes": None,
                            "role": role_label,
                            "status": "PENDING_EXTERNAL",
                        }

            st_manifest = stage_dir / "cache_manifest.json"
            atomic_write_text(
                st_manifest,
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "study_name": study_name,
                        "package_version": package_version,
                        "config_sha256": self.config_sha256(),
                        "scientific_result_hash": scientific_result_hash,
                        "input_content_hashes": dict(sorted((input_content_hashes or {}).items())),
                        "files": manifest_files,
                    },
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                ),
            )

            # Atomically publish staged artifacts into output_dir (manifest published last)
            publish_order = [
                (st_ledger, out / "ledger.json"),
                (st_csv, out / "ledger_genes.csv"),
                (st_dev, out / "DEVIATIONS.md"),
                (st_summary, out / "MASTER_summary.txt"),
                (st_meta, out / "run_meta.json"),
                (st_manifest, out / "cache_manifest.json"),
            ]
            for src_p, dst_p in publish_order:
                os.replace(src_p, dst_p)
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

        return {
            "ledger_json": str(out / "ledger.json"),
            "ledger_genes_csv": str(out / "ledger_genes.csv"),
            "deviations_md": str(out / "DEVIATIONS.md"),
            "master_summary_txt": str(out / "MASTER_summary.txt"),
            "run_meta_json": str(out / "run_meta.json"),
            "cache_manifest_json": str(out / "cache_manifest.json"),
        }


def compare_ledgers(left_dir: str | Path, right_dir: str | Path) -> Dict[str, Any]:
    """Compare two exported ledger bundles using explicit scientific & provenance categories (§33)."""
    l_p = Path(left_dir)
    r_p = Path(right_dir)
    l_path = l_p if l_p.is_file() else (l_p / "ledger.json")
    r_path = r_p if r_p.is_file() else (r_p / "ledger.json")
    l_bytes = l_path.read_bytes()
    r_bytes = r_path.read_bytes()
    l_doc = json.loads(l_bytes.decode("utf-8"))
    r_doc = json.loads(r_bytes.decode("utf-8"))

    if l_bytes == r_bytes:
        category = "BYTE_IDENTICAL"
    elif l_doc.get("schema_version") != r_doc.get("schema_version"):
        category = "INCOMPATIBLE_SCHEMA"
    elif l_doc.get("scientific_result_hash") == r_doc.get("scientific_result_hash"):
        category = "SCIENTIFICALLY_IDENTICAL"
    elif l_doc.get("input_content_hashes") != r_doc.get("input_content_hashes"):
        category = "INPUT_CHANGED"
    elif l_doc.get("config_sha256") != r_doc.get("config_sha256"):
        category = "CONFIGURATION_CHANGED"
    else:
        l_tiers = {rec["gene_id"]: rec["tier"] for rec in l_doc.get("records", [])}
        r_tiers = {rec["gene_id"]: rec["tier"] for rec in r_doc.get("records", [])}
        category = "DECISION_EQUIVALENT" if l_tiers == r_tiers else "MODEL_CHANGED"

    return {
        "category": category,
        "left_scientific_hash": l_doc.get("scientific_result_hash"),
        "right_scientific_hash": r_doc.get("scientific_result_hash"),
        "left_config_sha256": l_doc.get("config_sha256"),
        "right_config_sha256": r_doc.get("config_sha256"),
        "left_n_records": len(l_doc.get("records", [])),
        "right_n_records": len(r_doc.get("records", [])),
    }


def render_html_report(ledger_json_path: str | Path, output_html_path: str | Path) -> str:
    """Render a self-contained static HTML scientific evidence report (Panels A-H, §41)."""
    doc = json.loads(Path(ledger_json_path).read_text(encoding="utf-8"))
    study = html.escape(str(doc.get("study_name", "Enter-TWAS")))
    ver = html.escape(str(doc.get("package_version", "2.0.0")))
    tc = doc.get("tier_counts", {})
    recs = doc.get("records", [])
    stages = doc.get("stage_manifest", {})

    def _fmt_val(v: Any) -> str:
        if isinstance(v, dict) and v.get("__missing__"):
            return f"BOT_MISS[{html.escape(str(v.get('reason', 'MISSING')))}]"
        if isinstance(v, float):
            return f"{v:.4g}"
        return html.escape(str(v))

    rows_html = []
    for r in recs:
        gates = r.get("gate_statuses", {})
        gate_str = ", ".join(f"{html.escape(k)}={html.escape(str(v))}" for k, v in sorted(gates.items()))
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(r.get('gene_id')))}</td>"
            f"<td>{html.escape(str(r.get('block_id')))}</td>"
            f"<td><strong>{html.escape(str(r.get('tier')))}</strong></td>"
            f"<td>{_fmt_val(r.get('twas_z'))}</td>"
            f"<td>{_fmt_val(r.get('pip'))}</td>"
            f"<td>{_fmt_val(r.get('pp_h4'))}</td>"
            f"<td>{_fmt_val(r.get('converged'))}</td>"
            f"<td><small>{gate_str}</small></td>"
            "</tr>"
        )

    stage_items = "".join(
        f"<li><code>{html.escape(str(k))}</code>: {html.escape(str(v))}</li>"
        for k, v in sorted(stages.items())
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{study} — Enter-TWAS v{ver} Scientific Evidence Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; color: #0F172A; background: #FFFFFF; margin: 40px auto; max-width: 1080px; padding: 0 24px; line-height: 1.55; }}
h1 {{ font-size: 28px; margin-bottom: 6px; }}
h2 {{ font-size: 20px; margin-top: 36px; border-bottom: 1px solid #CBD5E1; padding-bottom: 6px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 12px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #CBD5E1; vertical-align: top; }}
th {{ font-family: monospace; font-size: 12px; color: #475569; border-top: 2px solid #0F172A; }}
code {{ font-family: monospace; font-size: 12.5px; }}
.meta {{ color: #475569; font-size: 13px; font-family: monospace; }}
</style>
</head>
<body>
<h1>{study} — Scientific Evidence Report</h1>
<p class="meta">Enter-TWAS v{ver} | BAR_INCREMENT = {doc['bar_increment'] if 'bar_increment' in doc else 0} | Config SHA256: {html.escape(str(doc.get('config_sha256', ''))[:16])} | Scientific Hash: {html.escape(str(doc.get('scientific_result_hash', ''))[:16])}</p>

<h2>Panel A — Analysis Overview &amp; Tier Counts</h2>
<p>Total genes audited: <strong>{len(recs)}</strong> | H0: {tc['H0'] if 'H0' in tc else 0} | H1: {tc['H1'] if 'H1' in tc else 0} | H2_FINEMAPPED: {tc['H2_FINEMAPPED'] if 'H2_FINEMAPPED' in tc else 0} | H2_COLOC_ONLY: {tc['H2_COLOC_ONLY'] if 'H2_COLOC_ONLY' in tc else 0} | H2_FINEMAP_COLOC: {tc['H2_FINEMAP_COLOC'] if 'H2_FINEMAP_COLOC' in tc else 0} | H3 Flagged (orthogonal): {tc['H3_FLAGGED'] if 'H3_FLAGGED' in tc else 0}</p>
<ul>{stage_items}</ul>

<h2>Panels B–H — Gene-Level Association, Fine-Mapping, Colocalization &amp; Decision Audit</h2>
<table>
<thead><tr><th>Gene</th><th>Block</th><th>Tier</th><th>TWAS Z</th><th>PIP</th><th>PP.H4</th><th>Converged</th><th>Gate Decisions</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody>
</table>
</body>
</html>
"""
    out_p = Path(output_html_path)
    atomic_write_text(out_p, page)
    return str(out_p)
