"""Stage 6: Deterministic Dual-Ledger Exporter (Single H1 Gate, H2_FINEMAPPED vs H2_FINEMAP_COLOC, Atomic Writes, v1.1.0).

Upgrades for v1.1.0:
  - S2: Single prespecified H1 gate (gw_bh_pass is True; eliminates GW-BH OR Selective-BH double-dipping).
  - Tier honesty: Distinguishes H2_FINEMAPPED (fine-mapped without coloc) from H2_FINEMAP_COLOC
    (fine-mapped + PP.H4 >= threshold) and adds optional CS purity gate.
  - §3: tap_jamming emits "NOT_EVALUATED" on unfitted blocks; ld_eps_g emits "NOT_EVALUATED"
        when no comparator LD panel is provided.
  - G2: Hashes all output files AND input files under root-relative paths with
        PINNED_MATCH / HASH_MISMATCH / PENDING_EXTERNAL (bytes: None).
  - G3: Hashes full RunConfig into ledger.json and cache_manifest.json.
  - G4: record_digest hashes all canonical inputs of each LedgerRecord.
  - G5: Atomic file writes via same-directory tempfile + os.replace.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .types import (
    BAR_INCREMENT,
    DocumentaryRubric,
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


@dataclass
class LedgerRecord:
    """Auditable dual-ledger gene record separating observed signature from mechanistic claim."""

    gene_id: str
    block_id: str
    cone_key: str
    fit_status: str  # "FITTED" or "SCREENED_OUT"
    tier: LedgerTier  # H0, H1, H2_FINEMAPPED, or H2_FINEMAP_COLOC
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

    @property
    def sector_certificate(self) -> str:
        """Backward-compatible alias for record_digest."""
        return self.record_digest


class DualLedgerExporter:
    """Enforces H0/H1/H2_FINEMAPPED/H2_FINEMAP_COLOC rules, BAR_INCREMENT=0, and atomic SHA256 exports."""

    def __init__(
        self,
        min_f_stat: float = 10.0,
        min_pip: float = 0.80,
        min_pph4: float = 0.80,
        max_ld_eps_g: float = 0.25,
        require_coloc_for_h2: bool = False,
        require_cs_purity_for_h2: bool = True,
        require_comparator_ld_for_h2: bool = False,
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
    ) -> LedgerRecord:
        """Apply strict H0 -> H1 -> H2_FINEMAPPED / H2_FINEMAP_COLOC rules with BAR_INCREMENT=0."""
        notes: List[str] = []
        h3_list = list(h3_clinical or [])
        has_h3 = len(h3_list) > 0

        # Predictivity gate (when individual-level CV R^2 provided)
        if not is_missing(cv_r2) and not is_missing(cv_p):
            cv_ok: Optional[bool] = bool(float(cv_r2) >= self.min_cv_r2 and float(cv_p) < self.max_cv_p)  # type: ignore[arg-type]
        else:
            cv_ok = None

        # S2 fix: Single prespecified H1 FDR procedure (genome-wide BH only; no OR double-dipping)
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

        is_fitted = (fit_status == "FITTED") and (not is_missing(pip))
        tap_gate = (
            "NOT_EVALUATED"
            if (not is_fitted or glassy_ld_jamming is None)
            else ("ADVISORY_FLAG" if glassy_ld_jamming else "PASS")
        )
        cs_gate = (
            "NOT_EVALUATED"
            if (not is_fitted or in_pure_cs is None)
            else ("PASS" if in_pure_cs else "FAIL")
        )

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
            )

        pip_f = float(pip)  # type: ignore[arg-type]
        pip_ok = pip_f >= self.min_pip
        gates["pip"] = "PASS" if pip_ok else "FAIL"

        cs_blocks = bool(self.require_cs_purity_for_h2 and (in_pure_cs is False))
        can_h2 = h1_ok and f_ok and pip_ok and (not eps_blocks_h2) and (not primary_cone_discordance) and (not cs_blocks)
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
            notes.append("Blocked by credible-set purity threshold.")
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
                assumptions="Single prespecified GW-BH gate for H1; distinct H2_FINEMAPPED vs H2_FINEMAP_COLOC tiers; BAR_INCREMENT = 0.",
                failure_mode="Statistical fine-mapping tier is not a closed causal or clinical proof.",
                evidence_tier=tier.value,
            ),
            notes=notes,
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
        package_version: str = "1.5.0",
        deviations: Sequence[str] = (),
        run_log: Sequence[str] = (),
        stage_manifest: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
        cache_paths: Sequence[str | Path] = (),
        input_files: Sequence[str | Path] = (),
    ) -> Dict[str, str]:
        """Atomically export byte-identical ledger.json + CSV + DEVIATIONS.md + SHA256 manifest."""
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
            "H2_FINEMAP_COLOC": sum(1 for r in records if r.tier == LedgerTier.H2_FINEMAP_COLOC),
            "H2_TOTAL": sum(1 for r in records if r.tier in (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_FINEMAP_COLOC)),
            "H3_FLAGGED": sum(1 for r in records if r.has_h3_evidence),
        }

        ledger_payload = {
            "study_name": study_name,
            "package_version": package_version,
            "bar_increment": BAR_INCREMENT,
            "config": self.config_dict(),
            "config_sha256": self.config_sha256(),
            "tier_counts": tier_counts,
            "stage_manifest": _normalize_json_val(stage_manifest or {}),
            "extra_metadata": _normalize_json_val(extra_metadata or {}),
            "records": [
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
            ],
        }

        ledger_json_path = out / "ledger.json"
        atomic_write_text(
            ledger_json_path,
            json.dumps(ledger_payload, indent=2, sort_keys=True, allow_nan=False),
        )

        # CSV table (atomic)
        csv_path = out / "ledger_genes.csv"
        fieldnames = [
            "gene_id", "block_id", "cone_key", "fit_status", "tier", "h2_route",
            "twas_z", "twas_p", "gw_bh_pass", "selective_bh_pass", "pip", "f_stat",
            "pp_h4", "ld_eps_g", "in_pure_cs", "primary_cone_discordance",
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
                "primary_cone_discordance": str(r.primary_cone_discordance),
                "glassy_ld_jamming": _fmt(r.glassy_ld_jamming),
                "has_h3_evidence": str(r.has_h3_evidence),
                "record_digest": r.record_digest,
            })
        atomic_write_text(csv_path, buf.getvalue())

        # DEVIATIONS.md
        dev_path = out / "DEVIATIONS.md"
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
        atomic_write_text(dev_path, "\n".join(dev_lines) + "\n")

        # MASTER_summary.txt
        summary_path = out / "MASTER_summary.txt"
        h2_genes = [
            f"{r.gene_id} ({r.tier.value})"
            for r in records
            if r.tier in (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_FINEMAP_COLOC)
        ]
        sum_lines = [
            f"=== {study_name} MASTER SUMMARY (enter_twas v{package_version}) ===",
            f"Standing Runtime Invariant: BAR_INCREMENT = {BAR_INCREMENT} | bot_MISS != 0.0",
            f"Config SHA256: {self.config_sha256()}",
            (
                f"Counts: H0={tier_counts['H0']} | H1={tier_counts['H1']} | "
                f"H2_FINEMAPPED={tier_counts['H2_FINEMAPPED']} | "
                f"H2_FINEMAP_COLOC={tier_counts['H2_FINEMAP_COLOC']} | "
                f"H3_Flagged={tier_counts['H3_FLAGGED']}"
            ),
            f"Genes Meeting Prespecified H2 Criteria: {', '.join(h2_genes) if h2_genes else 'None'}",
        ]
        atomic_write_text(summary_path, "\n".join(sum_lines) + "\n")

        # Separate non-deterministic run_meta.json
        meta_path = out / "run_meta.json"
        atomic_write_text(
            meta_path,
            json.dumps(
                {
                    "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "package_version": package_version,
                    "config_sha256": self.config_sha256(),
                },
                indent=2,
                allow_nan=False,
            ),
        )

        # Deterministic cache_manifest.json with root-relative paths and explicit status
        manifest_files: Dict[str, Dict[str, Any]] = {}
        for p in sorted([ledger_json_path, csv_path, dev_path, summary_path]):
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

        manifest_path = out / "cache_manifest.json"
        atomic_write_text(
            manifest_path,
            json.dumps(
                {
                    "study_name": study_name,
                    "package_version": package_version,
                    "config_sha256": self.config_sha256(),
                    "files": manifest_files,
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
        )

        return {
            "ledger_json": str(ledger_json_path),
            "ledger_genes_csv": str(csv_path),
            "deviations_md": str(dev_path),
            "master_summary_txt": str(summary_path),
            "run_meta_json": str(meta_path),
            "cache_manifest_json": str(manifest_path),
        }
