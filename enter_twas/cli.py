"""Enter-TWAS v3.0.0 CLI: demo, simulate, verify-ledger, lint-ast, doctor, plan, report, compare, audit, validate-exposures, audit-instruments, audit-selection, audit-replication."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from pathlib import Path
from typing import Dict

import numpy as np

from . import __version__
from .finemap import plan_resources
from .governance import (
    EVIDENCE_POLICIES,
    verify_evidence_lattice_exhaustive,
)
from .ledger import DualLedgerExporter, compare_ledgers, render_html_report
from .pipeline import EnterTWASPipeline
from .types import (
    BAR_INCREMENT,
    BiologicalCone,
    H3ClinicalEvidence,
    LDBlockInput,
    LedgerTier,
    TypedEffect,
)


def _make_ar1_ld(p: int, rho: float = 0.75) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def run_demo(out_dir: str, seed: int = 2026) -> int:
    """Deterministic demo using true correlated RSS noise N(0, R)."""
    rng = np.random.default_rng(seed)
    p = 20
    R = _make_ar1_ld(p, 0.75)

    W1 = np.zeros((p, 2), dtype=float)
    W1[:6, 0] = [0.65, 0.50, 0.40, 0.30, 0.20, 0.10]
    W1[12:18, 1] = [0.55, 0.45, 0.35, 0.25, 0.15, 0.10]
    W1[:, 0] /= np.sqrt(float(W1[:, 0] @ R @ W1[:, 0]))
    z1 = R @ (W1[:, 0] * 7.5) + rng.multivariate_normal(np.zeros(p), R)
    blk1 = LDBlockInput("DEMO_BLK1_CAUSAL", z1, R, W1, ["G_CAUSAL", "G_BYSTANDER"], ld_alt_panel=R, n_ref=500)

    W2 = np.zeros((p, 2), dtype=float)
    W2[:6, 0] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
    W2[10:16, 1] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
    z2 = rng.multivariate_normal(np.zeros(p), R)
    blk2 = LDBlockInput("DEMO_BLK2_NULL", z2, R, W2, ["G_NULL_A", "G_NULL_B"], ld_alt_panel=R, n_ref=500)

    cone_brain = BiologicalCone("CNS-cortex", "eQTL", "adult", "disease-liability", uberon_id="UBERON:0000956")
    cone_blood = BiologicalCone("whole-blood", "pQTL", "adult", "disease-liability", uberon_id="UBERON:0000178")
    blk1.gene_cones = {"G_CAUSAL": cone_brain, "G_BYSTANDER": cone_brain}

    pipe = EnterTWASPipeline()
    out = pipe.run(
        blocks=[blk1, blk2],
        gene_f_stats={"G_CAUSAL": 32.0, "G_BYSTANDER": 18.0, "G_NULL_A": 15.0, "G_NULL_B": 12.0},
        gene_pph4={"G_CAUSAL": 0.94, "G_BYSTANDER": 0.12, "G_NULL_A": 0.95, "G_NULL_B": 0.05},
        gene_layer_effects={
            "G_CAUSAL": {
                "eQTL": TypedEffect("G_CAUSAL", 0.45, 0.08, 1e-8, cone_brain, variant_id="rs1", effect_allele="A", other_allele="G", layer="eQTL"),
                "pQTL_blood": TypedEffect("G_CAUSAL", -0.30, 0.09, 1e-3, cone_blood, variant_id="rs1", effect_allele="A", other_allele="G", layer="pQTL"),
            }
        },
        gene_h3_clinical={
            "G_CAUSAL": [H3ClinicalEvidence("G_CAUSAL", "LINCS", "DemoCompound", "Orthogonal H3 preclinical note")]
        },
        gene_sets={"DEMO_PATHWAY": ["G_CAUSAL", "G_BYSTANDER"]},
        output_dir=out_dir,
        study_name=f"Enter-TWAS-v{__version__}-Demo",
    )
    print(f"[enter-twas v{__version__} demo] Audited {len(out.ledger_records)} genes -> {out_dir}")
    for k, v in out.exported_files.items():
        print(f"  - {k}: {v}")
    return 0


def run_simulate(mode: str, n_rep: int = 40, seed: int = 2026, estimated_weights: bool = False) -> int:
    """Calibration simulation harness using true RSS noise covariance R."""
    rng = np.random.default_rng(seed)
    p = 20
    R = _make_ar1_ld(p, 0.75)
    pipe = EnterTWASPipeline()

    def _maybe_est_weights(W_true: np.ndarray, n_eqtl: int = 400) -> np.ndarray:
        if not estimated_weights:
            return W_true
        W_hat = np.zeros_like(W_true)
        L_chol = np.linalg.cholesky(R + 1e-6 * np.eye(p))
        for j in range(W_true.shape[1]):
            X_eq = rng.standard_normal((n_eqtl, p)) @ L_chol.T
            y_eq = X_eq @ W_true[:, j] + rng.normal(0.0, 1.0, size=n_eqtl)
            res = pipe.weight_fitter.fit_individual(X_eq, y_eq, run_cv=False)
            if isinstance(res.weights, np.ndarray) and float(np.linalg.norm(res.weights)) > 1e-8:
                W_hat[:, j] = res.weights
            else:
                W_hat[:, j] = W_true[:, j]
        return W_hat

    if mode == "null":
        blocks = []
        f_map: Dict[str, float] = {}
        for b in range(n_rep):
            W = np.zeros((p, 2), dtype=float)
            W[:5, 0] = rng.normal(0.5, 0.15, size=5)
            W[10:15, 1] = rng.normal(0.5, 0.15, size=5)
            W_use = _maybe_est_weights(W)
            z = rng.multivariate_normal(np.zeros(p), R)
            g0, g1 = f"NULL_{b}_G0", f"NULL_{b}_G1"
            blocks.append(LDBlockInput(f"NULL_{b}", z, R, W_use, [g0, g1], ld_alt_panel=R, n_ref=500))
            f_map[g0] = f_map[g1] = 25.0
        out = pipe.run(blocks=blocks, gene_f_stats=f_map)
        zs = [float(r.twas_z) for r in out.ledger_records if isinstance(r.twas_z, float)]
        lam_gc = float(np.median(np.array(zs) ** 2) / 0.4549364231195728)
        h2_fp = sum(1 for r in out.ledger_records if r.tier in (LedgerTier.H2_FINEMAPPED, LedgerTier.H2_FINEMAP_COLOC))
        print(f"[simulate --mode null] n_genes={len(zs)} | lambda_GC={lam_gc:.3f} | H2_FP={h2_fp}/{len(zs)}")
        return 0

    if mode == "snp-only":
        spurious_gene = 0
        for b in range(n_rep):
            W = np.zeros((p, 2), dtype=float)
            W[0:5, 0] = [0.5, 0.4, 0.3, 0.2, 0.1]
            W[10:15, 1] = [0.5, 0.4, 0.3, 0.2, 0.1]
            W_use = _maybe_est_weights(W)
            z = R[:, 0] * 8.0 + rng.multivariate_normal(np.zeros(p), R)
            blk = LDBlockInput(f"SNP_{b}", z, R, W_use, ["G_TAG", "G_NULL"], ld_alt_panel=R, n_ref=500)
            res = pipe.finemapper.run_genome_wide([blk])[0]
            pip_g = res.gene_pips["G_TAG"]
            if isinstance(pip_g, float) and pip_g >= 0.80:
                spurious_gene += 1
        print(f"[simulate --mode snp-only] Spurious gene PIP>=0.80: {spurious_gene}/{n_rep} ({spurious_gene/n_rep:.1%})")
        return 0

    hits = 0
    for b in range(n_rep):
        W = np.zeros((p, 2), dtype=float)
        W[:6, 0] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        W[12:18, 1] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
        W[:, 0] /= np.sqrt(float(W[:, 0] @ R @ W[:, 0]))
        W_use = _maybe_est_weights(W)
        z = R @ (W[:, 0] * 7.5) + rng.multivariate_normal(np.zeros(p), R)
        blk = LDBlockInput(f"GENE_{b}", z, R, W_use, ["G_CAUSAL", "G_NULL"], ld_alt_panel=R, n_ref=500)
        res = pipe.finemapper.run_genome_wide([blk])[0]
        pip_g = res.gene_pips["G_CAUSAL"]
        if isinstance(pip_g, float) and pip_g >= 0.80:
            hits += 1
    print(f"[simulate --mode gene-causal] True gene PIP>=0.80: {hits}/{n_rep} ({hits/n_rep:.1%})")
    return 0


def run_verify_ledger(ledger_dir: str) -> int:
    """Verify SHA256 manifest and BAR_INCREMENT==0 using explicit checks (safe under python -O)."""
    d = Path(ledger_dir)
    manifest_path = d / "cache_manifest.json"
    ledger_path = d / "ledger.json"

    if not manifest_path.exists():
        print(f"[verify-ledger] FAILED: missing {manifest_path}")
        return 1
    if not ledger_path.exists():
        print(f"[verify-ledger] FAILED: missing {ledger_path}")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))

    if ledger.get("bar_increment") != BAR_INCREMENT or BAR_INCREMENT != 0:
        print(f"[verify-ledger] FAILED: BAR_INCREMENT invariant violated ({ledger.get('bar_increment')}).")
        return 1

    if manifest.get("config_sha256") != ledger.get("config_sha256"):
        print("[verify-ledger] FAILED: config_sha256 mismatch between manifest and ledger.json.")
        return 1

    files_dict = manifest.get("files", {})
    required_outputs = ("ledger.json", "ledger_genes.csv", "DEVIATIONS.md", "MASTER_summary.txt")
    for req in required_outputs:
        if req not in files_dict:
            print(f"[verify-ledger] FAILED: required output {req} missing from cache_manifest.json.")
            return 1
    n_verified = 0
    for fname, info in files_dict.items():
        status = info.get("status", "PINNED_MATCH")
        if status == "PENDING_EXTERNAL":
            continue
        fp = d / fname
        if not fp.exists():
            if info.get("role", "OUTPUT") == "OUTPUT":
                print(f"[verify-ledger] FAILED: manifest output file missing: {fname}")
                return 1
            continue
        actual = DualLedgerExporter.sha256_file(fp)
        if actual != info.get("sha256"):
            print(f"[verify-ledger] FAILED: SHA256 mismatch for {fname}: {actual} != {info.get('sha256')}")
            return 1
        n_verified += 1

    print(f"[verify-ledger] PASSED ({n_verified} SHA256 hashes verified, BAR_INCREMENT=0).")
    return 0


def run_lint_ast(target: str) -> int:
    """Run AST silent-imputation guard (uses enter_core.lint when installed, else built-in ast_guard)."""
    from ._compat import ENTER_CORE_WIRED
    from .ast_guard import audit_package_ast

    if ENTER_CORE_WIRED:
        from enter_core.lint import lint_path

        vs = lint_path(target)
        if vs:
            for v in vs:
                print(v)
            return 1
        print(f"[lint-ast] clean (0 violations, enter-core backend) -> {target}")
        return 0

    report = audit_package_ast(Path(target))
    if isinstance(report, dict):
        non_empty = {k: v for k, v in report.items() if v}
        if non_empty:
            for fpath, items in non_empty.items():
                for item in items:
                    print(f"{fpath}: {item}")
            return 1
    elif report:
        for item in report:
            print(f"{item}")
        return 1
    print(f"[lint-ast] clean (0 violations, standalone backend) -> {target}")
    return 0


def run_doctor(as_json: bool = False) -> int:
    """Inspect installation health, optional backends, policies, and invariant status (§40)."""
    from ._compat import ENTER_CORE_VERSION, ENTER_CORE_WIRED

    optional_backends: Dict[str, str] = {}
    for mod_name in ("enter_core", "enter_coloc", "pytest"):
        try:
            mod = importlib.import_module(mod_name)
            optional_backends[mod_name] = str(getattr(mod, "__version__", "installed"))
        except ModuleNotFoundError:
            optional_backends[mod_name] = "NOT_INSTALLED"

    info = {
        "enter_twas_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "bar_increment": BAR_INCREMENT,
        "enter_core_wired": ENTER_CORE_WIRED,
        "enter_core_version": ENTER_CORE_VERSION,
        "optional_backends": optional_backends,
        "evidence_policies": sorted(EVIDENCE_POLICIES.keys()),
        "numpy": np.__version__,
    }
    if as_json:
        print(json.dumps(info, indent=2, sort_keys=True))
    else:
        print(f"[doctor] enter-twas v{__version__} | Python {info['python']} | BAR_INCREMENT={BAR_INCREMENT}")
        print(f"  enter-core wired : {ENTER_CORE_WIRED} ({ENTER_CORE_VERSION})")
        print(f"  optional backends: {optional_backends}")
        print(f"  evidence policies: {', '.join(info['evidence_policies'])}")
    return 0


def run_plan(n_snps: int, n_genes: int, n_blocks: int, ram_mb: float) -> int:
    """Estimate memory & runtime budget and choose dense vs implicit matvec mode (§29, §40)."""
    from .types import ResourcePlan

    m_joint = int(n_snps) + int(n_genes)
    dense_bytes = m_joint * m_joint * 8 * 2
    budget_bytes = int(float(ram_mb) * 1024 * 1024)
    use_implicit = dense_bytes > budget_bytes
    est_peak_bytes = (int(n_snps) * int(n_genes) * 8 * 4) if use_implicit else dense_bytes
    rp = ResourcePlan(
        n_blocks=int(n_blocks),
        n_features=int(m_joint),
        estimated_peak_memory_bytes=int(est_peak_bytes),
        worker_count=1,
        memory_budget_bytes=budget_bytes,
        execution_mode="implicit_matvec" if use_implicit else "dense",
        checkpoint_interval=max(1, int(n_blocks) // 10),
        approximate_computation=False,
    )
    from dataclasses import asdict
    print(json.dumps(asdict(rp), indent=2, sort_keys=True))
    return 0


def run_report(ledger_json_path: str, out_html_path: str) -> int:
    """Render a static standalone HTML report (Panels A-H) from ledger.json (§31, §40)."""
    out = render_html_report(Path(ledger_json_path), Path(out_html_path))
    print(f"[report] Wrote HTML report -> {out}")
    return 0


def run_compare(ledger_a: str, ledger_b: str) -> int:
    """Compare two ledger.json outputs for tier/PIP/policy diffs (§31, §40)."""
    diff = compare_ledgers(Path(ledger_a), Path(ledger_b))
    print(json.dumps(diff, indent=2, sort_keys=True))
    return 0


def run_audit() -> int:
    """Run exhaustive 2^12 = 4,096-state evidence lattice verification + BAR_INCREMENT check (§36, §40)."""
    res = verify_evidence_lattice_exhaustive()
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("passed") and BAR_INCREMENT == 0 else 1



def _serialize_maybe(val: object) -> object:
    from .types import MissingSentinel

    if isinstance(val, MissingSentinel):
        return {"missing": True, "reason": val.reason.value, "detail": val.detail}
    return val


def run_validate_exposures(input_path: str) -> int:
    """Validate exposure records against TWAS-01 (reject prediction weights & synthetic SEs)."""
    from .workflows import (
        ExposureInputKind,
        ExposureRecord,
        UncertaintyProvenance,
        WorkflowValidationError,
        validate_mr_exposure_records,
    )

    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    raw_records = payload["exposures"] if isinstance(payload, dict) and "exposures" in payload else payload
    allowed_raw = payload["allowed_kinds"] if isinstance(payload, dict) and "allowed_kinds" in payload else ["eqtl_marginal"]
    allowed_kinds = tuple(ExposureInputKind(k) for k in allowed_raw)

    violations = []
    n_valid = 0
    for idx, item in enumerate(raw_records):
        rec = ExposureRecord(
            gene_id=str(item["gene_id"]),
            variant_id=str(item["variant_id"]),
            effect=float(item["effect"]),
            se=item["se"] if "se" in item and item["se"] is not None else float("nan"),
            p_value=item["p_value"] if "p_value" in item and item["p_value"] is not None else float("nan"),
            input_kind=ExposureInputKind(str(item["input_kind"])),
            uncertainty_provenance=UncertaintyProvenance(
                str(item["uncertainty_provenance"]) if "uncertainty_provenance" in item else "observed"
            ),
        )
        try:
            validate_mr_exposure_records([rec], allowed_kinds=allowed_kinds)
            n_valid += 1
        except WorkflowValidationError as exc:
            violations.append(
                {
                    "index": idx,
                    "gene_id": rec.gene_id,
                    "variant_id": rec.variant_id,
                    "error_code": exc.error_code,
                    "detail": exc.detail,
                }
            )

    passed = len(violations) == 0 and len(raw_records) > 0
    out = {
        "command": "validate-exposures",
        "passed": passed,
        "n_records": len(raw_records),
        "n_valid": n_valid,
        "n_violations": len(violations),
        "violations": violations,
        "bar_increment": BAR_INCREMENT,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if passed else 1


def run_audit_instruments(input_path: str) -> int:
    """Audit LD-aware instrument selection against TWAS-02 policy."""
    from .instruments import (
        CandidateInstrument,
        InstrumentSelectionMode,
        InstrumentSelectionPolicy,
        MissingLDBehavior,
        select_instruments,
    )

    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    pol_d = payload["policy"] if "policy" in payload else {}
    policy = InstrumentSelectionPolicy(
        p_threshold=float(pol_d["p_threshold"]) if "p_threshold" in pol_d else 5e-8,
        z_threshold=float(pol_d["z_threshold"]) if "z_threshold" in pol_d and pol_d["z_threshold"] is not None else None,
        r2_threshold=float(pol_d["r2_threshold"]) if "r2_threshold" in pol_d else 0.01,
        ld_reference_id=str(pol_d["ld_reference_id"]) if "ld_reference_id" in pol_d else "",
        genome_build=str(pol_d["genome_build"]) if "genome_build" in pol_d else "GRCh38",
        ancestry=str(pol_d["ancestry"]) if "ancestry" in pol_d else "EUR",
        harmonize_alleles=bool(pol_d["harmonize_alleles"]) if "harmonize_alleles" in pol_d else True,
        min_conditional_f=float(pol_d["min_conditional_f"]) if "min_conditional_f" in pol_d else 10.0,
        missing_ld_behavior=MissingLDBehavior(str(pol_d["missing_ld_behavior"]))
        if "missing_ld_behavior" in pol_d
        else MissingLDBehavior.FAIL_CLOSED,
        distance_window_bp=int(pol_d["distance_window_bp"]) if "distance_window_bp" in pol_d else 250_000,
    )

    candidates = [
        CandidateInstrument(
            variant_id=str(c["variant_id"]),
            chrom=str(c["chrom"]),
            pos=int(c["pos"]),
            effect_allele=str(c["effect_allele"]),
            other_allele=str(c["other_allele"]),
            beta=float(c["beta"]),
            se=float(c["se"]),
            p_value=float(c["p_value"]),
            outcome_effect_allele=c["outcome_effect_allele"] if "outcome_effect_allele" in c else None,
            outcome_other_allele=c["outcome_other_allele"] if "outcome_other_allele" in c else None,
            genome_build=str(c["genome_build"]) if "genome_build" in c else "GRCh38",
            input_kind=str(c["input_kind"]) if "input_kind" in c else "eqtl_marginal",
            uncertainty_provenance=str(c["uncertainty_provenance"]) if "uncertainty_provenance" in c else "observed",
        )
        for c in payload["candidates"]
    ]

    ld_mat = np.asarray(payload["ld_matrix"], dtype=float) if "ld_matrix" in payload and payload["ld_matrix"] is not None else None
    ld_ids = payload["ld_variant_ids"] if "ld_variant_ids" in payload and payload["ld_variant_ids"] is not None else None

    try:
        report = select_instruments(candidates, policy, ld_matrix=ld_mat, ld_variant_ids=ld_ids)
    except ValueError as exc:
        out = {
            "command": "audit-instruments",
            "passed": False,
            "error": str(exc),
            "bar_increment": BAR_INCREMENT,
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return 1

    passed = report.selection_mode == InstrumentSelectionMode.LD_INDEPENDENT_MR and report.n_selected > 0
    out = {
        "command": "audit-instruments",
        "passed": passed,
        "selection_mode": report.selection_mode.value,
        "is_exploratory": report.is_exploratory,
        "n_candidate_instruments": report.n_candidate_instruments,
        "n_harmonized_instruments": report.n_harmonized_instruments,
        "n_ld_eligible": report.n_ld_eligible,
        "n_selected": report.n_selected,
        "selected_variant_ids": list(report.selected_variant_ids),
        "maximum_pairwise_r2": _serialize_maybe(report.maximum_pairwise_r2),
        "effective_instrument_rank": _serialize_maybe(report.effective_instrument_rank),
        "conditional_strength": _serialize_maybe(report.conditional_strength),
        "ld_reference_digest": report.ld_reference_digest,
        "warnings": list(report.warnings),
        "bar_increment": BAR_INCREMENT,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if passed else 1


def run_audit_selection(input_path: str) -> int:
    """Audit selection-aware multi-tissue omnibus inference (TWAS-05 / E103-07)."""
    from .tissue_inference import (
        OmnibusMethod,
        TissueAssociationRecord,
        run_selection_aware_tissue_inference,
    )
    from .types import MissingReason, MissingSentinel

    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    method = OmnibusMethod(str(payload["method"])) if "method" in payload else OmnibusMethod.ACAT
    primary_tissue = payload["primary_tissue"] if "primary_tissue" in payload else None
    fdr_alpha = float(payload["fdr_alpha"]) if "fdr_alpha" in payload else 0.05

    records = []
    for item in payload["records"]:
        p_val = (
            float(item["p_value"])
            if "p_value" in item and item["p_value"] is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "missing p_value")
        )
        beta_val = (
            float(item["beta"])
            if "beta" in item and item["beta"] is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "missing beta")
        )
        se_val = (
            float(item["se"])
            if "se" in item and item["se"] is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "missing se")
        )
        records.append(
            TissueAssociationRecord(
                gene_id=str(item["gene_id"]),
                tissue=str(item["tissue"]),
                p_value=p_val,
                beta=beta_val,
                se=se_val,
                expression_cohort_id=str(item["expression_cohort_id"]) if "expression_cohort_id" in item else "",
                outcome_cohort_id=str(item["outcome_cohort_id"]) if "outcome_cohort_id" in item else "",
                exposure_valid=bool(item["exposure_valid"]) if "exposure_valid" in item else True,
            )
        )

    rep = run_selection_aware_tissue_inference(
        records,
        prespecified_genes=payload["prespecified_genes"],
        prespecified_tissues=payload["prespecified_tissues"],
        method=method,
        primary_tissue=primary_tissue,
        fdr_alpha=fdr_alpha,
    )
    out = {
        "command": "audit-selection",
        "passed": rep.n_genes_tested > 0,
        "omnibus_method": rep.omnibus_method.value,
        "n_genes_tested": rep.n_genes_tested,
        "n_genes_bh_significant": rep.n_genes_bh_significant,
        "fdr_alpha": rep.fdr_alpha,
        "genes": {
            gid: {
                "omnibus_p": _serialize_maybe(gr.omnibus_p),
                "bh_q": _serialize_maybe(gr.bh_q),
                "n_eligible_tissues": gr.n_eligible_tissues,
                "descriptive_top_tissue": gr.descriptive_top_tissue,
                "descriptive_top_tissue_p": _serialize_maybe(gr.descriptive_top_tissue_p),
                "selection_aware": gr.selection_aware,
            }
            for gid, gr in rep.gene_results.items()
        },
        "bar_increment": BAR_INCREMENT,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if rep.n_genes_tested > 0 else 1


def run_audit_replication(input_path: str) -> int:
    """Audit true independent replication vs cross-tissue consistency (TWAS-06)."""
    from .tissue_inference import TissueAssociationRecord, compute_replication_accounting
    from .types import MissingReason, MissingSentinel

    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    nominal_alpha = float(payload["nominal_alpha"]) if "nominal_alpha" in payload else 0.05
    records = []
    genes = []
    for item in payload["records"]:
        gid = str(item["gene_id"])
        if gid not in genes:
            genes.append(gid)
        p_val = (
            float(item["p_value"])
            if "p_value" in item and item["p_value"] is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "missing p_value")
        )
        beta_val = (
            float(item["beta"])
            if "beta" in item and item["beta"] is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "missing beta")
        )
        se_val = (
            float(item["se"])
            if "se" in item and item["se"] is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "missing se")
        )
        pp_h4_val = (
            float(item["pp_h4"])
            if "pp_h4" in item and item["pp_h4"] is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "missing pp_h4")
        )
        records.append(
            TissueAssociationRecord(
                gene_id=gid,
                tissue=str(item["tissue"]),
                p_value=p_val,
                beta=beta_val,
                se=se_val,
                expression_cohort_id=str(item["expression_cohort_id"]) if "expression_cohort_id" in item else "",
                outcome_cohort_id=str(item["outcome_cohort_id"]) if "outcome_cohort_id" in item else "",
                exposure_valid=bool(item["exposure_valid"]) if "exposure_valid" in item else True,
                pp_h4=pp_h4_val,
            )
        )

    target_genes = payload["genes"] if "genes" in payload else genes
    gene_reports = {}
    any_replicated = False
    for gid in target_genes:
        acc = compute_replication_accounting(gid, records, nominal_alpha=nominal_alpha)
        if acc.n_independently_replicated_associations >= 1:
            any_replicated = True
        gene_reports[gid] = {
            "n_nominally_associated_tissues": acc.n_nominally_associated_tissues,
            "n_directionally_concordant_tissues": acc.n_directionally_concordant_tissues,
            "n_independent_expression_cohorts": acc.n_independent_expression_cohorts,
            "n_independent_outcome_cohorts": acc.n_independent_outcome_cohorts,
            "n_independently_replicated_associations": acc.n_independently_replicated_associations,
            "shared_outcome_warning": acc.shared_outcome_warning,
            "pp_h4_ignored_for_replication": acc.pp_h4_ignored_for_replication,
            "replication_classification": acc.replication_classification,
        }

    out = {
        "command": "audit-replication",
        "any_independently_replicated": any_replicated,
        "genes": gene_reports,
        "bar_increment": BAR_INCREMENT,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="enter-twas", description=f"Enter-TWAS v{__version__} CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run deterministic correlated-RSS demo")
    p_demo.add_argument("--out", default="./enter_twas_demo_out")
    p_demo.add_argument("--seed", type=int, default=2026)

    p_sim = sub.add_parser("simulate", help="Run calibration simulation harness")
    p_sim.add_argument("--mode", choices=["null", "snp-only", "gene-causal"], default="null")
    p_sim.add_argument("--n-rep", type=int, default=40)
    p_sim.add_argument("--seed", type=int, default=2026)
    p_sim.add_argument("--estimated-weights", action="store_true", help="Estimate weights from finite-sample eQTL panel")

    p_ver = sub.add_parser("verify-ledger", help="Verify SHA256 manifest and BAR_INCREMENT invariant")
    p_ver.add_argument("dir", help="Directory containing ledger.json and cache_manifest.json")

    p_lint = sub.add_parser("lint-ast", help="Scan Python source tree for silent zero-imputation patterns")
    p_lint.add_argument("target", nargs="?", default="enter_twas", help="Directory or file to lint")

    p_doc = sub.add_parser("doctor", help="Inspect installation health, optional backends, and evidence policies")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_plan = sub.add_parser("plan", help="Estimate memory/runtime budget and recommend dense vs implicit matvec")
    p_plan.add_argument("--n-snps", type=int, required=True, help="SNPs per LD block")
    p_plan.add_argument("--n-genes", type=int, required=True, help="Genes per LD block")
    p_plan.add_argument("--n-blocks", type=int, default=1, help="Number of LD blocks")
    p_plan.add_argument("--ram-mb", type=float, default=8192.0, help="Available RAM in MB")

    p_rep = sub.add_parser("report", help="Render standalone HTML audit report from ledger.json")
    p_rep.add_argument("ledger_json", help="Path to ledger.json")
    p_rep.add_argument("--out", required=True, help="Output HTML path")

    p_cmp = sub.add_parser("compare", help="Diff two ledger.json files for tier/PIP/policy regressions")
    p_cmp.add_argument("ledger_a", help="Baseline ledger.json")
    p_cmp.add_argument("ledger_b", help="Candidate ledger.json")

    sub.add_parser("audit", help="Run exhaustive 2^12=4,096 evidence lattice invariant verification")

    p_val_exp = sub.add_parser("validate-exposures", help="Validate exposure inputs against TWAS-01 (reject prediction weights & synthetic SE)")
    p_val_exp.add_argument("input_json", help="Path to exposure records JSON")

    p_aud_ins = sub.add_parser("audit-instruments", help="Audit LD-aware instrument selection against TWAS-02 policy")
    p_aud_ins.add_argument("input_json", help="Path to candidate instruments & LD JSON")

    p_aud_sel = sub.add_parser("audit-selection", help="Audit selection-aware multi-tissue omnibus inference (TWAS-05)")
    p_aud_sel.add_argument("input_json", help="Path to multi-tissue association JSON")

    p_aud_rep = sub.add_parser("audit-replication", help="Audit independent replication vs cross-tissue consistency (TWAS-06)")
    p_aud_rep.add_argument("input_json", help="Path to multi-tissue cohort association JSON")

    args = ap.parse_args()
    if args.cmd == "demo":
        return run_demo(args.out, seed=args.seed)
    if args.cmd == "simulate":
        return run_simulate(args.mode, n_rep=args.n_rep, seed=args.seed, estimated_weights=args.estimated_weights)
    if args.cmd == "verify-ledger":
        return run_verify_ledger(args.dir)
    if args.cmd == "lint-ast":
        return run_lint_ast(args.target)
    if args.cmd == "doctor":
        return run_doctor(as_json=args.as_json)
    if args.cmd == "plan":
        return run_plan(args.n_snps, args.n_genes, args.n_blocks, args.ram_mb)
    if args.cmd == "report":
        return run_report(args.ledger_json, args.out)
    if args.cmd == "compare":
        return run_compare(args.ledger_a, args.ledger_b)
    if args.cmd == "audit":
        return run_audit()
    if args.cmd == "validate-exposures":
        return run_validate_exposures(args.input_json)
    if args.cmd == "audit-instruments":
        return run_audit_instruments(args.input_json)
    if args.cmd == "audit-selection":
        return run_audit_selection(args.input_json)
    if args.cmd == "audit-replication":
        return run_audit_replication(args.input_json)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
