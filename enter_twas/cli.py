"""Enter-TWAS v2.0.0 CLI: demo, simulate, verify-ledger, lint-ast, doctor, plan, report, compare, audit (§40)."""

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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
