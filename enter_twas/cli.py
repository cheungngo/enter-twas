"""Enter-TWAS v1.1.0 CLI: demo (true RSS noise), simulate (true R noise + optional finite-sample weights), verify-ledger (no assert)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

from . import __version__
from .ledger import DualLedgerExporter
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
    """Deterministic demo using true correlated RSS noise N(0, R) (D6 fix: no R*0.15 or *0.4 scaling)."""
    rng = np.random.default_rng(seed)
    p = 20
    R = _make_ar1_ld(p, 0.75)

    # Block 1: Causal gene G_CAUSAL + bystander G_BYSTANDER
    W1 = np.zeros((p, 2), dtype=float)
    W1[:6, 0] = [0.65, 0.50, 0.40, 0.30, 0.20, 0.10]
    W1[12:18, 1] = [0.55, 0.45, 0.35, 0.25, 0.15, 0.10]
    W1[:, 0] /= np.sqrt(float(W1[:, 0] @ R @ W1[:, 0]))
    z1 = R @ (W1[:, 0] * 7.5) + rng.multivariate_normal(np.zeros(p), R)
    blk1 = LDBlockInput("DEMO_BLK1_CAUSAL", z1, R, W1, ["G_CAUSAL", "G_BYSTANDER"], ld_alt_panel=R, n_ref=500)

    # Block 2: Pure null block (true correlated RSS noise N(0, R), no artificial 0.4 damping)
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
        study_name="Enter-TWAS-v1.4.0-Demo",
    )
    print(f"[enter-twas v{__version__} demo] Audited {len(out.ledger_records)} genes -> {out_dir}")
    for k, v in out.exported_files.items():
        print(f"  - {k}: {v}")
    return 0


def run_simulate(mode: str, n_rep: int = 40, seed: int = 2026, estimated_weights: bool = False) -> int:
    """Calibration simulation harness using true RSS noise covariance R (D6 fix)."""
    rng = np.random.default_rng(seed)
    p = 20
    R = _make_ar1_ld(p, 0.75)
    pipe = EnterTWASPipeline()

    def _maybe_est_weights(W_true: np.ndarray, n_eqtl: int = 400) -> np.ndarray:
        if not estimated_weights:
            return W_true
        # Simulate finite-sample eQTL weight estimation noise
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
            # True RSS noise N(0, R) (not R * 0.15!)
            z = R[:, 0] * 8.0 + rng.multivariate_normal(np.zeros(p), R)
            blk = LDBlockInput(f"SNP_{b}", z, R, W_use, ["G_TAG", "G_NULL"], ld_alt_panel=R, n_ref=500)
            res = pipe.finemapper.run_genome_wide([blk])[0]
            pip_g = res.gene_pips["G_TAG"]
            if isinstance(pip_g, float) and pip_g >= 0.80:
                spurious_gene += 1
        print(f"[simulate --mode snp-only] Spurious gene PIP>=0.80: {spurious_gene}/{n_rep} ({spurious_gene/n_rep:.1%})")
        return 0

    # gene-causal
    hits = 0
    for b in range(n_rep):
        W = np.zeros((p, 2), dtype=float)
        W[:6, 0] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        W[12:18, 1] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.1]
        W[:, 0] /= np.sqrt(float(W[:, 0] @ R @ W[:, 0]))
        W_use = _maybe_est_weights(W)
        # True RSS noise N(0, R) (not R * 0.20!)
        z = R @ (W[:, 0] * 7.5) + rng.multivariate_normal(np.zeros(p), R)
        blk = LDBlockInput(f"GENE_{b}", z, R, W_use, ["G_CAUSAL", "G_NULL"], ld_alt_panel=R, n_ref=500)
        res = pipe.finemapper.run_genome_wide([blk])[0]
        pip_g = res.gene_pips["G_CAUSAL"]
        if isinstance(pip_g, float) and pip_g >= 0.80:
            hits += 1
    print(f"[simulate --mode gene-causal] True gene PIP>=0.80: {hits}/{n_rep} ({hits/n_rep:.1%})")
    return 0


def run_verify_ledger(ledger_dir: str) -> int:
    """G1 fix: Verify SHA256 manifest and BAR_INCREMENT==0 using explicit checks (never assert; safe under python -O)."""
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
            # External inputs recorded under external/<name> are not in output dir; only fail on missing OUTPUT/local files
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

    args = ap.parse_args()
    if args.cmd == "demo":
        return run_demo(args.out, seed=args.seed)
    if args.cmd == "simulate":
        return run_simulate(args.mode, n_rep=args.n_rep, seed=args.seed, estimated_weights=args.estimated_weights)
    if args.cmd == "verify-ledger":
        return run_verify_ledger(args.dir)
    if args.cmd == "lint-ast":
        return run_lint_ast(args.target)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
