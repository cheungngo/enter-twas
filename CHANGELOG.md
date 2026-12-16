## [3.1.0] - 2026-12-16
- Implemented Plan I (TW-1..TW-4) and Plan II (TW-5..TW-12): separated prediction weights/QTLs/instruments, palindromic harmonisation with drop counts, sample-size contract, joint gene-SNP design identifiability, unified `_compat.py` floor (`enter-core>=2.1.0`), `compatibility.toml`, and GitHub Actions CI.

# Changelog

All notable changes to `enter-twas` are documented in this file.

## [2.0.0] - 2026-12-13

### Scientific & Governance Fixes (TWAS-001 through TWAS-018)
- **TWAS-001:** Forwarded `require_comparator_ld_for_h2` and `require_convergence_for_h2` cleanly from `RunConfig` through `EnterTWASPipeline` to `DualLedgerExporter`.
- **TWAS-002:** Enforced fail-closed credible-set purity gating (`in_pure_cs is not True` blocks H2 when `require_cs_purity_for_h2=True`, including `MissingSentinel` / `None`).
- **TWAS-003:** Added convergence gating (`converged is False` or `FitStatus.FITTED_NONCONVERGED` blocks H2 when `require_convergence_for_h2=True`) and included `converged` + `ld_kriging_mismatch` in `record_digest`.
- **TWAS-004:** Removed max-pairwise-as-joint fallback in `stratify_hyprcoloc_anchor_tier`; genuine multi-trait `joint_pp` is required for `JOINT_AND_PAIRWISE_SUPPORTED`, cleanly separated from `PAIRWISE_SUPPORT_ONLY`.
- **TWAS-005:** Replaced broad `except Exception` in `smr_coloc.py` optional-backend adapters with narrow `except ModuleNotFoundError` and explicit `BackendStatus`.
- **TWAS-006:** Excluded failed or zero-norm gene weight models from `R_joint` and `z_joint` at the matrix level in `finemap.py` and tracked `fitted_gene_mask` in `run_from_files`.
- **TWAS-007:** Finalized `stage_manifest_overrides` before `export_all()` and hashed in-memory eQTL/weight matrices so `cache_manifest.json` and `ledger.json` are always complete and transactional.
- **TWAS-008 / TWAS-009:** Bound multi-block gene statistics via `GeneStatistic` under explicit `MultiBlockGenePolicy` (`predeclared_block`, `canonical_primary`, `block_level_only`) using exact block covariance.
- **TWAS-010 / TWAS-011:** Replaced `float("nan")` in `evaluate_sets_logo_oos` with typed `MissingSentinel`, added `ValidationLevel`, `non_anchor_direction`, `non_anchor_significance`, and correlation-aware Stouffer/LOGO support.
- **TWAS-012 / TWAS-013:** Removed `0.0` fallback for empty `pip_pairs` in `benchmarks/run_competitor_benchmarks.py`, labeled benchmark output `benchmark_category: "INTERNAL_ABLATION"`, and added Clopper-Pearson one-sided 95% upper confidence bounds plus resolution/abstention rates.
- **TWAS-014:** Guarded `self.ancestry_engine is None` in `pipeline.py` with explicit `SKIPPED_EXPERIMENTAL_DISABLED` status.
- **TWAS-015 / TWAS-016 / TWAS-017 / TWAS-018:** Added convergence-checked `GroupPriorFit`, `JointDesignAudit` / `GeneSNPAmbiguityReport`, canonical SNP IDs in credible sets, `RejectedCredibleSet` retention, and `joint_matvec` / `plan_resources`.

### New Capabilities
- **`enter_twas.governance`:** Separate evidence axes (`AssociationStatus`, `FineMappingStatus`, `ColocStatus`, `MolecularInterpretation`, `HeterogeneityStatus`), 7 versioned `EVIDENCE_POLICIES`, `summary_mode_evidence_ceiling()`, exhaustive $2^{12} = 4,096$-state truth-table verifier (`verify_evidence_lattice_exhaustive()`), `one_sided_upper_bound()`, `compute_resolution_rates()`, and `generate_release_readiness()`.
- **`enter_twas.ledger`:** Transactional staged export, `canonical_content_sha256()`, `compare_ledgers()`, and standalone HTML audit report (`render_html_report()`).
- **`enter_twas.weights`:** Added `WeightMethod`, `StrengthMetric`, Kish effective sample size `n_eff_voronoi`, and out-of-sample predictive `cv_pred_r2 = 1 - SSE/SST`.
- **`enter_twas.ast_guard`:** Added scientific AST rules `ET003_NO_RETURN_NAN` and `ET007_NO_BROAD_EXCEPT_ADAPTER`.
- **`enter_twas.cli`:** Added `doctor`, `plan`, `report`, `compare`, and `audit` subcommands.
- **CI:** Upgraded `.github/workflows/ci.yml` (Python 3.10–3.12, unittest, `-O`, pytest, AST lint, doctor, audit) and added `.github/workflows/invariant-checks.yml`.

## [1.8.0] - 2026-12-11
- Added `load_z_enter_twas_matrix`, matched-pair LD decoupling & MHC quarantine, `stratify_hyprcoloc_anchor_tier`, `escalate_locus_to_enter_coloc`, and `evaluate_sets_logo_oos`.

## [1.7.0] - 2026-12-09
- Added OAI-280c tier lattice parity and null-trait HyPrColoc safeguard.

## [1.6.0] - 2026-12-06
- Added Study 086S parsers, coupled kriging LD audit, AFR decoupling, and multi-ancestry SuSiE-RSS EB.

## [1.5.0] - 2026-12-03
- Added low-rank SuSiE-RSS, Marchenko-Pastur eigenvalue floor, SMR/HEIDI/coloc integration, and AST `BAR_INCREMENT` guard.

## [1.4.0] - 2026-12-01
- Full 64-char record digests, strict `verify-ledger` required-output checks, and standalone/core parity.

## [1.3.0] - 2026-11-28
- Standalone installation without unhosted PyPI dependencies and optional `enter-core` runtime wiring.

## [1.2.0] - 2026-11-25
- Initial `enter-core` integration and ADR-005 experimental quarantine.

## [1.1.0] - 2026-11-20
- Initial publication bundle with Huber-Voronoi weights, operator-norm LD audit, joint SuSiE-RSS, and dual-ledger governance.
