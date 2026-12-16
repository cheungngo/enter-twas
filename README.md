# Enter-TWAS (`enter-twas` v3.1.0 — ENTER-SIS 2.0)

**Auditable, missingness-aware multi-omic TWAS framework** with Huber-Voronoi cis-eQTL weights, operator-norm LD auditing, BH-screened group-prior empirical-Bayes joint gene+SNP SuSiE-RSS fine-mapping, formal evidence-lattice governance, and deterministic dual-ledger provenance.

- **Missingness-aware (no silent zero imputation):** Missing instruments, unharmonized alleles, failed weight fits, non-converged fine-mapping blocks, and uncomputed metrics are represented by typed `MissingSentinel` values ($\perp_{\text{MISS}} \neq 0.0$), never silently coerced to `0.0` or `float("nan")`.
- **Standalone & ecosystem-ready:** Installs cleanly with only `numpy`, `scipy`, and `pandas` (zero unhosted PyPI dependencies), and automatically integrates with optional `enter-core>=2.0.0` and `enter-coloc>=1.1.0` when present.
- **Epistemic lock:** `BAR_INCREMENT = 0` is enforced at runtime and statically via `enter-twas lint-ast`.

---

## Installation

```bash
# Standalone (recommended for CI and air-gapped environments)
pip install -e .

# With development/test extras
pip install -e ".[dev]"

# Optional Enter ecosystem integrations (when installed locally or from internal registry)
pip install -e ".[core,coloc]"
```

Verify your installation and run the exhaustive 4,096-state evidence-lattice invariant check:

```bash
enter-twas doctor
enter-twas audit
enter-twas lint-ast enter_twas/
```

---

## Core Pipeline & Scientific Architecture

1. **Stage 1 — Cis-eQTL Weights (`enter_twas.weights`):**
   - Individual-level proximal Huber + elastic-net FISTA with unpenalized intercept, IRLS MAD scale, grouped K-fold CV (`cv_pearson_r2`, `cv_spearman_signed_r2`, predictive `cv_pred_r2 = 1 - SSE/SST`), and clipped Voronoi spatial weights (`n_eff_voronoi`).
   - Summary-level elastic-net FISTA with $O(p^3)$ precision-matrix DENTIST filtering and PolyFun-style S2O prior factors.
   - Explicit `WeightMethod` and `StrengthMetric` provenance on every `WeightFitResult`.

2. **Stage 2 — Operator-Norm LD & Allele-Swap Audit (`enter_twas.ld_audit`):**
   - Frame-perturbed Stouffer Weyl bounds, unsigned Cauchy ACAT (`cauchy_acat`), Li-Ji effective tests, kriging LD mismatch (`kriging_ld_eps_op_coupled`), allele-swap detection, and AFR/EUR/EAS LD decoupling (`afr_ld_decoupling_index`).
   - Monomorphic / zero-variance reference variants are detected fail-closed in `LDBlockInput.get_ld_ref()`.

3. **Stage 3 — Joint Gene+SNP Fine-Mapping (`enter_twas.finemap`):**
   - BH-screened group-prior empirical-Bayes `TowerCutJointSuSiE` with convergence-checked `GroupPriorFit` (replacing fixed iteration counts), `JointDesignAudit` / `GeneSNPAmbiguityReport`, canonical SNP IDs in credible sets, `RejectedCredibleSet` retention, and `joint_matvec` / `plan_resources` for memory-budgeted execution.
   - Failed or zero-norm gene weight models are excluded from `R_joint` and `z_joint` at the matrix level (never inserted as zero columns).

4. **Stage 4 — SMR/HEIDI & Multi-Trait Colocalization (`enter_twas.smr_coloc`):**
   - Sparse SMR/HEIDI (`compute_smr_heidi_sparse`), `classify_heidi_status` (`HeterogeneityStatus`), ABF colocalization (`compute_coloc_abf`), genuine multi-trait `compute_hyprcoloc`, and strict `stratify_hyprcoloc_anchor_tier` (`JOINT_AND_PAIRWISE_SUPPORTED` vs `PAIRWISE_SUPPORT_ONLY`).
   - Narrow `ModuleNotFoundError` backend dispatch with explicit `BackendStatus` and `ColocEvidence` transfer contract (`build_coloc_evidence`).

5. **Stage 5 — Multi-Omic Cascade & Gene-Set Enrichment (`enter_twas.cascade`, `enter_twas.genesets`):**
   - Backward intertwiner cascade with REML/HKSJ pooling within `BiologicalCone` boundaries.
   - LD-aware GLS gene-set enrichment and correlation-aware leave-one-gene-out (`evaluate_sets_logo_oos`) with `ValidationLevel` and `MissingSentinel` outputs (never raw `NaN`).

6. **Stage 6 — Formal Evidence Governance & Dual-Ledger Export (`enter_twas.governance`, `enter_twas.ledger`):**
   - Separate evidence axes (`AssociationStatus`, `FineMappingStatus`, `ColocStatus`, `MolecularInterpretation`, `HeterogeneityStatus`), 7 versioned `EVIDENCE_POLICIES`, and fail-closed H2 gates (`require_comparator_ld_for_h2`, `require_cs_purity_for_h2`, `require_convergence_for_h2`, and `summary_mode_evidence_ceiling`).
   - Transactional staged dual-ledger export (`ledger.json`, `ledger_genes.csv`, `DEVIATIONS.md`, `MASTER_summary.txt`, `run_meta.json`, `cache_manifest.json`) with canonical content SHA256, `compare_ledgers()`, and standalone HTML report rendering (`render_html_report()`).

7. **Quarantined Experimental Diagnostics (`enter_twas.experimental`):**
   - BHV CAT(0) ancestry curvature and TAP spin-glass jamming are strictly quarantined per ADR-005 and emit `ExperimentalWarning`; they never gate ledger tiers.

---

## CLI Reference

```bash
# Deterministic correlated-RSS demo + dual-ledger export
enter-twas demo --out ./demo_out

# Verify SHA256 manifest, required outputs, and BAR_INCREMENT == 0 (safe under python -O)
enter-twas verify-ledger ./demo_out

# Render standalone HTML audit report (Panels A-H)
enter-twas report ./demo_out/ledger.json --out ./demo_out/report.html

# Compare two ledger.json runs for tier/PIP/policy regressions
enter-twas compare ./baseline/ledger.json ./candidate/ledger.json

# Estimate memory/runtime budget and dense vs implicit matvec mode
enter-twas plan --n-snps 4000 --n-genes 40 --n-blocks 50 --ram-mb 8192

# Run calibration simulations (null | snp-only | gene-causal)
enter-twas simulate --mode null --n-rep 40 --estimated-weights

# Run AST silent-coercion & adapter guard
enter-twas lint-ast enter_twas/

# Inspect environment health & verify all 4,096 evidence-lattice states
enter-twas doctor --json
enter-twas audit

# ENTER-SIS 2.0 (v3.1.0) workflow, instrument, selection & replication audits
enter-twas validate-exposures exposures.json
enter-twas audit-instruments instruments.json
enter-twas audit-selection tissues.json
enter-twas audit-replication replication.json
```

---

## Testing & Verification

```bash
python -m unittest discover -s tests -v
python -O -m unittest discover -s tests -v
python -m pytest -v
python -m enter_twas.cli lint-ast enter_twas/
python -m enter_twas.cli audit
```

See [CHANGELOG.md](CHANGELOG.md) for full release history and [docs/RELEASE_CRITERIA.md](docs/RELEASE_CRITERIA.md) for v2.0.0 release gates.

## v3.1.0 (ENTER-SIS 2.0 Plan I & II Complete)
- Added `enter_twas.plan_ii_contracts`: strict `PredictionWeightSet`/`MarginalQTLStatistics`/`InstrumentSet` separation (TW-1/TW-5/TW-6), `align_alleles_palindromic` with explicit drop counts (TW-2), `SampleSizeContract` (TW-10), and `audit_joint_gene_snp_identifiability` (TW-12).
- Unified `MIN_ENTER_CORE_VERSION = "2.1.0"` across `_compat.py`, `pyproject.toml`, `__init__.py`, and `compatibility.toml` (TW-3); added `.github/workflows/ci.yml`.
- Note: historical bundled manuscripts in `docs/` (`v1.1.0`, `v1.3.0`) are preserved as version-labeled archival references.
