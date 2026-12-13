# Enter-TWAS (`v1.8.0`)

**Auditable, Zero-Imputation Multi-Omic TWAS Framework**

`enter-twas` is a deterministic, cone-typed, six-stage transcriptome-wide association study (TWAS) and multi-omic fine-mapping package implementing two standing runtime invariants:

1. **`BAR_INCREMENT = 0`** — Statistical calibration, Huber–Voronoi outlier resistance, BH-screened joint gene–SNP SuSiE-RSS, and monotone Pos-Split cone auditing never promote observational `H1` associations into fine-mapped (`H2_FINEMAPPED` / `H2_FINEMAP_COLOC`) or clinical (`H3`) claims without passing strict prespecified runtime gates.
2. **$\perp_{\text{MISS}} \neq 0.0$** — Missing instruments, dropped palindromic SNPs (`PALINDROMIC_DROPPED`), low coverage (`LOW_COVERAGE`), failed weight fits (`WEIGHT_FIT_FAILED`), degenerate geometry (`DEGENERATE_GEOMETRY`), and unevaluated diagnostics emit strict `MissingSentinel` objects (enforced at CI time by `enter-twas lint-ast`, forbidding `np.nan_to_num`, `fillna(0)`, `x or 0`, and `0.0 if is_missing(...)`).

## Dual-Backend Architecture (Standalone & `enter-core` Wired)

`enter-twas` runs out of the box with **zero external private dependencies** (`numpy`, `scipy`, `pandas` only) and automatically upgrades to the shared audited `enter-core>=0.2.0` backend when installed:

- **Standalone mode (`pip install -e .`):** Uses built-in numerically equivalent implementations in `enter_twas/_compat.py` (exact log-space ACAT, Besag–Clifford sequential stopping, ADR-003 L1000 scoring, cutoff stability certificates, and built-in AST guard).
- **Wired mode (`pip install -e .` + `pip install git+https://github.com/cheungngo/enter-core@v0.5.0`):** Delegates shared primitives and AST linting directly to `enter_core` after a strict PEP 440 version, `__distribution__ == "enter-core"`, and `BAR_INCREMENT == 0` handshake (`enter_twas.ENTER_CORE_WIRED == True`).

| Package | Version | Status | `BAR_INCREMENT` |
| --- | --- | --- | --- |
| `enter-core` | `0.5.0` | Shared audited kernel (optional extra) | `0` |
| `cgr-enter` | `5.3.0` | Spatial / meta / governance engines | `0` |
| `enter-twas` | `1.8.0` | 6-stage multi-omic TWAS & dual-ledger | `0` |

## What Changed in `v1.4.0`

- **Voronoi Clipping & L1000 Guards (`weights.py`, `types.py`):** Fixed signed edge-crossing denominators in `_clip_polygon_to_box` (eliminating boundary-vertex blow-up on regular grids), added `MissingReason.LOW_COVERAGE` and `CONE_DISCORDANT`, and guarded `is_missing(v)` before `float(v)` in `score_l1000_reversal(..., sign_convention="adr003_negative")`.
- **Pathway Engine Fail-Closed Background & BH FDR (`genesets.py`, `cli.py`):** Replaced fabricated fallback background `[0.79788456, 0.79788456]` with `MissingSentinel(MissingReason.NOT_EVALUATED)` when fewer than 2 non-set background genes exist, added Benjamini–Hochberg `q_competitive` across evaluated gene sets, and updated the CLI demo `DEMO_PATHWAY` to maintain a non-empty background.
- **Exact Two-Sided Cascade & Robust REML (`cascade.py`):** Fixed two-sided sign-flip `min_attainable_p` to exact `2 / 2^k` (`1 / 2^(k-1)`), added DerSimonian–Laird moment fallback when bounded REML does not converge, replaced silent `SE = 1.0` imputation with equal layer weighting when any retained layer lacks an SE, and mapped unknown modalities to unoriented `0` rather than `+1`.
- **SuSiE-RSS Prior Normalization & Unit-Diagonal `R_joint` (`finemap.py`):** Normalized single-effect priors so $\sum_j \pi_j + \pi_{\text{null}} = 1$, rescaled ridge-regularized `R_joint` back to unit diagonal, and aligned `RunConfig` defaults (`cs_coverage=0.95`, `require_cs_purity_for_h2=True`, `require_comparator_ld_for_h2=False`).
- **L1-Normalized Bhattacharyya Concordance & Experimental Quarantine (`cat0.py`, `pipeline.py`):** Switched `signed_log_bm_concordance` to L1-normalized $|a|, |b|$ so distinct profiles no longer saturate to `1.0`, gated `CAT0AncestryCurvature` behind `RunConfig.enable_experimental: bool = False` (importing through `.experimental`), and prevented cross-block overwrites in `cascade_results`.
- **Full 64-Character Ledger Digests & Strict Manifest Verification (`ledger.py`, `cli.py`, `types.py`):** Expanded `record_digest` to full 64-char SHA-256, verified all four required outputs (`ledger.json`, `ledger_genes.csv`, `DEVIATIONS.md`, `MASTER_summary.txt`) in `verify-ledger`, synced `package_version = "1.4.0"`, and excluded `package_version` from `RunConfig.config_sha256()`.
- **AST Guard & `_compat.py` Hardening (`ast_guard.py`, `cli.py`, `_compat.py`):** Fixed `run_lint_ast` list handling, added recursive `rglob("*.py")`, single-file linting, and `OR_ZERO_FALLBACK` detection in standalone `ast_guard.py`; upgraded standalone `kl_chernoff_sequential_pvalue` to exact **Besag–Clifford (1991)** sequential stopping, added `1 <= top_k < len(scores)` validation to `cutoff_stability_certificate`, and hardened the `enter-core` handshake with PEP 440 regex parsing.

## Quick Start

```bash
# Install standalone (zero private dependencies)
pip install -e .

# Optional: also install enter-core 0.3.0 for shared-kernel delegation
# pip install "git+https://github.com/cheungngo/enter-core@v0.5.0"

# 1. Run all unit, regression, parity, and python -O tests
#    (41/41 wired; 37 passed + 4 optional-extra skips standalone)
python3 -m unittest discover -s tests -v
python3 -O -m unittest discover -s tests -v

# 2. Run AST silent-imputation linter (0 violations)
python3 -m enter_twas.cli lint-ast enter_twas/

# 3. Run deterministic correlated-RSS demo and verify SHA-256 manifest
python3 -m enter_twas.cli demo --out results/demo_v140
python3 -O -m enter_twas.cli verify-ledger results/demo_v140

# 4. Reproduce Gates A–D and the public zero-download locus fixture
python3 benchmarks/run_benchmarks.py
python3 benchmarks/run_competitor_benchmarks.py
python3 cohorts/run_cohort_suite.py
python3 benchmarks/run_ablation_and_proofs.py
python3 fixtures/run_public_fixture.py
```

## License & Citation

MIT License. Maintained by **Ngo Cheung**. See `CITATION.cff`, `.zenodo.json`, and `docs/Enter_TWAS_v1.1.0_Manuscript_and_SuppNote.pdf`.

## What Changed in `v1.8.0` (Promoted from Study 086S & 086S-O Notebooks)

- **Allele-Aligned PLINK 1.9 LD Engine & Coupled Kriging (`ld_audit.py`):** Added pure-numpy `read_plink_ld_matrix` with strict `align_allele_sign` (exact, swapped, complement strand flip, zero-coercion mismatch drop), local vs. global `kriging_ld_eps_op_coupled` (`max_{j!=i}|R_ij| >= 0.10`), and `afr_ld_decoupling_index` ($1 - r^2_{\text{AFR}}/r^2_{\text{EUR}}$).
- **Multi-Ancestry EB SuSiE-RSS & Conditional Block Unmasking (`finemap.py`):** Added `susie_rss_eb_multi_ancestry` (Empirical-Bayes $\sigma_{0,l}^2$ grid search, ELBO convergence, `logBF >= 2.0` null-CS pruning, and Cochran $Q$ cross-ancestry heterogeneity) and `conditional_pathway_drop_block` (single/dual dense-LD block drop + Leave-One-Gene-Out polygenicity jackknife).
- **Multi-Trait Colocalization (`smr_coloc.py`):** Added `compute_hyprcoloc` (Wakefield log-ABF $K$-trait joint colocalization wired onto `enter-core>=0.5.0` with standalone fallback).
- **Composite Variant ID, Gandal 2018 & GEO Chronic-AP Parsers (`io.py`):** Added `parse_composite_varid` (`chr1_12345_A_G_b38` / `1:12345:A:G` / `rsID`), `parse_gandal2018_table_s2` (exact Wald $Z = \text{log2FC}/\text{SE}$ across SCZ/BD/ASD/MDD), and `parse_geo_series_matrix_ap` (frontal-cortex-filtered Welch $t$).
- **Ecosystem Alignment:** Synchronized `package_version = "1.8.0"` with `enter-core>=0.5.0` and `cgr-enter>=5.3.0` (`BAR_INCREMENT = 0`, zero AST guard violations).


## What's New in v1.8.0

- **`Z_enter_twas/` Multi-Tissue Matrix Loader & Bounded Discovery (`enter_twas.io`)**: Added `load_z_enter_twas_matrix()` (`>10`-byte guard, lossless `MissingSentinel(...)` parsing) and `bounded_discover_caches(..., max_depth<=2)` prohibiting recursive `os.walk`/`rglob`.
- **Matched-SNP-Pair Cross-Ancestry LD Decoupling (`enter_twas.ld_audit`)**: Added `LDDecouplingResult` and `evaluate_matched_pair_ld_decoupling()` delegating to `enter-core>=0.6.0` with explicit `HIGH_AFR_DECOUPLING`, `MHC_EPS_OP_QUARANTINED`, and `COMPLEX_HAPLOTYPE_QUARANTINED` flags.
- **Stratified HyPrColoc & `enter-coloc>=1.1.0` Escalation (`enter_twas.smr_coloc`)**: Added `stratify_hyprcoloc_anchor_tier()` (anchor-disease pairwise `PP.H4` across LDL/HDL/TG alongside joint `PP`) and `escalate_locus_to_enter_coloc()` via optional `pip install enter-twas[coloc]`.
- **Genome-Wide Out-of-Sample LOGO Engine (`enter_twas.genesets`)**: Added `evaluate_sets_logo_oos()` separating discovery-anchor stability from unbiased out-of-sample MASHR stability (`TIER_A_POLYGENIC_AXIS` vs. `TIER_B_DISCOVERY_ONLY` vs. `FAIL_NOT_PROMOTED`).
