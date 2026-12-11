# Enter-TWAS (`v1.1.0`)

**Auditable, Zero-Imputation Multi-Omic TWAS Framework**

`enter-twas` is a deterministic, cone-typed, six-stage transcriptome-wide association study (TWAS) and multi-omic fine-mapping package implementing two standing runtime invariants:

1. **`BAR_INCREMENT = 0`** — Statistical calibration, Huber–Voronoi outlier resistance, BH-screened joint gene–SNP SuSiE-RSS, and monotone Pos-Split cone auditing never promote observational `H1` associations into fine-mapped (`H2_FINEMAPPED` / `H2_FINEMAP_COLOC`) or clinical (`H3`) claims without passing strict prespecified runtime gates.
2. **$\perp_{\text{MISS}} \neq 0.0$** — Missing instruments, dropped palindromic SNPs (`PALINDROMIC_DROPPED`), failed weight fits (`WEIGHT_FIT_FAILED`), degenerate geometry (`DEGENERATE_GEOMETRY`), and unevaluated diagnostics emit strict `MissingSentinel` objects (enforced at CI time by `enter_twas/ast_guard.py`, forbidding `np.nan_to_num`, `fillna(0)`, and `0.0 if is_missing(...)`).

## What Changed in `v1.1.0`

- **Strict Sentinel & AST Guard (`types.py`, `ast_guard.py`):** Added numeric `__format__` guard, `__hash__`, `lift()` sentinel-propagating helper, unified frozen `RunConfig` with `config_sha256()`, symmetric `BiologicalCone.compatible_with()`, `|`-delimited `canonical_key`, and an AST scanner blocking silent zero-coercions.
- **Harmonized I/O & External Weight Loaders (`io.py`):** Rejected `MAF` as `EAF`; validated allele-set compatibility before palindromic EAF logic (`PALINDROMIC_DROPPED`); added LD-matrix manifest reordering + sign flipping + PSD checks; added `load_predictdb_weights()` and `load_fusion_weights()`.
- **Stage 1 Weights (`weights.py`):** $O(n \log n)$ `cKDTree` + bounding-box-clipped per-section Voronoi weights (`clipped_voronoi_weights`); unpenalized intercept inside Huber objective; donor-grouped K-fold CV separating `cv_pearson_r2` and `cv_spearman_signed_r2`; $O(p^3)$ precision-matrix DENTIST filter; gene-ID-matched Huber L1000 reversal ($\delta = 2.0$).
- **Stage 2 LD Audit (`ld_audit.py`):** Fixed `cauchy_acat` $p = 1.0$ blow-up (`p_max = 0.999`); `twas_ld_sensitivity` returns `MissingSentinel(NOT_EVALUATED)` without comparator LD; calibrated `estimate_kriging_mismatch` against true $\chi^2_1$ median (`0.4549364`); direct allele-swap SNP detector (`detect_allele_swapped_snps`); Weyl-bounded `frame_perturbed_stouffer` with unsigned ACAT fallback.
- **Stage 3 Cascade (`cascade.py`):** Variant/allele alignment check, biological expected-sign map (`mQTL -> eQTL = -1`, `eQTL -> pQTL = +1`), exact $2^k$ sign-flip enumeration (`min_attainable_p`), `layer_spread`, and REML + HKSJ pooling forbidding cross-gene/cross-modality pooling and omitting $Q$/$I^2$ across quarantined cones.
- **Stage 4 Fine-Mapping (`finemap.py`):** Benjamini–Hochberg Level-1 block screen across $L$ blocks; genome-wide Empirical-Bayes group-prior EM $(\pi_{\text{gene}}, \pi_{\text{snp}})$ with per-effect $V_\ell \ge 0$ pruning; advisory TAP Onsager spectral radius $\lambda_{\max}(R_{\text{off}}^{\circ 2} \odot vv^\top)$; exports within-block gene–gene LD $\Omega = W_{\text{norm}}^\top R W_{\text{norm}}$.
- **Stage 5 Cross-Ancestry (`cat0.py`):** Unclipped `deattenuated_corr` + block-jackknife 95% CI; sign-sensitive `signed_log_bm_concordance`; explicit `DEGENERATE_ORTHANT_WEDGE` guard in experimental CAT(0).
- **Stage 6 Dual-Ledger & Pathway Engine (`ledger.py`, `genesets.py`, `cli.py`):** Single prespecified `H1` gate (`gw_bh_pass`); distinct `H2_FINEMAPPED` vs `H2_FINEMAP_COLOC` tiers; LD-aware MAGMA-style competitive GLS in `GeneSetEngine`; atomic file writes (`atomic_write_text`); full `record_digest` and input-hashed `cache_manifest.json`; non-`assert` `verify-ledger` that fails on deleted manifest files even under `python3 -O`.

## Quick Start

```bash
pip install -e .

# 1. Run all 24 unit, regression, AST-guard, and python -O tests
python3 -m unittest discover -s tests -v
python3 -O -m unittest discover -s tests -v

# 2. Run deterministic correlated-RSS demo and verify SHA-256 manifest
python3 -m enter_twas.cli demo --out results/demo_v110
python3 -O -m enter_twas.cli verify-ledger results/demo_v110

# 3. Reproduce Gates A, B, C, D and the public zero-download locus fixture
python3 benchmarks/run_benchmarks.py
python3 benchmarks/run_competitor_benchmarks.py
python3 cohorts/run_cohort_suite.py
python3 benchmarks/run_ablation_and_proofs.py
python3 fixtures/run_public_fixture.py
```

## License & Citation

MIT License. See `CITATION.cff` and `docs/Enter_TWAS_v1.1.0_Manuscript_and_SuppNote.pdf`.
