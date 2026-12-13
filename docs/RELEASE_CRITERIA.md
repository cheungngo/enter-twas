# Enter-TWAS v2.0.0 Release Criteria (§51)

A release of `enter-twas` is eligible for publication only when **all** gates below pass in CI and locally:

1. **Epistemic Lock (`BAR_INCREMENT == 0`):**
   - `enter_twas.BAR_INCREMENT == 0` under standard execution and `python -O`.
   - Zero `BANNED_BAR_INCREMENT_MUTATION` violations in `enter-twas lint-ast`.

2. **Missingness-Aware Discipline ($\perp_{\text{MISS}} \neq 0.0$):**
   - `enter-twas lint-ast enter_twas/` returns **0 violations** (including `ET003_NO_RETURN_NAN` and `ET007_NO_BROAD_EXCEPT_ADAPTER`).
   - `enter-twas lint-ast benchmarks/` returns **0 violations**.

3. **Formal Evidence Lattice Verification:**
   - `enter-twas audit` verifies all $2^{12} = 4,096$ predicate combinations with `passed: true` and `violations: []`.
   - Non-converged blocks, impure/missing credible sets, missing comparator LD (when required), and summary-only weights (when ceiling applies) cannot promote to `H2_FINEMAPPED` or `H2_FINEMAP_COLOC`.

4. **Test Suite Parity:**
   - `python -m unittest discover -s tests -v` passes with 0 failures/errors.
   - `python -O -m unittest discover -s tests -v` passes with 0 failures/errors.
   - `python -m pytest -v` passes with 0 failures/errors.

5. **Transactional Provenance & Reproducibility:**
   - `enter-twas demo --out <dir>` followed by `enter-twas verify-ledger <dir>` passes with all required outputs hashed.
   - `enter-twas report <dir>/ledger.json --out <dir>/report.html` renders a non-empty standalone HTML audit report.
   - Two independent demo runs with identical seed produce identical `scientific_result_hash`.

6. **Standalone Packaging:**
   - `pyproject.toml`, `CITATION.cff`, `enter_twas.__version__`, and `RunConfig().package_version` all match `"2.0.0"`.
   - Package installs cleanly with only `numpy`, `scipy`, and `pandas` (no unhosted PyPI dependencies).
