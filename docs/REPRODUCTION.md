# Enter-TWAS `v1.1.0` Reproduction Guide

All empirical benchmarks, figures, and SHA-256 ledger manifests archived in `results/` can be reproduced deterministically offline from a clean Python $\ge 3.9$ environment (`numpy`, `scipy`, `pandas`, `matplotlib`):

```bash
# 1. Verify all 24 unit, regression, AST-guard, and python -O tests
python3 -m unittest discover -s tests -v
python3 -O -m unittest discover -s tests -v

# 2. Reproduce Gates A, B, C, D
python3 benchmarks/run_benchmarks.py             # -> results/gate_a_v110/
python3 benchmarks/run_competitor_benchmarks.py  # -> results/gate_b_v110/
python3 cohorts/run_cohort_suite.py              # -> results/gate_c_v110/
python3 benchmarks/run_ablation_and_proofs.py    # -> results/gate_d_v110/

# 3. Reproduce Public Zero-Download Locus Fixture & CLI Demo
python3 fixtures/run_public_fixture.py           # -> results/public_fixture_v110/
python3 -m enter_twas.cli demo --out results/demo_v110

# 4. Verify SHA-256 ledger manifests under python3 -O
python3 -O -m enter_twas.cli verify-ledger results/demo_v110
python3 -O -m enter_twas.cli verify-ledger results/public_fixture_v110

# 5. Regenerate all 4 300-DPI manuscript figures
python3 make_figures_v110.py                     # -> results/figures_v110/
```
