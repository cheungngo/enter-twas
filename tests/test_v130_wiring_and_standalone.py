"""v1.3.0 tests: standalone & enter-core dual-backend parity, Fixture A/B, CAT(0)/TAP quarantine, CLI lint-ast."""

from __future__ import annotations

import unittest
import warnings

import numpy as np

import enter_twas
from enter_twas.cli import run_lint_ast
from enter_twas.experimental import (
    CAT0AncestryCurvature,
    ExperimentalWarning,
    glassy_ld_jamming_diagnostic,
)


class TestEnterTwasV130(unittest.TestCase):
    def test_version_and_backend_contract(self) -> None:
        self.assertEqual(enter_twas.__version__, "1.6.0")
        self.assertEqual(enter_twas.BAR_INCREMENT, 0)
        self.assertEqual(enter_twas.ENTER_CORE_COMPAT["bar_increment"], 0)
        self.assertIs(enter_twas.harmonise_alleles, enter_twas.harmonize_alleles)
        if enter_twas.ENTER_CORE_WIRED:
            self.assertIsNotNone(enter_twas.ENTER_CORE_VERSION)
        else:
            self.assertIsNone(enter_twas.ENTER_CORE_VERSION)

    def test_cat0_and_tap_quarantined(self) -> None:
        self.assertNotIn("CAT0AncestryCurvature", enter_twas.__all__)
        self.assertNotIn("cat0_geodesic_interpolate", enter_twas.__all__)
        self.assertNotIn("glassy_ld_jamming_diagnostic", enter_twas.__all__)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _ = CAT0AncestryCurvature()
            _ = glassy_ld_jamming_diagnostic(np.eye(3))
            self.assertTrue(any(issubclass(x.category, ExperimentalWarning) for x in w))

    def test_l1000_fixture_a_and_b_dual_convention_parity(self) -> None:
        dis_a = {"g1": 2.0, "g2": 2.0, "g3": 1.0}
        drg_a = {"g1": -2.0, "g2": -2.0, "g3": -1.0}

        r_leg_a = enter_twas.score_l1000_reversal(
            dis_a, drg_a, delta=2.0, n_perm=50, sign_convention="legacy_positive"
        )
        self.assertAlmostEqual(r_leg_a["reversal_score"], 0.9, places=12)

        r_adr_a = enter_twas.score_l1000_reversal(
            dis_a, drg_a, delta=2.0, n_perm=50, sign_convention="adr003_negative"
        )
        self.assertAlmostEqual(r_adr_a["reversal_score"], -3.0, places=12)

        vals = [1.0, 1.5, 2.0, 2.5, 3.0, 1.0, 1.5, 2.0, 2.5, 3.0, 1.2, 2.2]
        dis_b = {f"G{i + 1:02d}": v for i, v in enumerate(vals)}
        drg_b = {k: -v for k, v in dis_b.items()}

        r_leg_b = enter_twas.score_l1000_reversal(
            dis_b, drg_b, delta=2.0, n_perm=50, sign_convention="legacy_positive"
        )
        self.assertAlmostEqual(r_leg_b["reversal_score"], 0.8896039603960396, places=12)

        r_adr_b = enter_twas.score_l1000_reversal(
            dis_b, drg_b, delta=2.0, n_perm=50, sign_convention="adr003_negative"
        )
        self.assertAlmostEqual(r_adr_b["reversal_score"], -2.9949999999999997, places=12)

    def test_acat_and_shared_primitives_both_backends(self) -> None:
        p = enter_twas.cauchy_acat([1e-50, 0.5, 1.0])
        self.assertIsInstance(p, float)
        self.assertLess(p, 1e-45)

        ch = enter_twas.chebyshev_spectral_screen(np.eye(6), lambda_min_target=0.1, lambda_max_target=2.0)
        self.assertFalse(ch.value.outside_passband)

        cut = enter_twas.cutoff_stability_certificate([10.0, 8.0, 2.0, 1.0], top_k=2, perturbation_radius=2.0)
        self.assertTrue(cut.value.certified_stable)

        ss = enter_twas.seesaw_coloc_power_budget(n_gwas=100000, n_eqtl=150, r2_gwas=1e-3, r2_eqtl=0.02)
        self.assertFalse(ss.value.seesaw_adequate)

        rng = np.random.default_rng(42)
        seq = enter_twas.kl_chernoff_sequential_pvalue(
            0.0, lambda r: float(r.standard_normal()), rng=rng, alpha=0.05, max_draws=1000
        )
        self.assertTrue(seq.value.stopped_early)

    def test_cli_lint_ast_clean(self) -> None:
        self.assertEqual(run_lint_ast("enter_twas"), 0)


if __name__ == "__main__":
    unittest.main()
