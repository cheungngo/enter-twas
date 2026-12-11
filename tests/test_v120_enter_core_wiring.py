"""Compatibility test module for enter-core>=0.2.0 wiring (overwrites v1.2.0 test on GitHub upload).

Automatically skips when running standalone without `enter-core` installed; executes full
wiring and Fixture A/B parity checks whenever `enter-core>=0.2.0` is present.
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np

import enter_twas
from enter_twas.experimental import (
    CAT0AncestryCurvature,
    ExperimentalWarning,
    glassy_ld_jamming_diagnostic,
)


@unittest.skipUnless(
    enter_twas.ENTER_CORE_WIRED,
    "enter-core optional extra not installed; standalone coverage runs in test_v130_wiring_and_standalone.py",
)
class TestEnterTwasV120Wiring(unittest.TestCase):
    def test_enter_core_live_handshake(self) -> None:
        import enter_core

        self.assertEqual(enter_twas.__version__, "1.4.0")
        self.assertTrue(enter_twas.ENTER_CORE_COMPAT["enter_core_wired"])
        self.assertEqual(enter_twas.ENTER_CORE_VERSION, enter_core.__version__)
        self.assertEqual(enter_twas.BAR_INCREMENT, 0)
        self.assertIs(enter_twas.harmonise_alleles, enter_twas.harmonize_alleles)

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

    def test_acat_delegation_and_v020_primitives(self) -> None:
        p = enter_twas.cauchy_acat([1e-50, 0.5, 1.0])
        self.assertIsInstance(p, float)
        self.assertLess(p, 1e-45)

        res = enter_twas.chebyshev_spectral_screen(np.eye(6), lambda_min_target=0.1, lambda_max_target=2.0)
        self.assertFalse(res.value.outside_passband)


if __name__ == "__main__":
    unittest.main()
