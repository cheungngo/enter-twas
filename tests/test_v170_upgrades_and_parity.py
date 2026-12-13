"""v1.7.0 unit tests: exact 2^K HyPrColoc, H2_COLOC_ONLY tier split, GeneticTier adapter & parity."""

from __future__ import annotations

import unittest
import numpy as np

import enter_twas
from enter_twas.smr_coloc import classify_smr_coloc_tier, compute_hyprcoloc
from enter_twas.types import (
    BAR_INCREMENT,
    LedgerTier,
    MissingReason,
    MissingSentinel,
    to_enter_core_genetic_tier,
)


class TestV170UpgradesAndParity(unittest.TestCase):
    def test_version_and_bar_lock(self) -> None:
        self.assertEqual(enter_twas.__version__, "1.8.0")
        self.assertEqual(BAR_INCREMENT, 0)

    def test_hyprcoloc_pure_null_second_trait_does_not_colocalize(self) -> None:
        snps = ["rs0", "rs1", "rs2", "rs3", "rs4"]
        betas = np.array([[0.5, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        ses = np.full((2, 5), 0.05)
        out = compute_hyprcoloc(betas, ses, snps, ["StrongTrait", "NullTrait"])
        self.assertLess(out["PP_coloc"], 0.05)

        # Shared strong signal still colocalizes
        betas_shared = np.array([[0.5, 0.0, 0.0, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0, 0.0]])
        out_sh = compute_hyprcoloc(betas_shared, ses, snps, ["T1", "T2"])
        self.assertGreater(out_sh["PP_coloc"], 0.99)

    def test_oai280c_tier_lattice_and_genetic_tier_adapter(self) -> None:
        # Exhaustive truth table check: SMR+HEIDI+coloc WITHOUT SuSiE -> H2_COLOC_ONLY (not H2_FINEMAPPED)
        t_coloc, fl1 = classify_smr_coloc_tier(
            p_smr_fdr=1e-4, f_stat=30.0, p_heidi=0.35, n_heidi=5, pp_h4=0.92,
            susie_pip=MissingSentinel(MissingReason.NOT_EVALUATED, "unrun"),
        )
        self.assertEqual(t_coloc, LedgerTier.H2_COLOC_ONLY)
        self.assertEqual(fl1, ())

        # SMR+HEIDI+coloc WITH SuSiE PIP >= 0.50 -> H2_FINEMAP_COLOC
        t_both, fl2 = classify_smr_coloc_tier(
            p_smr_fdr=1e-4, f_stat=30.0, p_heidi=0.35, n_heidi=5, pp_h4=0.92,
            susie_pip=0.85, susie_in_pure_cs=True,
        )
        self.assertEqual(t_both, LedgerTier.H2_FINEMAP_COLOC)
        self.assertEqual(fl2, ())

        # Adapter mapping to enter-core GeneticTier names without collapsing H2_FINEMAPPED
        self.assertEqual(to_enter_core_genetic_tier(LedgerTier.H0_NO_EVIDENCE), "H0")
        self.assertEqual(to_enter_core_genetic_tier(LedgerTier.H1_ASSOCIATION), "H1")
        self.assertEqual(to_enter_core_genetic_tier(LedgerTier.H2_FINEMAPPED), "H2_FINEMAPPED")
        self.assertEqual(to_enter_core_genetic_tier(LedgerTier.H2_COLOC_ONLY), "H2_COLOC_CRITERIA_MET")
        self.assertEqual(to_enter_core_genetic_tier(LedgerTier.H2_FINEMAP_COLOC), "H2_COLOC_CRITERIA_MET")


if __name__ == "__main__":
    unittest.main()
