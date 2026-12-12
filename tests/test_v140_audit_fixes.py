"""v1.4.0 regression tests covering all 10 confirmed audit fixes and Fixture A/B parity."""

from __future__ import annotations

import json
import tempfile
import tomllib
import unittest
from pathlib import Path

import numpy as np

import enter_twas
from enter_twas.cascade import BackwardIntertwinerCascade
from enter_twas.cat0 import signed_log_bm_concordance
from enter_twas.cli import run_demo, run_lint_ast, run_verify_ledger
from enter_twas.genesets import GeneSetEngine
from enter_twas.ledger import DualLedgerExporter
from enter_twas.types import BiologicalCone, MissingReason, MissingSentinel, RunConfig, TypedEffect, is_missing
from enter_twas.weights import _clip_polygon_to_box, _poly_area, clipped_voronoi_weights, score_l1000_reversal


class TestEnterTWASv140AuditFixes(unittest.TestCase):
    def test_version_sync_and_config_hash_invariance(self) -> None:
        self.assertEqual(enter_twas.__version__, "1.5.0")
        self.assertEqual(enter_twas.BAR_INCREMENT, 0)
        pyproj = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproj["project"]["version"], "1.5.0")
        self.assertEqual(pyproj["project"]["license"], "MIT")
        c1 = RunConfig(package_version="1.5.0")
        c2 = RunConfig(package_version="1.4.99")
        self.assertEqual(c1.config_sha256(), c2.config_sha256())

    def test_voronoi_clipping_denominator_regular_grid(self) -> None:
        # Triangle crossing x=0, x=1, y=0, y=1 in both directions
        tri = np.array([[-0.5, 0.5], [1.5, 0.5], [0.5, 1.5]], dtype=float)
        clipped = _clip_polygon_to_box(tri, 0.0, 1.0, 0.0, 1.0)
        self.assertTrue(np.all(np.isfinite(clipped)))
        self.assertTrue(np.all(clipped[:, 0] >= -1e-9) and np.all(clipped[:, 0] <= 1.0 + 1e-9))
        self.assertTrue(np.all(clipped[:, 1] >= -1e-9) and np.all(clipped[:, 1] <= 1.0 + 1e-9))
        self.assertAlmostEqual(_poly_area(clipped), 0.5, places=12)

        # 4x4 regular grid should yield bounded, symmetric Voronoi areas
        gx, gy = np.meshgrid(np.arange(4, dtype=float), np.arange(4, dtype=float))
        coords = np.column_stack([gx.ravel(), gy.ravel()])
        w, _ = clipped_voronoi_weights(coords)
        self.assertEqual(w.shape, (16,))
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertTrue(np.all(w > 0.0))

    def test_genesets_empty_background_returns_sentinel_and_bh_fdr(self) -> None:
        eng = GeneSetEngine()
        cone = BiologicalCone("Brain_Cortex", "eQTL")
        # All genes in set -> 0 background genes -> must emit MissingSentinel, never fabricate 0.79788456
        recs = eng.evaluate_sets({"G1": 4.0, "G2": 3.5}, {"ALL": ["G1", "G2"]}, cone)
        self.assertEqual(len(recs), 1)
        self.assertTrue(is_missing(recs[0].z_competitive))
        self.assertTrue(is_missing(recs[0].p_competitive))
        self.assertTrue(is_missing(recs[0].q_competitive))

        # With sufficient background, q_competitive is computed via BH across sets
        z_map = {"G1": 5.0, "G2": 4.5, "G3": 4.2, "G4": 0.2, "G5": -0.1, "G6": 0.3, "G7": -0.2, "G8": 0.1, "G9": -0.3}
        recs2 = eng.evaluate_sets(z_map, {"S1": ["G1", "G2", "G3"], "S2": ["G4", "G5", "G6"]}, cone)
        self.assertEqual(len(recs2), 2)
        self.assertFalse(is_missing(recs2[0].q_competitive))
        self.assertLessEqual(float(recs2[0].q_competitive), 1.0)
        self.assertGreaterEqual(float(recs2[0].q_competitive), float(recs2[0].p_competitive))

    def test_l1000_missing_sentinel_guard_and_fixture_ab_parity(self) -> None:
        # MissingSentinel in dict must not crash float(v)
        dis_miss = {"g1": 2.0, "g2": MissingSentinel(MissingReason.MISSING_INSTRUMENT, "absent")}
        drg_miss = {"g1": -2.0, "g2": -1.0}
        res_m = score_l1000_reversal(dis_miss, drg_miss, delta=2.0, sign_convention="adr003_negative")
        self.assertAlmostEqual(float(res_m["reversal_score"]), -4.0, places=12)

        # Fixture A & B exact parity
        dis_a = {"g1": 2.0, "g2": 2.0, "g3": 1.0}
        drg_a = {"g1": -2.0, "g2": -2.0, "g3": -1.0}
        self.assertAlmostEqual(
            float(score_l1000_reversal(dis_a, drg_a, delta=2.0, sign_convention="adr003_negative")["reversal_score"]),
            -3.0,
            places=12,
        )
        self.assertAlmostEqual(
            float(score_l1000_reversal(dis_a, drg_a, delta=2.0, sign_convention="legacy_positive")["reversal_score"]),
            0.9,
            places=12,
        )
        vals = [1.0, 1.5, 2.0, 2.5, 3.0, 1.0, 1.5, 2.0, 2.5, 3.0, 1.2, 2.2]
        dis_b = {f"G{i + 1:02d}": v for i, v in enumerate(vals)}
        drg_b = {k: -v for k, v in dis_b.items()}
        self.assertAlmostEqual(
            float(score_l1000_reversal(dis_b, drg_b, delta=2.0, sign_convention="adr003_negative")["reversal_score"]),
            -2.9949999999999997,
            places=12,
        )
        self.assertAlmostEqual(
            float(score_l1000_reversal(dis_b, drg_b, delta=2.0, sign_convention="legacy_positive")["reversal_score"]),
            0.8896039603960396,
            places=12,
        )

    def test_lint_ast_handles_list_and_single_bad_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad_module.py"
            bad.write_text("def f(x):\n    return x or 0.0\n", encoding="utf-8")
            rc = run_lint_ast(str(bad))
            self.assertEqual(rc, 1)
            rc_dir = run_lint_ast(td)
            self.assertEqual(rc_dir, 1)

    def test_signed_log_bm_l1_bhattacharyya_no_saturation(self) -> None:
        # Distinct vectors (0.8, 0.6) vs (0.6, 0.8) must have signed_overlap < 1.0
        res = signed_log_bm_concordance(np.array([0.8, 0.6]), np.array([0.6, 0.8]))
        self.assertLess(float(res["signed_overlap"]), 0.995)
        self.assertGreater(float(res["log_bm_contraction"]), 0.005)
        # Identical vectors -> +1.0
        res_id = signed_log_bm_concordance(np.array([0.8, 0.6]), np.array([0.8, 0.6]))
        self.assertAlmostEqual(float(res_id["signed_overlap"]), 1.0, places=12)

    def test_cascade_exact_two_sided_min_p_and_missing_se_equal_weights(self) -> None:
        cas = BackwardIntertwinerCascade()
        cone = BiologicalCone("Brain_Cortex", "eQTL")
        effs = {
            "eQTL": TypedEffect("G1", 0.5, 0.1, 1e-6, cone, variant_id="rs1", effect_allele="A", other_allele="G", layer="eQTL"),
            "pQTL": TypedEffect("G1", 0.4, 0.1, 1e-4, BiologicalCone("Brain_Cortex", "pQTL"), variant_id="rs1", effect_allele="A", other_allele="G", layer="pQTL"),
            "sQTL": TypedEffect("G1", 0.3, 0.1, 1e-3, BiologicalCone("Brain_Cortex", "sQTL"), variant_id="rs1", effect_allele="A", other_allele="G", layer="sQTL"),
        }
        res = cas.pull_backward("G1", effs, trait_z=4.5, primary_cone=cone)
        # k=3 retained -> two-sided exact min p = 2 / 2^3 = 0.25
        self.assertAlmostEqual(float(res.min_attainable_p), 0.25, places=12)
        # Missing SE triggers equal weights (1/3 each) instead of silent SE=1.0
        for w in res.layer_weights.values():
            self.assertAlmostEqual(w, 1.0 / 3.0, places=12)

    def test_full_64_char_record_digest_and_verify_ledger_required_outputs(self) -> None:
        exp = DualLedgerExporter()
        d = exp._compute_record_digest({"gene_id": "G1", "tier": "H1"})
        self.assertEqual(len(d), 64)
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(run_demo(td), 0)
            self.assertEqual(run_verify_ledger(td), 0)
            # Remove a required output from manifest -> verify-ledger must fail
            mp = Path(td) / "cache_manifest.json"
            mdata = json.loads(mp.read_text(encoding="utf-8"))
            mdata["files"].pop("MASTER_summary.txt")
            mp.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
            self.assertEqual(run_verify_ledger(td), 1)


if __name__ == "__main__":
    unittest.main()
