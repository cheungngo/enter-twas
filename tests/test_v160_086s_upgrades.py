"""Unit tests for enter-twas v1.6.0 upgrades promoted from Study 086S / 086S-O."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import enter_twas
from enter_twas import (
    BAR_INCREMENT,
    afr_ld_decoupling_index,
    align_allele_sign,
    audit_package_ast,
    compute_hyprcoloc,
    conditional_pathway_drop_block,
    is_missing,
    kriging_ld_eps_op_coupled,
    parse_composite_varid,
    parse_gandal2018_table_s2,
    parse_geo_series_matrix_ap,
    read_plink_ld_matrix,
    susie_rss_eb_multi_ancestry,
)


def _pack_snp(genos: list[int]) -> bytes:
    out_b = bytearray()
    cmap = {2: 0, 1: 2, 0: 3}
    for i in range(0, len(genos), 4):
        b = 0
        for j in range(4):
            if i + j < len(genos):
                b |= cmap[genos[i + j]] << (2 * j)
        out_b.append(b)
    return bytes(out_b)


class TestEnterTwasV160(unittest.TestCase):
    def test_version_and_ast_clean(self) -> None:
        self.assertEqual(enter_twas.__version__, "1.6.0")
        self.assertEqual(BAR_INCREMENT, 0)
        vs = audit_package_ast(Path(enter_twas.__file__).resolve().parent)
        self.assertEqual(vs, [], f"AST violations: {vs}")

    def test_plink_aligned_coupled_kriging_afr(self) -> None:
        self.assertEqual(align_allele_sign("A", "G", "A", "G"), 1)
        self.assertEqual(align_allele_sign("G", "A", "A", "G"), -1)
        with tempfile.TemporaryDirectory(prefix="et_pl_") as td:
            pref = Path(td) / "toy"
            Path(f"{pref}.fam").write_text("\n".join(f"F{i} I{i} 0 0 1 -9" for i in range(24)) + "\n", encoding="utf-8")
            Path(f"{pref}.bim").write_text("16 rsA 0 100 A G\n16 rsB 0 200 C T\n16 rsC 0 300 G A\n", encoding="utf-8")
            Path(f"{pref}.bed").write_bytes(b"\x6c\x1b\x01" + _pack_snp([2, 2, 1, 0] * 6) + _pack_snp([0, 0, 1, 2] * 6) + _pack_snp([2, 0, 2, 0] * 6))
            R_al, m = read_plink_ld_matrix(pref, ["rsA", "rsB", "rsC"], ea_vec=["A", "T", "G"], nea_vec=["G", "C", "A"])
            self.assertIsNotNone(R_al)
            self.assertEqual(m["n_flipped"], 1)
            self.assertGreater(float(R_al[0, 1]), 0.95)

        R = np.eye(4)
        R[0, 1] = R[1, 0] = 0.9
        kc = kriging_ld_eps_op_coupled(R, np.array([5.0, 4.9, 0.1, -3.5]), r_thr=0.1)
        self.assertEqual(kc["n_coupled"], 2)
        self.assertLess(kc["eps_op_coupled"], kc["eps_op_global"])
        self.assertAlmostEqual(afr_ld_decoupling_index(0.8595, 0.1653), 0.8077, places=3)
        self.assertTrue(is_missing(afr_ld_decoupling_index(0.01, 0.0)))

    def test_hyprcoloc_and_multianc_susie_and_unmasking(self) -> None:
        rng = np.random.default_rng(86160)
        snps = [f"rs{i}" for i in range(30)]
        B = rng.normal(0.0, 0.02, size=(3, 30))
        B[:, 6] = [0.42, -0.39, 0.37]
        hc = compute_hyprcoloc(B, np.full((3, 30), 0.05), snps, ["Per", "Ast", "Mic"])
        self.assertGreater(hc["PP_coloc"], 0.85)
        self.assertEqual(hc["candidate_snp"], "rs6")

        R = np.eye(10)
        for i in range(5):
            for j in range(5):
                R[i, j] = 0.85 ** abs(i - j)
        z_eur = R @ np.array([0, 0, 5.5, 0, 0, 0, 0, 0, 0, 0], dtype=float)
        z_eas = R @ np.array([0, 0, 4.8, 0, 0, 0, 0, 0, 0, 0], dtype=float)
        ms = susie_rss_eb_multi_ancestry({"EUR": z_eur, "EAS": z_eas}, {"EUR": R, "EAS": R}, [f"rs{i}" for i in range(10)], L=3)
        self.assertTrue(ms["converged"])
        self.assertGreaterEqual(ms["n_cs"], 1)
        self.assertGreater(ms["pips"][2], 0.8)

        gz = {"BLK1": 5.0, "BLK2": 4.5, "EX1": -2.6, "EX2": -2.4, "EX3": -2.8, "EX4": -2.5}
        unm = conditional_pathway_drop_block(gz, list(gz.keys()), ["BLK1", "BLK2"])
        self.assertEqual(unm["unmasking_class"], "UNMASKED_EXTRA_BLOCK")
        self.assertTrue(unm["logo_polygenic_pass"])

    def test_io_parsers(self) -> None:
        p1 = parse_composite_varid("chr16_30123456_A_G_b38")
        self.assertEqual((p1["chr"], p1["pos"], p1["a1"], p1["a2"]), ("16", 30123456, "A", "G"))
        self.assertEqual(parse_composite_varid("rs4787495")["rsid"], "rs4787495")

        df_g = pd.DataFrame([
            {"hgnc_symbol": "MAPK3", "SCZ.log2FC": 0.30, "SCZ.SE": 0.08, "BD.log2FC": 0.12, "BD.SE": 0.06},
            {"hgnc_symbol": "CX3CR1", "SCZ.log2FC": -0.40, "SCZ.SE": 0.10, "BD.log2FC": -0.20, "BD.SE": 0.10},
        ])
        gm = parse_gandal2018_table_s2(df_g, min_genes=2)
        self.assertAlmostEqual(gm["Gandal2018_SCZ"]["MAPK3"], 3.75, places=5)

        mock_geo = (
            "!Sample_title\t" + "\t".join(["FC_Haloperidol_1", "FC_Haloperidol_2", "FC_Haloperidol_3", "FC_Vehicle_1", "FC_Vehicle_2", "FC_Vehicle_3"]) + "\n"
            "!series_matrix_table_begin\n"
            "ID_REF\tS1\tS2\tS3\tS4\tS5\tS6\n"
            "P1\t10.2\t10.5\t10.1\t5.0\t5.2\t4.9\n"
            "!series_matrix_table_end\n"
        ).encode("utf-8")
        ap = parse_geo_series_matrix_ap(mock_geo, {"P1": "FOS"})
        self.assertGreater(ap["FOS"], 10.0)


if __name__ == "__main__":
    unittest.main()
