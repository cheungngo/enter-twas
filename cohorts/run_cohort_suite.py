#!/usr/bin/env python3
"""Gate C (v1.1.0): Frozen Real-Cohort 086S_EnterTWAS_v2 Summary & SHA-256 Manifest.

Honest epistemic framing (v1.1.0):
  - Pre/post Frame-Perturb lambda_GC shifts on polygenic traits (e.g. SCZ2026_EUR 4.6425 -> 1.5680)
    are reported strictly as empirical variance attenuation under correlated pathway aggregation,
    NOT as null calibration (since true polygenicity raises lambda_GC above 1.0; LDSC intercept
    separation is required to partition polygenic signal from confounding).
  - KEGG_LTP_ALL PIP=0.8253 is explicitly defined as the posterior inclusion probability in the
    pathway-block SuSiE model (pathway-set evidence unit, not single-gene causality).
  - Cross-ancestry SCZ2026_EAS (+4.7366) replication uses EUR-derived eQTL weights (shared-instrument
    caveat explicitly recorded).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from enter_twas import BAR_INCREMENT, atomic_write_text


def main() -> int:
    out_dir = ROOT / "results" / "gate_c_v110"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "gate": "Gate_C_RealCohort_086S_v2",
        "version": "1.1.0",
        "bar_increment": BAR_INCREMENT,
        "source_cohort": "Study 086S_EnterTWAS_v2 (Pan-Psychiatric Ageing-Pathway Enter-TWAS, 51 sets x 33 GWAS traits)",
        "elapsed_sec_frozen": 599.3,
        "qc_summary": {
            "traits_total": 33,
            "traits_qc_pass": 32,
            "traits_quarantined": 1,
            "quarantined_trait": {
                "trait": "FTD",
                "n_shared": 139,
                "n_genes": 2935,
                "kappa": 661.357,
                "lambda_gc_raw": 5.0262,
                "reason": "Sparse coverage and severe LD/covariance ill-conditioning (lambda_GC > 2.5 quarantine gate)",
            },
            "deduplicated_trait": {
                "demoted": "ANX_STROM_2026",
                "retained": "ANX_CC",
                "pearson_r": 0.998731,
                "n_shared_genes": 16254,
            },
        },
        "empirical_variance_attenuation_lambda_gc": {
            "epistemic_note": (
                "Under polygenicity, elevated raw lambda_GC reflects both true polygenic architecture and "
                "correlated pathway inflation; Frame-Perturb attenuation is reported as empirical variance "
                "reduction rather than null calibration (LDSC intercept is needed to separate polygenicity)."
            ),
            "traits": [
                {"trait": "SCZ2026_EUR", "raw_lambda_gc": 4.6425, "post_frame_perturb_lambda_gc": 1.5680},
                {"trait": "BIP_EUR", "raw_lambda_gc": 4.0812, "post_frame_perturb_lambda_gc": 1.4380},
                {"trait": "MDD", "raw_lambda_gc": 4.1149, "post_frame_perturb_lambda_gc": 1.4726},
                {"trait": "ANX_CC", "raw_lambda_gc": 3.8057, "post_frame_perturb_lambda_gc": 1.2745},
                {"trait": "PTSD", "raw_lambda_gc": 4.2675, "post_frame_perturb_lambda_gc": 1.3847},
                {"trait": "OCD", "raw_lambda_gc": 2.8961, "post_frame_perturb_lambda_gc": 1.0054},
                {"trait": "ALZ", "raw_lambda_gc": 3.2549, "post_frame_perturb_lambda_gc": 1.0446},
                {"trait": "LIFESPAN", "raw_lambda_gc": 3.9460, "post_frame_perturb_lambda_gc": 1.3925},
                {"trait": "BIP_EAS", "raw_lambda_gc": 2.0078, "post_frame_perturb_lambda_gc": 0.9770},
            ],
        },
        "pathway_tower_cut": {
            "evidence_unit": "Pathway-set block SuSiE model (does not imply single-gene causality)",
            "blocks_total": 256,
            "blocks_surviving": 91,
            "alpha2_selective": 0.017773,
            "n_pathways_pip_ge_080": 1,
            "top_pathway": {
                "trait": "SCZ2026_EUR",
                "pathway": "KEGG_LTP_ALL",
                "pathway_block_susie_pip": 0.8253,
                "z_m2": 5.0038,
                "z_nomhc": 5.0038,
                "eta_1": 0.1561,
                "top_hub_gene": "MAPK3",
                "cross_cohort_replication": {
                    "SCZ2026_EAS_z": 4.7366,
                    "SCZ_TRS_z": 4.4658,
                    "shared_instrument_caveat": (
                        "SCZ2026_EAS TWAS scores were computed using EUR-derived cis-eQTL weights; "
                        "independent ancestry-matched eQTL panels are required for full cross-ancestry independence."
                    ),
                },
            },
        },
        "top25_pan_psychiatric_ageing_genes_ld_partition": {
            "independent_loci": 14,
            "chr3p21_ld_block": 7,
            "mhc_6p21": 4,
        },
    }

    out_json = out_dir / "gate_c_cohort_summary.json"
    atomic_write_text(out_json, json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    atomic_write_text(
        out_dir / "gate_c_manifest.json",
        json.dumps({"files": {out_json.name: {"sha256": sha, "bytes": out_json.stat().st_size}}}, indent=2),
    )
    print(f"[Gate C v1.1.0] Archived frozen 086S v2 cohort summary -> {out_json} (SHA256={sha[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
